// Domain-aware CPU rollout sampler for off-policy RL (Part A) + C1 rescoring.
//
//   sampler --mode shared  --model M.gguf --tasks tasks_tok.jsonl --out r0.jsonl   (A1: prefix reuse + seq_cp + batch of G)
//   sampler --mode naive   --model M.gguf --tasks tasks_tok.jsonl --out naive.jsonl (baseline: G independent runs)
//   sampler --mode rescore --model M.gguf --rollouts r0.jsonl --n 20               (C1: teacher-forced rescoring)
//
// mu is defined by: temperature 1, no top-k / top-p / min-p / penalties. We do NOT use llama.cpp's
// sampler chain: we take the raw logits, compute log_softmax in double, draw from it with our own
// RNG, and store log mu(y_t) = log_softmax(logits)[y_t] for every sampled token.

#include "llama.h"

#include <nlohmann/json.hpp>

#include <sys/resource.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using json = nlohmann::ordered_json;

// ------------------------------------------------------------------ utils
static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static double peak_rss_mb() {
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
#ifdef __APPLE__
    return ru.ru_maxrss / (1024.0 * 1024.0);  // bytes on macOS
#else
    return ru.ru_maxrss / 1024.0;  // KiB on Linux
#endif
}

static uint64_t fnv1a(const std::string & s) {
    uint64_t h = 1469598103934665603ULL;
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ULL;
    }
    return h;
}

struct Args {
    std::string mode = "shared", model, tasks, rollouts, out, summary;
    int         G = 8, max_new = 384, threads = 4, n_ctx = 8192, n_batch = 512, n_rescore = 20;
    int         limit = -1, shard = 0, nshards = 1, round = 0, step = 0;
    uint64_t    seed       = 1234;
    bool        flash_attn = false;
    bool        greedy     = false;
};

static void usage() {
    fprintf(stderr,
            "usage: sampler --mode shared|naive|rescore --model M.gguf [--tasks F] [--rollouts F] [--out F]\n"
            "  [--G 8] [--max-new 384] [--threads 4] [--ctx 8192] [--seed 1234] [--round 0]\n"
            "  [--limit N] [--shard k --nshards n] [--n 20 (rescore)] [--flash-attn] [--summary F]\n");
}

static Args parse_args(int argc, char ** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto        v = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + k);
            return argv[++i];
        };
        if (k == "--mode") a.mode = v();
        else if (k == "--model") a.model = v();
        else if (k == "--tasks") a.tasks = v();
        else if (k == "--rollouts") a.rollouts = v();
        else if (k == "--out") a.out = v();
        else if (k == "--summary") a.summary = v();
        else if (k == "--G") a.G = std::stoi(v());
        else if (k == "--max-new") a.max_new = std::stoi(v());
        else if (k == "--threads") a.threads = std::stoi(v());
        else if (k == "--ctx") a.n_ctx = std::stoi(v());
        else if (k == "--batch") a.n_batch = std::stoi(v());
        else if (k == "--seed") a.seed = std::stoull(v());
        else if (k == "--round") a.round = std::stoi(v());
        else if (k == "--limit") a.limit = std::stoi(v());
        else if (k == "--shard") a.shard = std::stoi(v());
        else if (k == "--nshards") a.nshards = std::stoi(v());
        else if (k == "--n") a.n_rescore = std::stoi(v());
        else if (k == "--step") a.step = std::stoi(v());
        else if (k == "--flash-attn") a.flash_attn = true;
        else if (k == "--greedy") a.greedy = true;
        else if (k == "-h" || k == "--help") { usage(); exit(0); }
        else throw std::runtime_error("unknown argument " + k);
    }
    if (a.model.empty()) throw std::runtime_error("--model is required");
    return a;
}

static std::vector<json> read_jsonl(const std::string & path) {
    std::ifstream     f(path);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::vector<json> rows;
    std::string       line;
    while (std::getline(f, line)) {
        if (!line.empty()) rows.push_back(json::parse(line));
    }
    return rows;
}

// ------------------------------------------------------------- llama glue
struct Engine {
    llama_model *       model = nullptr;
    llama_context *     ctx   = nullptr;
    const llama_vocab * vocab = nullptr;
    llama_memory_t      mem   = nullptr;
    int                 n_vocab = 0, n_batch = 512, n_seq_max = 1;
    llama_batch         batch{};

    Engine(const Args & a, int n_seq) {
        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers       = 0;
        mp.use_extra_bufts    = false;  // no weight repacking: logits must not depend on batch slot (see Project 0)
        model                 = llama_model_load_from_file(a.model.c_str(), mp);
        if (!model) throw std::runtime_error("cannot load " + a.model);
        vocab   = llama_model_get_vocab(model);
        n_vocab = llama_vocab_n_tokens(vocab);

        llama_context_params cp = llama_context_default_params();
        cp.n_ctx                = a.n_ctx;
        cp.n_batch = cp.n_ubatch = a.n_batch;
        cp.n_seq_max             = n_seq;
        cp.n_threads             = a.threads;
        cp.n_threads_batch       = a.threads;
        cp.kv_unified            = true;  // copied prefix cells are shared, not duplicated
        cp.flash_attn_type       = a.flash_attn ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
        cp.offload_kqv           = false;
        cp.no_perf               = true;
        ctx                      = llama_init_from_model(model, cp);
        if (!ctx) throw std::runtime_error("llama_init_from_model failed");
        mem       = llama_get_memory(ctx);
        n_batch   = a.n_batch;
        n_seq_max = n_seq;
        batch     = llama_batch_init(n_batch, 0, n_seq);
    }
    ~Engine() {
        llama_batch_free(batch);
        if (ctx) llama_free(ctx);
        if (model) llama_model_free(model);
    }

    void clear_batch() { batch.n_tokens = 0; }
    int  add(llama_token t, llama_pos p, const std::vector<llama_seq_id> & seqs, bool logits) {
        int i            = batch.n_tokens++;
        batch.token[i]   = t;
        batch.pos[i]     = p;
        batch.n_seq_id[i] = (int32_t) seqs.size();
        for (size_t k = 0; k < seqs.size(); ++k) batch.seq_id[i][k] = seqs[k];
        batch.logits[i] = logits;
        return i;
    }
    void decode() {
        int rc = llama_decode(ctx, batch);
        if (rc != 0) throw std::runtime_error("llama_decode returned " + std::to_string(rc) + " (KV cache full? raise --ctx)");
    }
    // Prefill tokens [pos0, pos0+n) on `seq` in n_batch chunks; logits only for the very last token.
    // Returns the batch index of the last token (valid until the next decode).
    int prefill(const std::vector<llama_token> & toks, llama_pos pos0, llama_seq_id seq, bool want_last) {
        int last = -1;
        for (size_t b = 0; b < toks.size(); b += n_batch) {
            size_t e = std::min(toks.size(), b + (size_t) n_batch);
            clear_batch();
            for (size_t i = b; i < e; ++i) last = add(toks[i], pos0 + (llama_pos) i, {seq}, want_last && i + 1 == toks.size());
            decode();
        }
        return last;
    }
    const float * logits(int idx) { return llama_get_logits_ith(ctx, idx); }

    std::string detok(const std::vector<llama_token> & toks) {
        std::string out(toks.size() * 16 + 64, '\0');
        int n = llama_detokenize(vocab, toks.data(), (int32_t) toks.size(), out.data(), (int32_t) out.size(), false, false);
        if (n < 0) {
            out.resize(-n);
            n = llama_detokenize(vocab, toks.data(), (int32_t) toks.size(), out.data(), (int32_t) out.size(), false, false);
        }
        out.resize(std::max(n, 0));
        return out;
    }
    std::vector<llama_token> tokenize(const std::string & s) {
        int n = -llama_tokenize(vocab, s.data(), (int32_t) s.size(), nullptr, 0, false, true);
        std::vector<llama_token> t(n);
        llama_tokenize(vocab, s.data(), (int32_t) s.size(), t.data(), n, false, true);
        return t;
    }
};

// log_softmax(logits / 1.0) in double; returns logsumexp.
static double logsumexp(const float * l, int n) {
    double m = -INFINITY;
    for (int i = 0; i < n; ++i) m = std::max(m, (double) l[i]);
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += std::exp((double) l[i] - m);
    return m + std::log(s);
}

// Draw y ~ softmax(logits) exactly (full vocabulary, T = 1). Returns token, writes log mu(y).
static bool g_greedy = false;
static llama_token sample_full(const float * l, int n, std::mt19937_64 & rng, double & logp) {
    const double lse = logsumexp(l, n);
    if (g_greedy) {
        int y = (int) (std::max_element(l, l + n) - l);
        logp  = (double) l[y] - lse;
        return y;
    }
    std::uniform_real_distribution<double> U(0.0, 1.0);
    double u = U(rng), c = 0.0;
    int    y = n - 1;
    for (int i = 0; i < n; ++i) {
        c += std::exp((double) l[i] - lse);
        if (u < c) { y = i; break; }
    }
    logp = (double) l[y] - lse;
    return y;
}

struct Seq {
    std::vector<llama_token> toks;
    std::vector<double>      lps;
    llama_pos                pos  = 0;
    bool                     done = false;
};

// Decode all G sequences in one batch per step until each hits EOG or max_new.
// `seq_ids[g]` is the llama sequence of sample g; `first_logits` is the batch index of the
// logits for the first token (shared by all G after the prompt).
static void generate(Engine & E, std::vector<Seq> & S, const std::vector<llama_seq_id> & seq_ids,
                     const std::vector<int> & first_idx, int max_new, std::mt19937_64 & rng, long & n_dec, double & dec_ms,
                     const std::vector<std::vector<llama_token>> * forced = nullptr) {
    const int G = (int) S.size();
    // first token of every sample, from the prompt's last logits
    std::vector<const float *> L(G);
    for (int g = 0; g < G; ++g) L[g] = E.logits(first_idx[g]);
    // copy the logit rows we need before they are overwritten
    std::vector<std::vector<float>> rows(G);
    for (int g = 0; g < G; ++g) rows[g].assign(L[g], L[g] + E.n_vocab);

    for (int step = 0;; ++step) {
        std::vector<int> active;
        for (int g = 0; g < G; ++g) {
            if (S[g].done) continue;
            double      lp;
            llama_token y;
            if (forced) {
                y  = (*forced)[g][S[g].toks.size()];
                lp = (double) rows[g][y] - logsumexp(rows[g].data(), E.n_vocab);
            } else {
                y = sample_full(rows[g].data(), E.n_vocab, rng, lp);
            }
            S[g].toks.push_back(y);
            S[g].lps.push_back(lp);
            const bool end = forced ? S[g].toks.size() >= (*forced)[g].size()
                                    : (llama_vocab_is_eog(E.vocab, y) || (int) S[g].toks.size() >= max_new);
            if (end) S[g].done = true;
            else active.push_back(g);
        }
        if (active.empty()) break;
        E.clear_batch();
        std::vector<int> idx(G, -1);
        for (int g : active) idx[g] = E.add(S[g].toks.back(), S[g].pos++, {seq_ids[g]}, true);
        double t0 = now_ms();
        E.decode();
        dec_ms += now_ms() - t0;
        n_dec += (long) active.size();
        for (int g : active) {
            const float * l = E.logits(idx[g]);
            rows[g].assign(l, l + E.n_vocab);
        }
    }
}

static json make_row(const json & task, Engine & E, const Args & a, const std::vector<Seq> & S,
                     const std::vector<llama_token> & prompt, json timing) {
    json comps = json::array(), tids = json::array(), lps = json::array();
    for (const Seq & s : S) {
        std::vector<llama_token> text_toks;
        for (llama_token t : s.toks)
            if (!llama_vocab_is_eog(E.vocab, t)) text_toks.push_back(t);
        comps.push_back(E.detok(text_toks));
        tids.push_back(s.toks);
        lps.push_back(s.lps);
    }
    std::string mfile = a.model.substr(a.model.find_last_of('/') + 1);
    json row;
    row["task_id"]           = task["task_id"];
    row["model"]             = mfile;
    row["temperature"]       = 1.0;
    row["max_tokens"]        = a.max_new;
    row["completions"]       = comps;
    row["prompt_token_ids"]  = prompt;
    row["token_ids"]         = tids;
    row["behavior_logprobs"] = lps;
    row["rewards"]           = json::array();  // filled by score_rollouts.py
    row["sampler"]           = {{"model_file", mfile},
                                {"quantization", "Q4_K_M"},
                                {"mode", a.mode},
                                {"round", a.round},
                                {"seed", a.seed},
                                {"settings",
                                 {{"temperature", 1.0}, {"top_k", 0}, {"top_p", 1.0}, {"min_p", 0.0},
                                  {"repeat_penalty", 1.0}, {"G", a.G}, {"max_new", a.max_new}, {"grammar", nullptr},
                                  {"impl", "raw logits, double log_softmax, own RNG (no llama.cpp sampler chain)"}}}};
    for (const char * k : {"split", "tier"})
        if (task.contains(k)) row[k] = task[k];
    if (task.contains("prefix_len")) row["prefix_len"] = task["prefix_len"];
    row["timing"] = timing;
    return row;
}

// ----------------------------------------------------------------- modes
static int run_sample(const Args & a) {
    const bool replay = a.mode == "replay";
    auto tasks = read_jsonl(replay ? a.rollouts : a.tasks);
    if (replay && !a.tasks.empty()) {
        std::map<std::string, int> plen;
        for (const json & t : read_jsonl(a.tasks)) plen[t["task_id"].dump()] = t.value("prefix_len", 0);
        for (json & r : tasks)
            if (!r.contains("prefix_len") && plen.count(r["task_id"].dump())) r["prefix_len"] = plen[r["task_id"].dump()];
    }
    if (replay && a.limit <= 0) {
        size_t need = 0, k = 0;
        while (k < tasks.size() && need < (size_t) a.n_rescore) need += tasks[k++]["token_ids"].size();
        tasks.resize(k);
    }
    int    rp_tok = 0, rp_bad = 0, rp_seq = 0;
    double rp_worst = 0.0;
    std::vector<json> mine;
    for (size_t i = 0; i < tasks.size(); ++i)
        if ((int) (i % a.nshards) == a.shard) mine.push_back(tasks[i]);
    if (a.limit > 0 && (int) mine.size() > a.limit) mine.resize(a.limit);

    const bool shared = a.mode == "shared" || replay;
    int        Gmax   = a.G;
    if (replay)
        for (const json & r : tasks) Gmax = std::max<int>(Gmax, (int) r["token_ids"].size());
    Engine     E(a, shared ? Gmax + 2 : 1);
    std::ofstream out;
    if (!replay || !a.out.empty()) {
        out.open(a.out.empty() ? "/dev/null" : a.out);
        if (!out) throw std::runtime_error("cannot write " + a.out);
    }

    std::vector<llama_token> resident;  // prefix currently held in seq 0
    long   n_prefill = 0, n_dec = 0, n_roll = 0;
    double pre_ms = 0, dec_ms = 0, t_start = now_ms();
    int    n_prefix_reuse = 0;
    bool   checked_tok = false;

    for (size_t ti = 0; ti < mine.size(); ++ti) {
        const json &             task   = mine[ti];
        std::vector<llama_token> prompt = task["prompt_token_ids"].get<std::vector<llama_token>>();
        if (!checked_tok && task.contains("prompt_text")) {  // HF ids vs GGUF tokenizer, once
            auto mine_ids = E.tokenize(task["prompt_text"].get<std::string>());
            fprintf(stderr, "[check] GGUF tokenizer %s HF ids (%zu vs %zu tokens)\n",
                    mine_ids == prompt ? "MATCHES" : "DIFFERS FROM", mine_ids.size(), prompt.size());
            checked_tok = true;
        }
        std::mt19937_64 rng(a.seed ^ fnv1a(task["task_id"].dump()) ^ ((uint64_t) a.round << 32));
        std::vector<std::vector<llama_token>> forced;
        if (replay) forced = task["token_ids"].get<std::vector<std::vector<llama_token>>>();
        const int G = replay ? (int) forced.size() : a.G;
        std::vector<Seq> S(G);
        long   t_pre = 0, t_dec0 = n_dec;
        double t_pre_ms = 0, t_dec_ms0 = dec_ms;

        if (shared) {
            int P = std::min<int>(task.value("prefix_len", 0), (int) prompt.size() - 1);
            std::vector<llama_token> prefix(prompt.begin(), prompt.begin() + P), suffix(prompt.begin() + P, prompt.end());
            double t0 = now_ms();
            if (prefix != resident) {  // 1. prefill shared prefix once into seq 0 (kept resident)
                llama_memory_clear(E.mem, true);
                if (!prefix.empty()) E.prefill(prefix, 0, 0, false);
                resident = prefix;
                t_pre += (long) prefix.size();
            } else {
                ++n_prefix_reuse;
            }
            llama_memory_seq_cp(E.mem, 0, 1, -1, -1);                          // prefix -> task sequence
            int last = E.prefill(suffix, (llama_pos) P, 1, true);              // 2. task-specific part
            t_pre += (long) suffix.size();
            std::vector<llama_seq_id> ids(G);
            for (int g = 0; g < G; ++g) {                                    // 3. copy to G sequences
                ids[g] = g + 2;
                llama_memory_seq_cp(E.mem, 1, ids[g], -1, -1);
                S[g].pos = (llama_pos) prompt.size();
            }
            t_pre_ms = now_ms() - t0;
            // 4. decode all G in one batch. seq_cp does not touch the logits buffer, so the first
            // token of every sample is drawn from the suffix's last logits (index `last`).
            std::vector<int> fidx(G, last);
            generate(E, S, ids, fidx, a.max_new, rng, n_dec, dec_ms, replay ? &forced : nullptr);
            for (int s = 1; s < G + 2; ++s) llama_memory_seq_rm(E.mem, s, -1, -1);  // 5. keep prefix resident
        } else {
            for (int g = 0; g < a.G; ++g) {  // naive: G independent runs, nothing shared
                llama_memory_clear(E.mem, true);
                double t0   = now_ms();
                int    last = E.prefill(prompt, 0, 0, true);
                t_pre_ms += now_ms() - t0;
                t_pre += (long) prompt.size();
                std::vector<Seq> one(1);
                one[0].pos = (llama_pos) prompt.size();
                generate(E, one, {0}, {last}, a.max_new, rng, n_dec, dec_ms);
                S[g] = one[0];
            }
        }
        if (replay) {
            for (int g = 0; g < G; ++g) {
                auto   blp = task["behavior_logprobs"][g].get<std::vector<double>>();
                double mx  = 0.0;
                int    bad = 0;
                for (size_t t = 0; t < blp.size() && t < S[g].lps.size(); ++t) {
                    double d = std::fabs(S[g].lps[t] - blp[t]);
                    mx       = std::max(mx, d);
                    bad += d > 1e-3;
                }
                rp_tok += (int) blp.size();
                rp_bad += bad;
                rp_seq += bad == 0;
                rp_worst = std::max(rp_worst, mx);
                fprintf(stderr, "%s#%d  tokens=%zu  max|diff|=%.2e  over1e-3=%d\n", task["task_id"].dump().c_str(), g,
                        blp.size(), mx, bad);
            }
            continue;
        }
        n_prefill += t_pre;
        pre_ms += t_pre_ms;
        n_roll += a.G;
        json timing = {{"prefill_tokens", t_pre}, {"prefill_ms", t_pre_ms},
                       {"decode_tokens", n_dec - t_dec0}, {"decode_ms", dec_ms - t_dec_ms0}};
        out << make_row(task, E, a, S, prompt, timing).dump(-1, ' ', false, json::error_handler_t::replace) << "\n";
        out.flush();
        double el = (now_ms() - t_start) / 1000.0;
        fprintf(stderr, "[%zu/%zu] %s  rollouts/h=%.0f  decode tok/s=%.1f  rss=%.0fMB\n", ti + 1, mine.size(),
                task["task_id"].dump().c_str(), n_roll / el * 3600.0, n_dec / (dec_ms / 1000.0 + 1e-9), peak_rss_mb());
    }
    if (replay) {
        json sum = {{"check", "C1 replay"}, {"tokens", rp_tok}, {"max_abs_diff", rp_worst},
                    {"tokens_over_1e-3", rp_bad}, {"completions_all_within_1e-3", rp_seq}, {"PASS", rp_bad == 0}};
        std::cerr << "C1-replay " << (rp_bad == 0 ? "PASS" : "FAIL") << ": max |diff| = " << rp_worst << " over "
                  << rp_tok << " tokens; " << rp_bad << " tokens > 1e-3" << std::endl;
        if (!a.summary.empty()) std::ofstream(a.summary) << sum.dump(2) << "\n";
        return rp_bad == 0 ? 0 : 1;
    }
    double wall = (now_ms() - t_start) / 1000.0;
    json   sum  = {{"mode", a.mode}, {"model", a.model}, {"n_tasks", mine.size()}, {"G", a.G}, {"rollouts", n_roll},
                   {"wall_s", wall}, {"rollouts_per_hour", n_roll / wall * 3600.0},
                   {"prefill_tokens_per_task", (double) n_prefill / std::max<size_t>(1, mine.size())},
                   {"prefill_tok_per_s", n_prefill / (pre_ms / 1000.0 + 1e-9)},
                   {"decode_tok_per_s", n_dec / (dec_ms / 1000.0 + 1e-9)}, {"decode_tokens", n_dec},
                   {"prefix_reused_tasks", n_prefix_reuse}, {"peak_rss_mb", peak_rss_mb()}, {"threads", a.threads},
                   {"flash_attn", a.flash_attn}};
    std::cerr << sum.dump(2) << std::endl;
    if (!a.summary.empty()) std::ofstream(a.summary) << sum.dump(2) << "\n";
    return 0;
}

// C1: teacher-forced rescoring of stored completions must match behavior_logprobs within 1e-3.
static int run_rescore(const Args & a) {
    auto   rows = read_jsonl(a.rollouts);
    Engine E(a, 1);
    int    n_done = 0, n_tok = 0, n_bad = 0, n_ok_seq = 0;
    double worst  = 0.0, sum_lp = 0.0;
    json   per    = json::array();
    for (const json & row : rows) {
        auto prompt = row["prompt_token_ids"].get<std::vector<llama_token>>();
        for (size_t i = 0; i < row["token_ids"].size() && n_done < a.n_rescore; ++i) {
            auto comp = row["token_ids"][i].get<std::vector<llama_token>>();
            auto blp  = row["behavior_logprobs"][i].get<std::vector<double>>();
            if (comp.empty()) continue;
            if ((int) comp.size() + 1 > a.n_batch) throw std::runtime_error("completion longer than --batch");
            llama_memory_clear(E.mem, true);
            std::vector<llama_token> head(prompt.begin(), prompt.end() - 1);
            if (!head.empty()) E.prefill(head, 0, 0, false);
            std::vector<llama_token> in;
            in.push_back(prompt.back());
            for (size_t t = 0; t + 1 < comp.size(); ++t) in.push_back(comp[t]);
            const size_t step = a.step > 0 ? (size_t) a.step : in.size();
            std::vector<double> lps(comp.size());
            for (size_t b0 = 0; b0 < in.size(); b0 += step) {
                const size_t b1 = std::min(in.size(), b0 + step);
                E.clear_batch();
                for (size_t j = b0; j < b1; ++j) E.add(in[j], (llama_pos) (prompt.size() - 1 + j), {0}, true);
                E.decode();
                for (size_t j = b0; j < b1; ++j) {
                    const float * l = E.logits((int) (j - b0));
                    lps[j]          = (double) l[comp[j]] - logsumexp(l, E.n_vocab);
                }
            }
            double mx = 0.0;
            int    bad = 0;
            for (size_t t = 0; t < comp.size(); ++t) {
                double        lp = lps[t];
                sum_lp += lp;
                double        d  = std::fabs(lp - blp[t]);
                mx               = std::max(mx, d);
                bad += d > 1e-3;
            }
            n_tok += (int) comp.size();
            n_bad += bad;
            worst = std::max(worst, mx);
            n_ok_seq += bad == 0;
            per.push_back({{"task_id", row["task_id"]}, {"i", i}, {"n_tokens", comp.size()}, {"max_abs_diff", mx},
                           {"n_tokens_over_1e-3", bad}});
            fprintf(stderr, "%s#%zu  tokens=%zu  max|diff|=%.2e  over1e-3=%d\n", row["task_id"].dump().c_str(), i,
                    comp.size(), mx, bad);
            ++n_done;
        }
        if (n_done >= a.n_rescore) break;
    }
    json sum = {{"check", "C1"}, {"completions", n_done}, {"tokens", n_tok}, {"max_abs_diff", worst},
                {"tokens_over_1e-3", n_bad}, {"completions_all_within_1e-3", n_ok_seq},
                {"PASS", n_bad == 0}, {"mean_logprob", sum_lp / std::max(1, n_tok)},
                {"ppl", std::exp(-sum_lp / std::max(1, n_tok))}, {"per_completion", per}};
    std::cerr << "C1 " << (n_bad == 0 ? "PASS" : "FAIL") << ": max |diff| = " << worst << " over " << n_tok
              << " tokens; " << n_bad << " tokens > 1e-3" << std::endl;
    if (!a.summary.empty()) std::ofstream(a.summary) << sum.dump(2) << "\n";
    return n_bad == 0 ? 0 : 1;
}

int main(int argc, char ** argv) {
    try {
        Args a = parse_args(argc, argv);
        llama_log_set([](ggml_log_level lvl, const char * txt, void *) {
            if (lvl >= GGML_LOG_LEVEL_WARN) fputs(txt, stderr);
        }, nullptr);
        g_greedy = a.greedy;
        llama_backend_init();
        int rc = a.mode == "rescore" ? run_rescore(a) : run_sample(a);
        llama_backend_free();
        return rc;
    } catch (const std::exception & e) {
        fprintf(stderr, "error: %s\n", e.what());
        usage();
        return 2;
    }
}
