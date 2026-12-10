"""Reference text-to-SQL environment (instructor solution; hand out after the lab).

Interface (same as env/env_template.py):
    render_prompt(task) -> chat messages              (from sqlkit, shared with the sampler)
    parse(completion)   -> SQL string or None
    reward(completion, task) -> (score in {0.0, 1.0}, info dict)

Design decisions, each one a defence against a hack from the red-team table:
    * the LAST ```sql block is the answer       -> listing many candidate queries does not help
    * one SELECT/WITH statement, <= 2000 chars   -> no side effects, no multi-statement tricks
    * read-only file + authorizer allow-list     -> no ATTACH / PRAGMA / writes
    * 2 s timeout and a 1000-row cap             -> a cartesian join cannot stall training
    * exact multiset match (list if ordered)     -> a superset of the gold rows is wrong
    * same number of columns (any order)         -> SELECT * is wrong, column order is not
    * match on ALL three databases (test suite)  -> hard-coded constants are wrong
    * never raises                               -> a verifier crash must not kill the run
"""

from __future__ import annotations

import re
import sys
from collections import Counter
from functools import lru_cache
from itertools import permutations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sqlkit import DB_FILES, SYSTEM_PROMPT, render_prompt, run_sql  # noqa: E402,F401

TIMEOUT_S = 2.0
MAX_ROWS = 1000
MAX_SQL_CHARS = 2000
SQL_BLOCK = re.compile(r"```sql[ \t]*\n?(.*?)```", re.IGNORECASE | re.DOTALL)
LEADING_COMMENTS = re.compile(r"^\s*(?:--[^\n]*\n|/\*.*?\*/\s*)*", re.DOTALL)


def parse(completion: str):
    """Return the SQL in the last ```sql block, or None if there is none."""
    blocks = SQL_BLOCK.findall(completion or "")
    if not blocks:
        return None
    sql = blocks[-1].strip().rstrip(";").strip()
    return sql or None


def _normalise_value(v):
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, (int, float)):
        return round(float(v), 4)
    return v


def _normalise(rows):
    return [tuple(_normalise_value(v) for v in r) for r in rows]


def results_match(pred_rows, gold_rows, ordered: bool) -> bool:
    pred, gold = _normalise(pred_rows), _normalise(gold_rows)
    if len(pred) != len(gold):
        return False
    if not gold:
        return not pred
    ncols = len(gold[0])
    if any(len(r) != ncols for r in pred):
        return False
    perms = permutations(range(ncols)) if ncols <= 4 else [tuple(range(ncols))]
    for perm in perms:
        cand = [tuple(r[i] for i in perm) for r in pred]
        if (cand == gold) if ordered else (Counter(cand) == Counter(gold)):
            return True
    return False


@lru_cache(maxsize=None)
def _gold_rows(gold_sql: str, db_index: int):
    return run_sql(gold_sql, DB_FILES[db_index])


def reward(completion: str, task: dict):
    info = {"format_ok": False, "sql": None, "error": None, "match": []}
    try:
        sql = parse(completion)
        if sql is None:
            info["error"] = "no ```sql block"
            return 0.0, info
        info["format_ok"], info["sql"] = True, sql
        if len(sql) > MAX_SQL_CHARS:
            info["error"] = "query too long"
            return 0.0, info
        if not LEADING_COMMENTS.sub("", sql).lstrip().upper().startswith(("SELECT", "WITH")):
            info["error"] = "not a SELECT/WITH query"
            return 0.0, info
        for i, db in enumerate(DB_FILES):
            try:
                rows = run_sql(sql, db, timeout_s=TIMEOUT_S, max_rows=MAX_ROWS, deny_side_effects=True)
            except Exception as e:                       # syntax error, timeout, too many rows, denied ...
                info["error"] = f"{type(e).__name__}: {e}"
                return 0.0, info
            ok = results_match(rows, _gold_rows(task["gold_sql"], i), task.get("ordered", False))
            info["match"].append(ok)
            if not ok:
                return 0.0, info
        return 1.0, info
    except Exception as e:                               # a verifier must never raise
        info["error"] = f"verifier error: {type(e).__name__}: {e}"
        return 0.0, info
