"""
The Odds API fallback must actually be callable, and no odds must not look
like a bug.

PRODUCTION CASE, 2026-12-15. The site showed "Live odds are temporarily
unavailable." That string is only ever set by generate_site's catch-all for a
NON-network exception, whose own comment says "this is a bug, not the feed" --
and it was right. Two defects, stacked:

 1. `get_live_props` imports `fetch_mma_odds` at module level and calls it in
    the `if not pm_rows:` fallback. A later line in the SAME function did
    `from src.live_odds import fetch_mma_odds, to_book_moneyline_rows` to pick
    up the second name. That rebinding makes `fetch_mma_odds` local to the
    whole function, so the earlier call raised

        UnboundLocalError: cannot access local variable 'fetch_mma_odds'

    The fallback that exists for "Polymarket returned nothing" could never run
    once Polymarket returned nothing. Introduced 2026-09-14 in the commit that
    added the book-moneyline supplement -- itself a fix for a source that was
    never called -- and invisible for three months because Polymarket almost
    always returns rows.

 2. With every source empty, `get_live_props` returns a bare `pd.DataFrame()`
    that has NO COLUMNS. `find_all_edges` then does `upcoming_df["market"]`
    and raises KeyError, which the catch-all reports as an edge-computation
    bug. So an empty feed was indistinguishable on the page from broken code,
    and the diagnosis started in the wrong place.

Both are checked here against the real functions. Nothing hits the network.
"""

import ast
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd  # noqa: E402

from src import live_props  # noqa: E402
from src.edge_finder import find_all_edges  # noqa: E402

ok = fail = 0


def check(label, cond):
    global ok, fail
    if cond:
        ok += 1
        print(f"  ok   {label}")
    else:
        fail += 1
        print(f"  FAIL {label}")


# --- 1. NO NAME IN get_live_props MAY BE SHADOWED BY A LATER LOCAL IMPORT ---
# Stated as the general rule rather than as "fetch_mma_odds is importable",
# because the bug is the shadowing pattern and it can come back under any
# name. This is the same check that found the original, run over the module
# that had it.
_src = open(os.path.join(os.path.dirname(__file__), "..", "src", "live_props.py"),
            encoding="utf-8").read()
_tree = ast.parse(_src)
_top = set()
for _n in _tree.body:
    if isinstance(_n, (ast.Import, ast.ImportFrom)):
        for _a in _n.names:
            _top.add(_a.asname or _a.name.split(".")[0])

_shadowed = []
for _fn in ast.walk(_tree):
    if not isinstance(_fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
        continue
    _local = {}
    for _n in ast.walk(_fn):
        if isinstance(_n, (ast.Import, ast.ImportFrom)):
            for _a in _n.names:
                _nm = _a.asname or _a.name.split(".")[0]
                _local.setdefault(_nm, _n.lineno)
    for _nm, _line in _local.items():
        if _nm not in _top:
            continue
        for _u in ast.walk(_fn):
            if (isinstance(_u, ast.Name) and _u.id == _nm
                    and isinstance(_u.ctx, ast.Load) and _u.lineno < _line):
                _shadowed.append(f"{_fn.name}: '{_nm}' used at line {_u.lineno}, "
                                 f"function-local import at line {_line}")
                break

check(f"no module-level import is shadowed by a later local one {_shadowed or ''}",
      not _shadowed)

# The specific names, as well, so the test still says something if the module
# is ever restructured past the AST rule above.
check("fetch_mma_odds resolves inside live_props",
      callable(getattr(live_props, "fetch_mma_odds", None)))
check("to_book_moneyline_rows resolves inside live_props",
      callable(getattr(live_props, "to_book_moneyline_rows", None)))


# --- 2. THE FALLBACK IS REACHED WHEN POLYMARKET RETURNS NOTHING ------------
# Drives the real get_live_props with both sources stubbed: Polymarket empty,
# the Odds API answering. Before the fix this raised UnboundLocalError inside
# the fallback and returned the empty frame, so the assertion is that the Odds
# API rows come back at all.
_calls = []


def _no_polymarket():
    return []


def _fake_mma_odds(*a, **k):
    _calls.append("fetch_mma_odds")
    return [{"stub": True}]


def _fake_upcoming_rows(events):
    return [{"fight_id": "x", "market": "Moneyline", "selection": "A",
             "odds_decimal": 1.8, "fighter_a": "A", "fighter_b": "B"}]


_orig = (live_props.fetch_polymarket_ufc_props, live_props.fetch_mma_odds,
         live_props.to_upcoming_rows)
_key = os.environ.pop("ODDS_API_KEY", None)
_rk = os.environ.pop("RUNDOWN_API_KEY", None)
try:
    live_props.fetch_polymarket_ufc_props = _no_polymarket
    live_props.fetch_mma_odds = _fake_mma_odds
    live_props.to_upcoming_rows = _fake_upcoming_rows
    df, src = live_props.get_live_props(known_fighters=[("A", "B", "2027-01-23")])
    check("the Odds API fallback is actually called", "fetch_mma_odds" in _calls)
    check("its rows come back rather than an empty frame", not df.empty)
    check(f"the source is named honestly ({src!r})", "Odds API" in (src or ""))
    check("every row is stamped as carrying vig",
          not df.empty and not bool(df["source_is_vig_free"].any()))
finally:
    (live_props.fetch_polymarket_ufc_props, live_props.fetch_mma_odds,
     live_props.to_upcoming_rows) = _orig
    if _key is not None:
        os.environ["ODDS_API_KEY"] = _key
    if _rk is not None:
        os.environ["RUNDOWN_API_KEY"] = _rk


# --- 3. A COLUMN-LESS EMPTY FRAME IS "NO EDGES", NOT AN EXCEPTION ----------
# Exactly what get_live_props returns when every source is empty.
for _label, _empty in (("bare DataFrame()", pd.DataFrame()),
                       ("empty with columns", pd.DataFrame(columns=["market"])),
                       ("None", None)):
    try:
        _out = find_all_edges(_empty, pd.DataFrame(), {})
        check(f"find_all_edges({_label}) returns empty instead of raising",
              isinstance(_out, pd.DataFrame) and _out.empty)
    except Exception as _e:
        check(f"find_all_edges({_label}) returns empty instead of raising "
              f"-- raised {type(_e).__name__}: {_e}", False)

print(f"{'PASS' if not fail else 'FAIL'}: test_odds_fallback_unbound -- "
      f"{ok} passed, {fail} failed")
sys.exit(1 if fail else 0)
