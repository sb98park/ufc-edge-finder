"""
Discovery must read every year its window spans, not just the current one.

PRODUCTION CASE, 2026-12-13. The forward-looking sections (Coming Up, Reads,
Locks, Parlay, Plays) showed two cards that had already happened -- 2026-11-07
and 2026-12-05 -- and nothing else, while six early-2027 cards were already
announced and sitting in ESPN's own API.

Two independent faults produced that, and either alone is enough:

  1. ESPN's scoreboard, called with no `dates`, answers for the CURRENT
     season and its calendar ends at the last event of it. On 2026-12-13 the
     final entry was UFC 335 that same day, so `days_ahead=120` ran four
     months past anything the response could describe. `?dates=2027` returned
     eight already-announced cards over the same window -- same API, same
     shape. The docstring claimed the bare call "covers the full year"; it
     covers the full year only while the year has future events left in it,
     which in late December is false.

  2. Nothing prunes future_cards.csv once a card runs, so the file keeps every
     concluded event. Harmless while genuinely future cards kept arriving
     after them; the moment fault 1 stopped supplying those, every remaining
     row was a past one. generate_site filters those out now, which is what
     turned a wrong list into an EMPTY one -- honest, but still empty, and
     only fixing this file refills it.

This covers fault 1. Drives the REAL discover_and_append_new_cards against a
stubbed calendar seam and a temp CSV; nothing here reads data/ or the network.

NOTHING IN THIS FILE MAY READ THE WALL CLOCK for an assertion. A test pinned
to a frozen date while the code under it called datetime.now() passed the day
it was written and failed at the next UTC midnight, taking the hard test gate
-- and so the whole site -- down for eleven hours. The year arithmetic here is
asserted against the real today on purpose, as a RELATIVE property (the
window's own span), never against a literal year.
"""

import datetime as dt
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import csv  # noqa: E402

import src.card_discovery as cd  # noqa: E402

ok = fail = 0


def check(label, cond):
    global ok, fail
    if cond:
        ok += 1
    else:
        fail += 1
        print(f"  FAIL: {label}")


COLS = ["event_name", "event_date", "card_position", "weight_class",
        "fighter_a", "fighter_b", "event_start_time_et", "is_womens_division",
        "event_location", "event_main_card_time_et", "replacement",
        "replaced_fighter", "cancelled", "manually_added", "bout_order",
        "_orphan_since", "_orphan_streak"]


def cal_entry(label, date_iso):
    return {"label": label, "startDate": f"{date_iso}T23:00Z"}


def bout(event_name, date_iso, a, b):
    return {"event_name": event_name, "event_date": date_iso,
            "card_position": "Main Event", "weight_class": "Lightweight",
            "fighter_a": a, "fighter_b": b, "event_start_time_et": "17:00",
            "is_womens_division": "False", "event_location": "Test Arena",
            "event_main_card_time_et": "20:00", "bout_order": "1"}


def run(calendars, existing_rows=(), days_ahead=120):
    """
    Drive the real entry point with `calendars` keyed by the `dates` argument
    (None for the bare current-season call). Returns the rows written.
    """
    seen_scopes = []

    def fake_calendar(dates=None):
        seen_scopes.append(dates)
        return list(calendars.get(dates, []))

    def fake_full_card(event_name, event_date):
        return [bout(event_name, event_date, "Fighter A", "Fighter B")]

    real_cal, real_card = cd._fetch_calendar, cd._fetch_espn_full_card
    cd._fetch_calendar, cd._fetch_espn_full_card = fake_calendar, fake_full_card
    try:
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "future_cards.csv")
            with open(path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=COLS)
                w.writeheader()
                for r in existing_rows:
                    w.writerow({c: r.get(c, "") for c in COLS})
            cd.discover_and_append_new_cards(path, days_ahead=days_ahead)
            with open(path, newline="") as f:
                return list(csv.DictReader(f)), seen_scopes
    finally:
        cd._fetch_calendar, cd._fetch_espn_full_card = real_cal, real_card


# --- the window's span decides which scopes are read -----------------------
# Relative to the real today, never a literal year: with a window that must
# cross into next year, next year has to be asked for.
today = dt.datetime.now(dt.timezone.utc).date()
days_to_cross = (dt.date(today.year + 1, 1, 1) - today).days + 10

_, scopes = run({None: []}, days_ahead=days_to_cross)
check("a window crossing into next year asks for next year",
      str(today.year + 1) in [s for s in scopes if s])
check("the bare current-season call is still made", None in scopes)

# A window that cannot leave this year must not fetch extra scopes. Skipped
# in the last days of December, where no positive window stays inside the
# year -- the property is untestable then, not false.
days_left_in_year = (dt.date(today.year, 12, 31) - today).days
if days_left_in_year >= 2:
    _, scopes_small = run({None: []}, days_ahead=1)
    check("a window inside this year fetches no extra years",
          [s for s in scopes_small if s] == [])
    ok += 0
else:
    ok += 1  # vacuous near year-end, by construction not by accident

# --- fault 1: next year's announced cards get discovered -------------------
next_year = today.year + 1
far = dt.date(next_year, 1, 31).isoformat()
near_end = dt.date(today.year, 12, 31).isoformat()
span = (dt.date(next_year, 3, 1) - today).days

rows, _ = run({None: [cal_entry("UFC 999: Current vs. Season", near_end)],
               str(next_year): [cal_entry("UFC 336: Van vs. Kape", far)]},
              days_ahead=span)
names = {r["event_name"] for r in rows}
check("an event from next year's scope is discovered",
      "UFC 336: Van vs. Kape" in names)
check("the current season's own event is still discovered",
      "UFC 999: Current vs. Season" in names)

# --- the same event in both scopes is added once ---------------------------
dup = cal_entry("UFC 336: Van vs. Kape", far)
rows_d, _ = run({None: [dup], str(next_year): [dup]}, days_ahead=span)
matching = [r for r in rows_d if r["event_name"] == "UFC 336: Van vs. Kape"]
check("an event listed in two scopes is added once",
      len({(r["fighter_a"], r["fighter_b"]) for r in matching}) == len(matching))
check("the duplicate did not produce a second copy of the bout",
      len(matching) == 1)

# --- a supplementary year failing must not lose the current one ------------
# _fetch_calendar returns [] rather than raising precisely so this holds.
rows_f, _ = run({None: [cal_entry("UFC 999: Current vs. Season", near_end)]},
                days_ahead=span)
check("a missing next-year scope keeps the current season's events",
      "UFC 999: Current vs. Season" in {r["event_name"] for r in rows_f})

# --- the helper itself fails closed, not loudly ----------------------------
real_get = cd.requests.get


def boom(*a, **k):
    raise cd.requests.RequestException("network down")


cd.requests.get = boom
try:
    check("_fetch_calendar returns [] when the request raises",
          cd._fetch_calendar() == [])
    check("_fetch_calendar returns [] for a scoped year too",
          cd._fetch_calendar("2099") == [])
finally:
    cd.requests.get = real_get

print(f"{'PASS' if not fail else 'FAIL'}: test_calendar_next_year -- "
      f"{ok} passed, {fail} failed")
sys.exit(1 if fail else 0)
