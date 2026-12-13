"""
Auto-discovers upcoming UFC cards from ESPN's scoreboard calendar and
appends their full fight card to future_cards.csv. This file was
previously 100% manually maintained -- someone had to research each
card by hand and type it in -- which is why only 2 cards were tracked
despite many more being confirmed. Runs as part of every
generate_site.py call, same pattern as results_fetcher.py, but only
ever ADDS events not already present (matched by event_name). Never
touches or overwrites an existing row, so manually-verified cards
already in the file are never at risk from this.

*** HONEST CAVEAT, SAME SPIRIT AS results_fetcher.py ***
ESPN's scoreboard does not expose an explicit card-position label --
there is no "Main Event" / "Prelims" field anywhere in the response.
card_position is INFERRED from two real but indirect signals, not read
directly:
  - Fights on the same card cluster into 1-3 distinct start times.
    The latest cluster is treated as the main-card block; earlier
    clusters become Prelims (or Early Prelims / Prelims if there are
    two earlier clusters, oldest first).
  - Within the main-card block, array order is assumed to reflect
    broadcast order (least notable first, main event last): the last
    fight in that block is Main Event, the one before it Co-Main
    Event, everything earlier in the block is Main Card. Cross-checked
    where possible against format.regulation.periods == 5, a reliable
    independent signal for the Main Event specifically (UFC schedules
    ALL main events for 5 rounds, title fight or not) -- a mismatch
    between the two signals is logged, not silently overridden by one
    or the other.
This is weaker than a direct label would be. It's the best available
from this source, and it's disclosed here rather than presented as
certain. If it gets a Co-Main wrong, the fight itself and its details
are still correct -- only the segment label could be off.
"""

import datetime as dt
import re
import unicodedata
from zoneinfo import ZoneInfo

import pandas as pd

from src.names import canonical_name
import requests

from src.results_fetcher import BASE_HEADERS, REQUEST_TIMEOUT, ESPN_SCOREBOARD_URL, is_placeholder_fighter_name

# NOT UFC CARDS, even though ESPN files them under the UFC league calendar.
# Dana White's Contender Series is a tryout show: the fighters are prospects
# with no UFC record, so they are absent from fighters.csv, carry no Elo, and
# the model has nothing to work from -- every prediction would be defaults
# dressed up as analysis. There are ten of them inside a 120-day window,
# which would also bury the six real cards in "Coming Up".
# The date fix surfaced these: before it, nothing was being discovered at all,
# so their presence in the calendar never mattered.
# Symptomatic of the mismatch: card-position inference disagreed with itself
# on Week 3 (array order pointed at one fight, the 5-round signal at another)
# because DWCS does not run a conventional main-event structure.
EXCLUDED_EVENT_PATTERNS = ("contender series",)


def is_excluded_event(name: str) -> bool:
    low = str(name or "").lower()
    return any(pat in low for pat in EXCLUDED_EVENT_PATTERNS)

DEFAULT_START_TIME_ET = "19:00"  # US-primetime fallback when ESPN has no competition times yet

FUTURE_CARDS_COLUMNS = [
    "event_name", "event_date", "card_position", "weight_class",
    "fighter_a", "fighter_b", "event_start_time_et", "event_main_card_time_et", "is_womens_division", "event_location",
    # STAMPED ONCE, READ FOREVER. See _stamp_bout_order.
    "bout_order",
]


def _stamp_bout_order(df):
    """
    Write each fight's position in the night onto its row, once, per event.

    WHY THE COLUMN EXISTS. Fight sequence used to be reconstructed on every
    read from card_position plus ROW POSITION -- billing order reversed within
    each segment. That makes the order of the night a property of how this file
    happens to be sorted, so a re-scrape, a re-sort or a hand edit silently
    reorders the card, and the only defence was a hand-maintained map of three
    bouts in src/schedule.py. Stamping it makes the order data rather than a
    side effect of storage.

    IT IS NOT NEW KNOWLEDGE. The value comes from schedule.derive_bout_order,
    the same derivation the readers used -- so this changes nothing about the
    order today. What it changes is that the answer stops depending on row
    position from here on.

    EXISTING VALUES ARE NEVER OVERWRITTEN. Once a card is stamped, a later
    re-scrape that happens to return its fights in a different order must not
    silently renumber the night; and if a real bout order is ever recorded from
    a source that publishes one, this must not clobber it. Only rows with no
    usable value are filled.
    """
    import pandas as _pd
    from src.schedule import derive_bout_order, _bout_order_value

    if df is None or df.empty:
        return df
    if "bout_order" not in df.columns:
        df = df.copy()
        df["bout_order"] = _pd.NA

    for event, group in df.groupby("event_name", sort=False):
        rows = group.to_dict("records")
        if all(_bout_order_value(r) is not None for r in rows):
            continue
        order = derive_bout_order(rows)
        for idx, row in zip(group.index, rows):
            if _bout_order_value(row) is not None:
                continue
            got = order.get((row.get("fighter_a"), row.get("fighter_b")))
            if got is not None:
                df.at[idx, "bout_order"] = got
    return df

def _weight_class_from_espn(abbreviation: str) -> tuple[str, bool]:
    """ESPN prefixes women's divisions with "W " (e.g. "W Strawweight");
    our schema spells it out ("Women's Strawweight"). Returns
    (weight_class, is_womens_division)."""
    if abbreviation.startswith("W "):
        return f"Women's {abbreviation[2:]}", True
    return abbreviation, False


def _infer_card_positions(competitions: list[dict]) -> dict[int, str]:
    """
    Returns {competition_index: card_position} for one event's fights,
    using the clustering + array-order heuristic documented in this
    module's docstring. competition_index refers to the position in
    the ORIGINAL competitions list passed in, so callers can map results
    back without re-sorting.
    """
    if not competitions:
        return {}

    # Group by exact start-time value -- fights sharing a broadcast
    # segment share a start time in ESPN's data.
    times = sorted({c.get("date") for c in competitions if c.get("date")})
    time_rank = {t: i for i, t in enumerate(times)}
    n_clusters = len(times)

    def segment_for_rank(rank: int) -> str:
        if rank == n_clusters - 1:
            return "__MAIN_BLOCK__"  # resolved to Main Event/Co-Main/Main Card below
        remaining_earlier = n_clusters - 1 - rank  # clusters strictly after this one, excluding the main block
        if remaining_earlier >= 2:
            return "Early Prelims"
        return "Prelims"

    positions: dict[int, str] = {}
    main_block_indices: list[int] = []
    for i, comp in enumerate(competitions):
        t = comp.get("date")
        rank = time_rank.get(t, n_clusters - 1)
        seg = segment_for_rank(rank)
        if seg == "__MAIN_BLOCK__":
            main_block_indices.append(i)
        else:
            positions[i] = seg

    if not main_block_indices:
        return positions

    # Within the main block: last = Main Event, second-to-last = Co-Main,
    # everything earlier = Main Card. Cross-check against the 5-round
    # signal where available -- logged, not used to silently override.
    five_round_indices = [
        i for i in main_block_indices
        if competitions[i].get("format", {}).get("regulation", {}).get("periods") == 5
    ]
    main_event_idx = main_block_indices[-1]
    if five_round_indices and five_round_indices[-1] != main_event_idx:
        print(f"[card_discovery] main-event inference mismatch: array-order picked index {main_event_idx}, "
              f"5-round signal points at {five_round_indices}. Keeping array-order pick, flagging the disagreement.")

    for pos_in_block, i in enumerate(main_block_indices):
        if i == main_event_idx:
            positions[i] = "Main Event"
        elif pos_in_block == len(main_block_indices) - 2:
            positions[i] = "Co-Main Event"
        else:
            positions[i] = "Main Card"
    return positions


def _sort_into_billing_order(rows: list[dict]) -> list[dict]:
    """
    Sorts one event's fight rows into billing order (Main Event first),
    matching the established convention in the manually-curated
    fight_cards.csv -- display order is billing order, not chronological
    order. Groups fights by segment and orders the SEGMENTS by billing
    order; within a segment, the relative order of the input is
    preserved as-is rather than reversed or otherwise rearranged.

    Deliberately idempotent: calling this on its own output must be a
    true no-op, since normalize_existing_card_order below runs on every
    generate_site.py call (every 5 minutes via cron). An earlier version
    of this function unconditionally reversed each segment's fights
    every call -- correct once, but flipped already-correct data back on
    the very next call, which would have made the displayed order within
    each segment visibly flip-flop on every scheduled refresh. Caught
    directly by testing a second call on the first call's own output
    before this shipped, not left to surface in production.
    """
    billing_order = {"Main Event": 0, "Co-Main Event": 1, "Main Card": 2, "Prelims": 3, "Early Prelims": 4}
    segments: dict[str, list[dict]] = {}
    for r in rows:
        segments.setdefault(r["card_position"], []).append(r)
    ordered_rows = []
    for segment in sorted(segments.keys(), key=lambda s: billing_order.get(s, 99)):
        ordered_rows.extend(segments[segment])
    return ordered_rows


def normalize_existing_card_order(future_cards_path: str = "data/future_cards.csv") -> int:
    """
    Self-healing pass: re-sorts every already-tracked event's rows into
    billing order. Exists because the fix to _fetch_espn_full_card only
    prevents the chronological-order bug for events discovered AFTER
    that fix landed -- any event already in future_cards.csv from
    before it (discover_and_append_new_cards doesn't re-fetch an event
    already present by name) would otherwise stay in the wrong order
    indefinitely. Runs every generate_site.py call; a no-op read+
    compare+skip-write on every run after the first one that actually
    needs it. Returns the number of events whose order was corrected.
    Never raises.
    """
    try:
        df = pd.read_csv(future_cards_path)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return 0
    if df.empty or "card_position" not in df.columns:
        return 0

    corrected = 0
    reordered_frames = []
    for event_name, group in df.groupby("event_name", sort=False):
        rows = group.to_dict("records")
        ordered = _sort_into_billing_order(rows)
        if [r["fighter_a"] for r in ordered] != [r["fighter_a"] for r in rows]:
            corrected += 1
            print(f"[card_discovery] corrected fight order for {event_name!r} (was not in billing order)")
        reordered_frames.append(pd.DataFrame(ordered))

    if corrected:
        pd.concat(reordered_frames, ignore_index=True).to_csv(future_cards_path, index=False)
    return corrected


def deduplicate_tracked_fights(future_cards_path: str = "data/future_cards.csv") -> int:
    """
    Self-healing pass: merges rows that represent the same real fight
    but ended up as two separate rows because of a name-format mismatch
    between data sources (e.g. "Jose Delgado" vs "Jose Miguel Delgado"
    for the same person). Confirmed happening in production: the
    original exact-name-only matching in an earlier version of
    resync_tracked_card_order below orphaned the short-name row while
    also adding a "new" row under the fuller name, creating a real
    duplicate fight on the live site. resync_tracked_card_order's own
    loose-match fallback (see its docstring) stops this specific
    failure mode from creating any NEW duplicate going forward, but
    fixing that matching logic does nothing to retroactively clean up
    a duplicate a previous, buggier run already wrote to disk -- this
    function is what actually removes it.

    Uses the same loose-name match (first + last word of each fighter)
    as resync_tracked_card_order. When two rows for the same event
    turn out to be the same fight under that looser comparison, keeps
    the first one encountered and discards the other -- arbitrary but
    deterministic, since there's no reliable signal here for which
    name variant is more correct -- and logs exactly which two rows
    were merged, so this is visible and auditable rather than data
    silently vanishing.

    Runs every generate_site.py call, before resync_tracked_card_order,
    so that function always operates on already-deduplicated data. A
    no-op read+compare+skip-write once nothing needs merging. Never
    raises.
    """
    try:
        df = pd.read_csv(future_cards_path)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return 0
    if df.empty or "event_name" not in df.columns:
        return 0

    def _loose_name(name: str) -> tuple:
        parts = str(name).strip().lower().split()
        return (parts[0], parts[-1]) if parts else (str(name).strip().lower(),)

    def _loose_key(row: dict) -> frozenset:
        return frozenset({_loose_name(row["fighter_a"]), _loose_name(row["fighter_b"])})

    removed = 0
    kept_groups = []
    for event_name, group in df.groupby("event_name", sort=False):
        rows = group.to_dict("records")
        seen: dict = {}
        deduped = []
        for r in rows:
            key = _loose_key(r)
            if key in seen:
                removed += 1
                kept = seen[key]
                print(f"[card_discovery] merging duplicate fight for {event_name!r}: "
                      f"{r['fighter_a']!r} vs {r['fighter_b']!r} looks like the same fight as "
                      f"already-kept {kept['fighter_a']!r} vs {kept['fighter_b']!r} -- keeping the "
                      f"first-seen row, dropping this one")
                continue
            seen[key] = r
            deduped.append(r)
        kept_groups.append(pd.DataFrame(deduped))

    df = pd.concat(kept_groups, ignore_index=True) if kept_groups else df

    # ---- THE SAME CARD UNDER TWO NAMES -------------------------------------
    # Everything above groups by event_name, so it only ever sees duplicates
    # WITHIN one event. A card that gets renamed produces the other shape:
    # every fight present exactly once under each of two names, which is
    # invisible to a per-event pass.
    #
    # ESPN published UFC 332 as "UFC 332" and later as "UFC 332: Silva vs.
    # Wang" once the main event was set. Both survived, and all twelve fights
    # were tracked twice. backfill_fighters matches by event name and appends
    # per event, so it staged Khaos Williams and Roberto Soldic once per name
    # in a single pass -- two duplicate roster rows, which tripped the
    # one-row-per-fighter test and froze the refresh for eleven hours on
    # 2026-09-07.
    #
    # THE DATE IS WHAT MAKES THIS SAFE. Fight identity here is
    # frozenset({a, b}) and carries no event (s4), so on its own it cannot
    # tell a rematch from a duplicate -- but nobody fights twice in one day.
    # Same date plus the same pair is the same bout, whatever the card is
    # called, and two genuinely different events on one date do not share
    # fighters.
    #
    # WHICH NAME SURVIVES is not arbitrary here, unlike the pass above: a
    # rename EXTENDS the provisional name ("UFC 332" -> "UFC 332: Silva vs.
    # Wang"), so the longer name that starts with the shorter one is the
    # current one. When neither extends the other this leaves both alone
    # rather than guessing, because that is no longer a rename and merging
    # two real cards would be far worse than tracking one twice.
    if "event_date" in df.columns and not df.empty:
        renamed = {}
        why: dict = {}
        for date, day in df.groupby("event_date", sort=False):
            names = [n for n in dict.fromkeys(day["event_name"].astype(str)) if n]
            for short in names:
                for long in names:
                    if long == short or not long.startswith(short):
                        continue
                    if long[len(short):len(short) + 1] not in (":", " ", "-"):
                        continue
                    # Only when they actually describe the same fights.
                    a = {_loose_key(r) for r in day[day["event_name"] == short].to_dict("records")}
                    b = {_loose_key(r) for r in day[day["event_name"] == long].to_dict("records")}
                    if a and a <= b:
                        renamed[short] = long
                        why[short] = 'provisional'
        # NEITHER NAME EXTENDS THE OTHER, AND IT IS STILL ONE CARD.
        #
        # The rule above handles a provisional name being EXTENDED
        # ("UFC 332" -> "UFC 332: Silva vs. Wang") and deliberately stops
        # there, because "merging two real cards would be far worse than
        # tracking one twice". That caution was right and it was not enough:
        # on 2026-10-31 the same eleven bouts were tracked three times, as
        # "UFC Fight Night: Las Vegas" (the venue placeholder used before the
        # main event was announced), "UFC Fight Night: Moicano vs. Nolan" and
        # "UFC Fight Night: Nolan vs. Moicano" (the same billing reversed).
        # No prefix relation between any pair, so none merged, and the site
        # listed one card three times.
        #
        # The evidence acted on is the one this function already calls
        # decisive: "two genuinely different events on one date do not share
        # fighters". These do not merely overlap -- the bout sets are
        # IDENTICAL, which is as strong as that signal gets. Subset is
        # deliberately NOT enough and stays with the prefix rule above,
        # because a card that has lost a bout to a cancellation is a subset
        # of its own earlier self.
        #
        # WHICH NAME SURVIVES is read off the card rather than guessed: the
        # UFC bills a Fight Night "<main event A> vs. <main event B>", and the
        # main-event row carries that order. The name matching it wins. Failing
        # that the longest wins -- a placeholder is a venue, and the real
        # billing is strictly longer than "Las Vegas".
        for date, day in df.groupby("event_date", sort=False):
            day_names = [n for n in dict.fromkeys(day["event_name"].astype(str)) if n]
            if len(day_names) < 2:
                continue
            by_bouts: dict = {}
            for n in day_names:
                key = frozenset(_loose_key(r)
                                for r in day[day["event_name"] == n].to_dict("records"))
                if key:
                    by_bouts.setdefault(key, []).append(n)
            for same in by_bouts.values():
                if len(same) < 2 or any(n in renamed for n in same):
                    continue
                main = day[day["card_position"].astype(str).str.strip() == "Main Event"] \
                    if "card_position" in day.columns else day.iloc[0:0]
                keep = None
                if not main.empty:
                    a = str(main.iloc[0]["fighter_a"]).split()[-1].lower()
                    b = str(main.iloc[0]["fighter_b"]).split()[-1].lower()
                    keep = next((n for n in same
                                 if n.lower().rstrip().endswith(f"{a} vs. {b}")), None)
                if keep is None:
                    keep = max(same, key=len)
                for n in same:
                    if n != keep:
                        renamed[n] = keep
                        why[n] = 'duplicate'

        if renamed:
            for short, long in renamed.items():
                drop = (df["event_name"] == short)
                # The two rules reach the same action for different reasons,
                # and saying "provisional" about a reversed billing would be a
                # small lie in the one place anybody looks afterwards.
                if why.get(short) == "duplicate":
                    print(f"[card_discovery] {short!r} and {long!r} are the same card on "
                          f"{'the same date'} -- identical {int(drop.sum())} fight(s), and the "
                          f"main event bills it {long!r} -- dropping the {short!r} rows")
                else:
                    print(f"[card_discovery] {short!r} is the provisional name for {long!r} on the same "
                          f"date and every one of its {int(drop.sum())} fight(s) is already tracked under "
                          f"the full name -- dropping the {short!r} rows")
                removed += int(drop.sum())
                df = df[~drop]

    if removed:
        df.to_csv(future_cards_path, index=False)
    return removed


# How long a tracked bout must be missing from ESPN before it is treated as
# scrapped rather than as a gap in the feed. BOTH have to be satisfied: the
# streak proves the fetches were real successes, the hours prove it is not a
# blip. Module scope so tests bind to the shipped values rather than a copy --
# the count alone was meaningless at a "*/5" cadence and cancelled a live
# fight, which is the whole reason the hours exist.
ORPHAN_STREAK_LIMIT = 3
ORPHAN_GRACE_HOURS = 24


def _days_since_event(event_date, now_iso) -> float:
    """
    Days from an event's date to `now_iso`, or -1.0 if either cannot be read.

    NOW IS A PARAMETER, NOT dt.datetime.now(). It read the wall clock for
    one day, and that day cost a night of refreshes: this is the only clock
    helper in this module that did, so a test could pin a frozen NOW, derive
    an event_date from it, and pass -- until real-world midnight moved the
    answer underneath it. The gate is the whole test suite, so the site
    froze on stale data until someone looked. _hours_since has always taken
    its `now` explicitly; this now matches it, and _orphan_is_ripe threads
    the single _now_iso it already computes into both.

    -1.0, not 0.0, on a bad value: the caller uses this to decide whether an
    event is already behind us, so anything unreadable must read as "still
    ahead" and keep the conservative pre-card grace rather than unlock the
    post-card shortcut. Same reasoning as _hours_since's 0.0, opposite sign.
    """
    try:
        d = dt.datetime.fromisoformat(str(event_date).strip()[:10])
        n = dt.datetime.fromisoformat(str(now_iso))
    except (TypeError, ValueError):
        return -1.0
    if d.tzinfo is None:
        d = d.replace(tzinfo=dt.timezone.utc)
    if n.tzinfo is None:
        n = n.replace(tzinfo=dt.timezone.utc)
    return (n - d).total_seconds() / 86400.0


def _is_blank(value) -> bool:
    """
    True for an unset CSV cell, whatever pandas handed back for it.

    EXISTS BECAUSE `not str(value or "").strip()` IS WRONG HERE, and was,
    for 571 consecutive resyncs. An empty cell in a column that any other
    row has filled reads back as NaN, NaN is truthy, so `value or ""`
    returns the NaN rather than the "" -- and `str(NaN).strip()` is the
    non-empty string "nan", which the caller then reads as "already set".
    CLAUDE.md s4; _bump_orphan_streak below documents the same trap for the
    sibling column and the fix missed this one three lines away.

    Also treats the literal "nan"/"none" text as blank: once a NaN has been
    round-tripped through a to_csv/read_csv pair it is indistinguishable
    from a value, and this repo has already shipped one bug that wrote the
    string "nan" into a real field.
    """
    if value is None:
        return True
    try:
        if value != value:          # pandas/numpy NaN
            return True
    except (TypeError, ValueError):
        pass
    return str(value).strip().lower() in ("", "nan", "none", "nat")


def _hours_since(stamp, now_iso) -> float:
    """
    Hours between an ISO stamp and now, or 0.0 if it cannot be read.

    0.0 on a bad stamp is the SAFE default here: the caller uses this to
    decide whether a bout has been missing long enough to cancel, so an
    unreadable timestamp must read as "not long enough" rather than
    "forever". Never raises -- a clock helper that throws would take down
    the resync it is guarding.
    """
    try:
        a = dt.datetime.fromisoformat(str(stamp))
        b = dt.datetime.fromisoformat(str(now_iso))
    except (TypeError, ValueError):
        return 0.0
    if a.tzinfo is None:
        a = a.replace(tzinfo=dt.timezone.utc)
    if b.tzinfo is None:
        b = b.replace(tzinfo=dt.timezone.utc)
    return max(0.0, (b - a).total_seconds() / 3600.0)


def _orphan_is_ripe(streak, since, event_date, now_iso) -> bool:
    """
    Has a missing bout been missing long enough to call it scrapped?

    THE SHIPPED RULE LIVES HERE, not inline at the call site, for the same
    reason _bump_orphan_streak does: tests/test_orphan_grace.py used to
    reimplement it in a local `ripe()` whose docstring said "the shipped
    rule", and that copy went stale the moment the rule gained a second
    branch. A rule two files disagree about is worse than no test.

    TWO WAYS TO RIPEN, and the second one matters:

    1. BEFORE THE CARD -- streak AND hours, both. The streak proves the
       fetches were real successes; the hours prove it is not a blip. This
       is the conservative path and it stays conservative, because
       everything it guards against (ESPN serving a partial prelim card, a
       bout announced but not yet listed) looks identical to a scratch, and
       a false cancellation strands a published pick. Jimenez vs Vera on
       the 2026-09-12 Noche card was cancelled this way with $130k of
       Polymarket liquidity behind it.

    2. AFTER THE CARD -- streak alone. None of the above can happen once
       the event is behind us: a bout ESPN's own card no longer lists, the
       day after that card ran, did not happen, and no later fetch is going
       to say otherwise. Holding the 24-hour grace past the event only
       keeps a phantom in the denominator of "N of M results confirmed" on
       the one day anybody reads it.

    Case 2 is why Gabriel Bonfim vs Sean Brady sat on the 2026-11-07 card
    at 571 consecutive orphaned resyncs, billed as its Main Event, two days
    after Cortes Acosta vs Walker actually headlined it. The elapsed-hours
    half could never be satisfied -- _orphan_since never got stamped, see
    _is_blank -- and even with the stamp fixed the clock would have
    restarted at zero the day after the card, which is correct before an
    event and useless after one.
    """
    if streak is None:
        return False
    try:
        streak = int(float(streak))
    except (TypeError, ValueError):
        return False
    if streak <= ORPHAN_STREAK_LIMIT:
        return False
    if _hours_since(since, now_iso) >= ORPHAN_GRACE_HOURS:
        return True
    return _days_since_event(event_date, now_iso) >= 1


def _bump_orphan_streak(row) -> int:
    """
    Increment a row's consecutive-missing counter, tolerating NaN.

    NOT `int(row.get("_orphan_streak", 0))`. A CSV column is not sparse: once
    ANY row carries a streak, every other row gets an empty cell, which reads
    back as NaN. NaN is PRESENT, so the .get default never fires, and
    int(NaN) raises (CLAUDE.md s4).

    The counter was the small half of that bug. The exception propagated out
    of resync_tracked_card_order into the catch-all at its call site, so the
    whole resync -- fight ORDER against ESPN included, which is the point of
    the function -- was skipped on every run behind "continuing without it".

    Lives out here, rather than inline, so the regression test can bind to
    the real coercion instead of a copy of it.
    """
    streak = row.get("_orphan_streak", 0)
    try:
        streak = int(float(streak))
    except (TypeError, ValueError):
        streak = 0          # NaN, "", or junk -- all mean "not orphaned before"
    row["_orphan_streak"] = streak + 1
    return row["_orphan_streak"]


def resync_tracked_card_order(future_cards_path: str = "data/future_cards.csv") -> int:
    """
    Self-healing pass, complementary to normalize_existing_card_order
    above: that function only re-sorts by SEGMENT (Main Event before
    Co-Main before Main Card, etc.), deliberately preserving whatever
    within-segment order the data already has, since blindly reordering
    within a segment with no real data to sort by caused a worse bug
    once already (see _sort_into_billing_order's docstring -- an
    earlier version that reversed each segment unconditionally flipped
    already-correct order back on the very next run). This function is
    what supplies the real data that makes within-segment reordering
    safe: it re-fetches each tracked event's CURRENT full card from
    ESPN and uses ESPN's own, live competitions order -- already
    trusted elsewhere in this file as the ground truth for which
    segment a fight belongs to -- to catch a fight that's been
    genuinely promoted or demoted since it was first added. Concretely:
    a fight added early (e.g. announced right when a card was first
    booked) that later gets moved up the actual lineup would otherwise
    stay wherever it was first placed forever, since
    discover_and_append_new_cards never re-fetches an event already
    present by name.

    Matches fights between the existing tracked rows and the fresh ESPN
    fetch by fighter pair (order-independent, since fighter_a/b
    assignment isn't guaranteed identical between two separate
    fetches), with a loose fallback (first + last word of each name)
    for when the two data sources disagree on exactly how a name is
    written -- confirmed in production: the originally-tracked "Jose
    Delgado" didn't exact-match ESPN's fresher "Jose Miguel Delgado",
    so the exact-only matching orphaned the old row AND added a "new"
    one under the fuller name, producing a real duplicate fight on the
    live site. A loose match still preserves the EXISTING row's own
    fighter_a/fighter_b spelling rather than adopting ESPN's, since the
    rest of the pipeline (fighters.csv, schedule.py, model lookups)
    all key off whatever name was already tracked. For a matched fight, only card_position is corrected and
    its position in the list is taken from the fresh order -- every
    other column (backfilled fighter research, manually-verified data,
    etc.) is preserved exactly as already tracked, never overwritten by
    the fresh fetch. A previously-tracked fight absent from the fresh
    fetch is kept, not dropped -- could be a transient ESPN gap rather
    than a real cancellation, same conservative default this file uses
    elsewhere for removing anything. A fight the fresh fetch reveals
    that wasn't tracked yet is added in its correct position, inheriting
    this event's own event_start_time_et from an existing row rather
    than the fresh fetch's independently-computed value, since that
    field is meant to be identical across every row of the same event.

    Runs every generate_site.py call, before normalize_existing_card_order,
    which still runs after as a final, cheap segment-order safety net.
    A no-op read+compare+skip-write for an event whose order hasn't
    actually changed. Never raises -- any single event's fetch failing
    just leaves that event's existing order untouched, rather than
    losing or scrambling data because of a network hiccup.
    """
    try:
        df = pd.read_csv(future_cards_path)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return 0
    if df.empty or "event_name" not in df.columns:
        return 0

    def _fold(name) -> str:
        """
        Accent- and punctuation-insensitive name key.

        GUARD AGAINST A DESTRUCTIVE FALSE POSITIVE, not a nicety. The
        replacement path below treats "a tracked fighter now appears against
        a different opponent" as definitive evidence, and acts on it by
        cancelling a fight and VOIDING ITS PREDICTION. Plain .lower() means
        ESPN writing "José Montanha" where we hold "Jose Montanha" makes the
        stored pairing look orphaned AND makes the fighter look like he's
        been rebooked -- inventing a replacement that never happened and
        voiding a live pick. This card carries both "José Montanha" and
        "Guilherme Pat", so that is a live risk today, not a hypothetical.
        Same NFKD-strip approach already used by card_matcher._normalize_name
        and edge_finder._fold_name.
        """
        if name is None:
            return ""
        folded = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
        return re.sub(r"[^a-z0-9 ]", " ", folded.lower()).strip()

    def _key(row: dict) -> frozenset:
        return frozenset({_fold(row["fighter_a"]), _fold(row["fighter_b"])})

    def _loose_name(name: str) -> tuple:
        # First + last word only, e.g. "Jose Miguel Delgado" -> ("jose", "delgado") --
        # matches "Jose Delgado" too. Deliberately not fuzzy string matching: two
        # different real fighters sharing an exact first AND last word on the same
        # card is a much rarer collision than a middle name being present in one
        # data source and missing in another, which is a real, confirmed case in
        # this project's own data (see this function's docstring).
        parts = _fold(name).split()
        return (parts[0], parts[-1]) if parts else (_fold(name),)

    def _loose_key(row: dict) -> frozenset:
        return frozenset({_loose_name(row["fighter_a"]), _loose_name(row["fighter_b"])})

    corrected = 0
    # Ordering is not the only reason to write. The orphan-streak counter,
    # the cancelled flag and the replacement flags all live in these rows,
    # and a run can change them while leaving the ORDER identical -- which is
    # exactly what happens in the commonest case, an orphan that is already
    # the last row. The original code only wrote when the order changed, so
    # in that case _orphan_streak was recomputed from nothing every run,
    # never got past 1, and the grace threshold below could never be reached:
    # a genuinely-removed fight would be re-appended forever instead of
    # eventually being marked cancelled. Tracked separately so `corrected`
    # keeps its meaning as the count of REORDERED events in the return value.
    mutated = False
    reordered_groups = []
    # Accumulated across all events, applied once at the end. Both writes
    # touch files other than this one, so they're batched rather than done
    # per-row: one read/write of each, and nothing is written at all on a
    # run where nothing changed.
    short_notice_targets: set[str] = set()
    newly_cancelled: list[tuple[str, str]] = []
    for event_name, group in df.groupby("event_name", sort=False):
        rows = group.to_dict("records")
        event_date = rows[0].get("event_date")
        if not event_date:
            reordered_groups.append(pd.DataFrame(rows))
            continue

        fresh_rows = _fetch_espn_full_card(str(event_name), str(event_date))
        if not fresh_rows:
            # Fetch failed, or matched nothing usable -- leave this
            # event's existing order untouched rather than act on no
            # data at all.
            reordered_groups.append(pd.DataFrame(rows))
            continue

        existing_by_key = {_key(r): r for r in rows}
        existing_by_loose_key = {_loose_key(r): r for r in rows}
        before_snapshot = [(_key(r), r["card_position"]) for r in rows]
        matched_keys = set()
        new_order = []
        # A hand-entered bout WINS over ESPN's version of the same fighter.
        #
        # Pinning a manual row protects it from being dropped, but on its own
        # that isn't enough: if ESPN lists the same fighter against a
        # different opponent, that ESPN bout doesn't match anything we hold,
        # so it gets appended as an ADDITIONAL fight and the card shows the
        # fighter twice. Real case: ESPN had Sutherland against the wrong
        # opponent entirely (a different, real fighter who shares part of the
        # correct opponent's name), so correcting our row would have produced
        # two Sutherland bouts rather than one right one.
        #
        # The whole reason a row gets entered by hand is that a human has
        # better information than the feed for that specific bout, so ESPN's
        # competing version of it is suppressed until the human's row is
        # removed or the feed agrees. Scoped to the FIGHTERS in manual rows,
        # not the whole card, so every other bout still resyncs normally.
        manual_fighters = {
            _fold(n)
            for r in rows
            if str(r.get("manually_added", "")).strip().lower() == "true"
            for n in (r["fighter_a"], r["fighter_b"])
        }
        manual_keys = {
            _key(r) for r in rows
            if str(r.get("manually_added", "")).strip().lower() == "true"
        }
        if manual_fighters:
            suppressed = [
                f for f in fresh_rows
                if _key(f) not in manual_keys
                and ({_fold(f["fighter_a"]), _fold(f["fighter_b"])} & manual_fighters)
            ]
            if suppressed:
                print(f"[card_discovery] ignoring {len(suppressed)} ESPN bout(s) for {event_name!r} that "
                      f"contradict a hand-entered row: "
                      f"{[(r['fighter_a'], r['fighter_b']) for r in suppressed]}")
                fresh_rows = [f for f in fresh_rows if f not in suppressed]
        for fresh in fresh_rows:
            key = _key(fresh)
            existing_row = existing_by_key.get(key)
            if existing_row is None:
                existing_row = existing_by_loose_key.get(_loose_key(fresh))
            if existing_row is not None:
                matched_keys.add(_key(existing_row))
                existing_row["card_position"] = fresh["card_position"]
                # Refresh the start time from ESPN too. Previously only
                # card_position was updated, so a start time that fell back to
                # the 19:00 default on first discovery (because ESPN hadn't
                # published competition times yet) was preserved FOREVER --
                # every later resync kept the stale value even once ESPN had
                # real times. That silently mis-stated the countdown for any
                # card not starting at the US-primetime default, which is every
                # international event: a 10:00 ET prelims card was showing a
                # 21:00 main card. Guarded so a fresh FALLBACK never clobbers a
                # known-good stored time -- only a real ESPN-derived time wins.
                fresh_time = fresh.get("event_start_time_et")
                if fresh_time and fresh_time != DEFAULT_START_TIME_ET:
                    existing_row["event_start_time_et"] = fresh_time
                if fresh.get("event_main_card_time_et"):
                    existing_row["event_main_card_time_et"] = fresh["event_main_card_time_et"]
                new_order.append(existing_row)
            else:
                fresh["event_start_time_et"] = rows[0].get("event_start_time_et")
                new_order.append(fresh)

        orphaned = [r for k, r in existing_by_key.items() if k not in matched_keys]
        for matched_row in new_order:
            matched_row.pop("_orphan_streak", None)  # successfully matched this run -- no longer orphaned
        # Cancelled fights are pinned: being missing from ESPN's fresh
        # card is EXPECTED for them (ESPN removes cancelled bouts), so
        # neither drop path below should ever touch them -- the whole
        # point of the cancelled flag is keeping the fight visible on our
        # card with a cancellation banner instead of silently vanishing.
        #
        # MANUALLY-ADDED fights are pinned for the mirror-image reason, and
        # this is not optional. ESPN can lag a genuine late booking by days
        # -- both of this card's late additions were reported by every MMA
        # outlet while ESPN's feed still showed the old lineup. A fight
        # entered by hand to cover that gap is, by definition, one ESPN
        # doesn't list yet, so without this it would look orphaned on the
        # very next resync, climb the orphan streak, and be auto-marked
        # CANCELLED within about fifteen minutes of being added -- with its
        # prediction voided. The hand-entered flag is a statement that a
        # human has better information than the feed, so the feed's silence
        # is not evidence against it.
        pinned = [
            r for r in orphaned
            if str(r.get("cancelled", "")).strip().lower() == "true"
            or str(r.get("manually_added", "")).strip().lower() == "true"
        ]
        orphaned = [r for r in orphaned if r not in pinned]
        if orphaned:
            # A fighter from an orphaned row appearing anywhere in the FRESH
            # data (with a different opponent, necessarily, since it didn't
            # match this row's own pairing) is definitive: a real fighter
            # can't have two opponents on the same card at once, so ESPN's
            # current lineup confirms this specific pairing is genuinely
            # gone -- a fighter replacement (e.g. an opponent pulling out
            # and being replaced), not a transient gap in this one fetch.
            #
            # THIS USED TO DROP THE ROW, which was the wrong call: the fight
            # simply vanished off the card. A cancelled bout is information
            # -- someone who looked at this card yesterday should see WHAT
            # happened rather than wonder where it went -- and it's exactly
            # the case scripts/mark_fight_cancelled.py existed to handle by
            # hand. So the old pairing is now marked cancelled and PINNED
            # (kept, with its banner), and the replacement bout that ESPN
            # already gave us is flagged so the card can say so.
            # A BOUT WE HAVE ALREADY CANCELLED IS NOT EVIDENCE ABOUT ANY
            # OTHER BOUT, however current ESPN's card makes it look.
            #
            # ESPN flips back to a superseded pairing. Observed on the
            # 2026-11-07 card at 2026-11-04 23:54Z: Brennan had already
            # withdrawn and been replaced by Calderon, and that fetch served
            # Bashi vs BRENNAN again. Without this filter the fresh Brennan
            # bout counted as a fighter-match for the tracked Bashi vs
            # Calderon row, so the rule below ran the substitution BACKWARDS
            # -- it cancelled the live bout as "replaced" by the dead one and
            # moved the replacement badge onto the corpse. ESPN flipped
            # forward again on a later fetch, but `cancelled` is sticky, so
            # the bout that actually happened stayed dead: Austin Bashi beat
            # Carlos Calderon by submission while our card said the fight was
            # off and the published pick on it was voided instead of graded.
            #
            # The asymmetry is the point. This path has no notion of
            # direction -- it assumes any fresh bout sharing a fighter
            # supersedes the tracked one -- and a pairing we have already
            # marked cancelled is the one case where we know the direction
            # for certain. Re-serving it changes nothing on its own (it is
            # pinned above for exactly that reason); it must not be allowed
            # to kill something else either.
            _cancelled_pairs = {
                k for k, r in existing_by_key.items()
                if str(r.get("cancelled", "")).strip().lower() == "true"
            }
            fresh_by_fighter = {}
            _stale_fresh = 0
            for fresh in fresh_rows:
                if _key(fresh) in _cancelled_pairs:
                    _stale_fresh += 1
                    continue
                for n in (fresh["fighter_a"], fresh["fighter_b"]):
                    fresh_by_fighter.setdefault(_fold(n), []).append(fresh)
            if _stale_fresh:
                print(f"[card_discovery] ESPN's current card for {event_name!r} still lists "
                      f"{_stale_fresh} bout(s) we have already cancelled -- ignoring them as "
                      f"replacement evidence rather than substituting backwards")
            # The fresh rows as they actually sit in new_order, so flags set
            # here land on the dicts that get written, not on throwaway copies.
            in_order_by_key = {_key(r): r for r in new_order}

            confirmed_replaced = [
                r for r in orphaned
                if _fold(r["fighter_a"]) in fresh_by_fighter
                or _fold(r["fighter_b"]) in fresh_by_fighter
            ]
            genuinely_orphaned = [r for r in orphaned if r not in confirmed_replaced]

            for r in confirmed_replaced:
                mutated = True
                r["cancelled"] = True
                r.pop("_orphan_streak", None)
                # Whichever side of the old pairing is still on the card kept
                # his slot; the other side is the one who withdrew. Flagging
                # the NEW bout needs both: the departed fighter's name for the
                # badge tooltip, and the incoming fighter for short notice.
                for kept, departed in ((r["fighter_a"], r["fighter_b"]),
                                       (r["fighter_b"], r["fighter_a"])):
                    for new_bout in fresh_by_fighter.get(_fold(kept), []):
                        target = in_order_by_key.get(_key(new_bout), new_bout)
                        target["replacement"] = True
                        target["replaced_fighter"] = departed
                        # The incoming fighter is the one in the new pairing
                        # who wasn't in the old one. He is short-notice BY
                        # DEFINITION; the fighter who kept his slot is not --
                        # he had a full camp and merely changed opponent.
                        # This asymmetry is not cosmetic: matchup_model
                        # applies SHORT_NOTICE_PENALTY as a DIFFERENCE
                        # between the two fighters, so flagging both would
                        # cancel to exactly zero adjustment.
                        for n in (new_bout["fighter_a"], new_bout["fighter_b"]):
                            if _fold(n) not in (_fold(kept), _fold(departed)):
                                short_notice_targets.add(str(n).strip())
                newly_cancelled.append((str(r["fighter_a"]).strip(), str(r["fighter_b"]).strip()))

            if confirmed_replaced:
                print(f"[card_discovery] {len(confirmed_replaced)} previously-tracked fight(s) for {event_name!r} "
                      f"confirmed replaced (a fighter from each now appears against a different opponent in "
                      f"ESPN's current card) -- marking CANCELLED and flagging the replacement bout: "
                      f"{[(r['fighter_a'], r['fighter_b']) for r in confirmed_replaced]}")

            # Neither fighter shows up anywhere in this run's fresh data --
            # genuinely no direct evidence either way from this fetch alone.
            # But since fresh_rows here was a real, successful fetch (a
            # failed one already bailed out above via "not fresh_rows"),
            # repeated absence across several such successful fetches in a
            # row stops looking like one bad fetch and starts looking like
            # a real, confirmed removal from the card -- so track how many
            # consecutive successful resyncs each row has been missing for,
            # and only keep extending the conservative benefit of the
            # doubt up to a real threshold.
            # THE GRACE IS A DURATION, NOT A FETCH COUNT.
            #
            # A count alone is meaningless at this cadence. refresh.yml is
            # cron "*/5" and the resync runs every build, so "more than 3
            # consecutive resyncs" is about TWENTY MINUTES of ESPN not
            # listing a bout -- and ESPN routinely serves a partial prelim
            # card that long while an event is still being built out.
            #
            # That threshold had never actually executed: _bump_orphan_streak
            # raised on NaN every run until 2026-09-05, so the counter never
            # advanced past 1 and this branch was dead. Its first live action
            # was to cancel Ramiro Jimenez vs Rodrigo Vera on the 09-12 Noche
            # card -- a bout Polymarket had active, accepting orders, with
            # $130k of liquidity behind it. A false cancellation pulls a fight
            # off the card and strands a published pick, so the cost is not
            # symmetric with waiting a day.
            #
            # Both conditions now have to hold: the streak proves the fetches
            # were real successes, and the elapsed time proves it is not a
            # blip. A genuine scratch stays absent for days and is still
            # caught well before the card.
            _now_iso = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
            still_within_grace, exceeded_grace = [], []
            for r in genuinely_orphaned:
                mutated = True
                _bump_orphan_streak(r)
                # Stamped on first sight. A row that predates this field gets
                # the stamp now, which restarts its clock -- deliberately the
                # safe direction, since the alternative is cancelling on a
                # streak that was accumulated under the old rule.
                if _is_blank(r.get("_orphan_since")):
                    r["_orphan_since"] = _now_iso
                _ripe = _orphan_is_ripe(r["_orphan_streak"],
                                        r.get("_orphan_since"),
                                        event_date, _now_iso)
                (exceeded_grace if _ripe else still_within_grace).append(r)
            if exceeded_grace:
                # Also cancelled-not-dropped now, for the same reason as
                # above. This path stays behind the streak grace because,
                # unlike the replacement case, total absence has no
                # corroborating evidence -- it looks identical whether the
                # bout was scrapped or ESPN briefly served a short card.
                for r in exceeded_grace:
                    mutated = True
                    r["cancelled"] = True
                    r.pop("_orphan_streak", None)
                    newly_cancelled.append((str(r["fighter_a"]).strip(), str(r["fighter_b"]).strip()))
                _elapsed_d = _days_since_event(event_date, _now_iso)
                _why = (f"the card was {_elapsed_d:.0f} day(s) ago"
                        if _elapsed_d >= 1
                        else f"{ORPHAN_GRACE_HOURS}+ hours")
                print(f"[card_discovery] {len(exceeded_grace)} previously-tracked fight(s) for {event_name!r} "
                      f"missing from ESPN's current card across {ORPHAN_STREAK_LIMIT}+ consecutive successful "
                      f"resyncs and {_why} -- no longer treating as a transient gap, marking CANCELLED: "
                      f"{[(r['fighter_a'], r['fighter_b']) for r in exceeded_grace]}")
            if still_within_grace:
                print(f"[card_discovery] {len(still_within_grace)} previously-tracked fight(s) for {event_name!r} "
                      f"not found in ESPN's current card -- keeping them, appended, rather than dropping "
                      f"data that might just be a transient gap")
            # Both cancelled sets are pinned from here on, exactly like a
            # hand-marked cancellation: they're EXPECTED to be absent from
            # ESPN, so on the next run they land in pinned_cancelled above
            # and never re-enter this branch. That's what makes this
            # idempotent across a 5-minute cron.
            orphaned = still_within_grace + confirmed_replaced + exceeded_grace
        new_order.extend(orphaned)
        # Pinned rows go back where they WERE, not onto the end.
        #
        # `new_order.extend(pinned)` was wrong in a way that only shows up
        # once a pinned row needs to sit in a specific place: pinned rows are
        # precisely the ones ESPN can't order for us (cancelled bouts it has
        # dropped, hand-added bouts it hasn't published), so appending them
        # is not "ESPN's order" -- it's no order at all. Any hand-set
        # position would be silently undone on the next 5-minute refresh.
        #
        # Anchored to the row that preceded it rather than to a raw index:
        # the surrounding card genuinely does get reordered by ESPN, so an
        # index from the old file can point somewhere meaningless in the new
        # one, whereas "after Sousa vs Miranda" survives the fights around it
        # moving. Falls back to appending when the anchor itself is gone.
        original_order = [_key(r) for r in rows]
        for p in pinned:
            try:
                pos = original_order.index(_key(p))
            except ValueError:
                new_order.append(p)
                continue
            anchor = original_order[pos - 1] if pos > 0 else None
            if anchor is None:
                new_order.insert(0, p)
                continue
            anchor_positions = [i for i, r in enumerate(new_order) if _key(r) == anchor]
            if anchor_positions:
                new_order.insert(anchor_positions[0] + 1, p)
            else:
                new_order.append(p)

        if [(_key(r), r["card_position"]) for r in new_order] != before_snapshot:
            corrected += 1
            print(f"[card_discovery] re-synced fight order for {event_name!r} against ESPN's current card")

        reordered_groups.append(pd.DataFrame(new_order))

    # THE CARD FILE IS WRITTEN LAST, AND THE ORDER IS THE WHOLE POINT.
    #
    # These are three separate files and there is no transaction across them,
    # so the only protection available is choosing which one is allowed to be
    # the survivor of a crash. Writing the card FIRST was the wrong choice, and
    # uniquely so, because of the pinning rule documented above: once a row
    # lands with cancelled=true it is collected into `pinned` on every
    # subsequent run and never re-enters the branch that populates
    # `newly_cancelled`. That is what makes the resync idempotent under a
    # 5-minute cron -- and it also makes _void_predictions_for ONE-SHOT. Any
    # interruption between the card write and the void (an exception in either
    # of the two calls, the runner killing the job mid-pass) therefore left the
    # fight permanently cancelled on the card while its prediction stayed live
    # in predictions_log.csv, feeding the accuracy, confidence-tier, lock and
    # units math that _void_predictions_for's own docstring says it must be
    # excluded from. Not self-healing: the next run sees nothing left to do.
    # generate_site.py catches and prints exceptions from this function and
    # renders the page anyway, so the corruption would have shipped quietly.
    #
    # Inverted, every partial outcome is recoverable. All three writes are
    # idempotent, so re-running a prefix costs nothing, and a crash before the
    # card is persisted means the cancellation was simply not recorded yet --
    # the next tick sees the same orphaned rows, reaches the same conclusion,
    # and does the whole thing again.
    if newly_cancelled:
        _void_predictions_for(newly_cancelled)
    if short_notice_targets:
        _flag_short_notice(short_notice_targets)
    if corrected or mutated:
        pd.concat(reordered_groups, ignore_index=True).to_csv(future_cards_path, index=False)
    return corrected


def _flag_short_notice(names: set[str], fighters_path: str = "data/fighters.csv") -> int:
    """
    Set short_notice=1 for fighters who stepped into a bout as a replacement.

    matchup_model reads this column and applies SHORT_NOTICE_PENALTY (70 Elo,
    literature-derived, ~10pp at even odds). Only ever SETS the flag -- never
    clears it, because clearing is already handled elsewhere once the
    fighter's bout result is logged, and a resync has no business deciding a
    fighter is no longer short-notice.

    Idempotent: a fighter already flagged is skipped, so the 5-minute cron
    doesn't rewrite fighters.csv on every pass.
    """
    try:
        fighters = pd.read_csv(fighters_path)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return 0
    if "name" not in fighters.columns:
        return 0
    if "short_notice" not in fighters.columns:
        fighters["short_notice"] = 0

    def _fold(v) -> str:
        folded = unicodedata.normalize("NFKD", str(v)).encode("ascii", "ignore").decode()
        return re.sub(r"[^a-z0-9 ]", " ", folded.lower()).strip()

    wanted = {_fold(n) for n in names}
    mask = fighters["name"].map(_fold).isin(wanted)
    # Only rows not already flagged -- this is what makes it idempotent.
    already = pd.to_numeric(fighters["short_notice"], errors="coerce").fillna(0) > 0
    to_set = mask & ~already
    if not to_set.any():
        return 0
    fighters.loc[to_set, "short_notice"] = 1
    fighters.to_csv(fighters_path, index=False)
    print(f"[card_discovery] flagged {int(to_set.sum())} fighter(s) short_notice=1 after a replacement: "
          f"{list(fighters.loc[to_set, 'name'])}")
    return int(to_set.sum())


def void_predictions_for_cancelled_fights(
        card_paths: tuple = ("data/fight_cards.csv", "data/future_cards.csv"),
        predictions_path: str = "data/predictions_log.csv") -> int:
    """
    Every cancelled fight's pick is voided -- as an invariant, not an event.

    _void_predictions_for is driven by `newly_cancelled`, which is populated
    only in the branch that FIRST marks a row cancelled. The resync's own
    comment says what that costs: once a row lands with cancelled=true it is
    collected into `pinned` on every later run and never re-enters that
    branch, so the void is ONE-SHOT and "not self-healing: the next run sees
    nothing left to do". Anything that misses the single moment is stranded
    permanently.

    On 2026-10-13 six fights on UFC Fight Night: Buckley vs. Malott were
    cancelled on the card and still carried live picks -- Horth/Cerminara,
    Mahjoub/Faglier, Cerminara/Stiller, LeBlanc/Urbina, Jourdain/Cuamba,
    Mahjoub/Sutherland. All six cancellations were legitimate: real
    replacements and withdrawals, verified fighter by fighter. The picks were
    feeding accuracy, confidence-tier, lock and units math that
    _void_predictions_for's docstring says they must be excluded from, and
    the health strip had been saying so on the live site.

    The likeliest route is a cancellation inherited when a card promotes from
    future_cards into fight_cards: already cancelled on arrival, so never new
    to the file that now holds it. Rather than chase which branch dropped it,
    this reconciles the state every build. The question stops being "did we
    catch the moment" and becomes "does the file agree with itself".

    Cheap and idempotent: _void_predictions_for skips rows already voided and
    writes nothing when there is nothing to change, so the steady-state cost
    is one read of each file.
    """
    pairs: list[tuple[str, str]] = []
    for path in card_paths:
        try:
            df = pd.read_csv(path)
        except (FileNotFoundError, pd.errors.EmptyDataError, OSError):
            continue
        if "cancelled" not in df.columns or df.empty:
            continue
        flagged = df["cancelled"].astype(str).str.strip().str.lower() == "true"
        for _, r in df[flagged].iterrows():
            a = str(r.get("fighter_a") or "").strip()
            b = str(r.get("fighter_b") or "").strip()
            if a and b:
                pairs.append((a, b))
    if not pairs:
        return 0
    return _void_predictions_for(pairs, predictions_path)


def _void_predictions_for(pairs: list[tuple[str, str]],
                          predictions_path: str = "data/predictions_log.csv") -> int:
    """
    Void the predictions belonging to fights just marked cancelled.

    Same effect as scripts/mark_fight_cancelled.py's second step: track_record
    skips voided rows entirely, so the pick never enters accuracy,
    confidence-tier, lock or units math in either direction -- exactly as if
    it had never been made. The Locks display still shows it, flagged
    cancelled, because it genuinely WAS the lock; only the stats treat it as
    nonexistent.

    This is the one genuinely destructive thing the resync does, which is why
    the two callers above are held to different standards of evidence: the
    replacement path acts immediately because a fighter being rebooked
    against someone else is corroborating evidence, while plain absence has
    to survive the orphan-streak grace first.

    Idempotent: rows already voided are left alone.
    """
    try:
        preds = pd.read_csv(predictions_path)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return 0
    # BOTH columns, because the apply below dereferences both. Guarding only
    # fighter_a meant a log missing fighter_b raised KeyError from inside the
    # apply -- and since this is the last of the resync's three writes, that
    # exception is exactly the interruption the write ordering above is there
    # to survive. Cheap to make it a no-op instead: a schema gap is not
    # something this function can act on either way.
    if preds.empty or not {"fighter_a", "fighter_b"} <= set(preds.columns):
        return 0
    if "voided" not in preds.columns:
        preds["voided"] = False
    # An all-empty flag column reads back from CSV as float64 (all-NaN), and
    # pandas 2.x raises when assigning bool True into float64 -- same coercion
    # scripts/mark_fight_cancelled.py already does for this exact reason.
    preds["voided"] = preds["voided"].astype("object")

    def _fold(v) -> str:
        folded = unicodedata.normalize("NFKD", str(v)).encode("ascii", "ignore").decode()
        return re.sub(r"[^a-z0-9 ]", " ", folded.lower()).strip()

    targets = {frozenset({_fold(a), _fold(b)}) for a, b in pairs}
    row_keys = preds.apply(lambda r: frozenset({_fold(r["fighter_a"]), _fold(r["fighter_b"])}), axis=1)
    already = preds["voided"].astype(str).str.strip().str.lower() == "true"
    to_void = row_keys.isin(targets) & ~already
    if not to_void.any():
        return 0
    preds.loc[to_void, "voided"] = True
    preds.to_csv(predictions_path, index=False)
    print(f"[card_discovery] voided {int(to_void.sum())} prediction(s) for newly-cancelled fight(s)")
    return int(to_void.sum())


def _fetch_espn_full_card(event_name: str, event_date: str) -> list[dict]:
    """Fetches one event's complete fight card from ESPN's scoreboard and
    transforms it into future_cards.csv's row schema. Never raises --
    returns [] on any failure, same convention as the rest of this
    project's external-data code."""
    # SEARCH A DAY EITHER SIDE, and do not trust the calendar's date.
    #
    # The calendar's startDate is a UTC timestamp for an event that happens on
    # a US evening, so it lands on the FOLLOWING day whenever the card starts
    # late enough -- and inconsistently, because a 10pm ET pay-per-view rolls
    # over while a 7pm ET Fight Night does not. Querying the scoreboard with
    # that date returned no events at all, so the name match failed and the
    # event was dropped.
    #
    # This was not a rare miss. It was EVERY untracked event: UFC 331, UFC
    # 332, two Fight Nights and all ten Contender Series cards, every run,
    # while the log said only "could not match". Discovery had effectively
    # stopped adding anything and nothing surfaced that.
    #
    # Found because UFC.com listed six confirmed cards and the site tracked
    # three. The date shown to a reader now comes from the MATCHED EVENT's
    # own date field rather than the calendar's, so a card can never be
    # filed under a day it isn't on.
    base = pd.Timestamp(event_date)
    matched = None
    single_candidates = []
    for offset in (0, -1, 1):
        day = (base + pd.Timedelta(days=offset)).strftime("%Y%m%d")
        try:
            resp = requests.get(ESPN_SCOREBOARD_URL, params={"dates": day},
                                headers=BASE_HEADERS, timeout=REQUEST_TIMEOUT)
            resp.raise_for_status()
            events = resp.json().get("events", [])
        except (requests.RequestException, ValueError) as e:
            print(f"[card_discovery] ESPN fetch failed for {event_name!r} on {day}: {e}")
            continue
        hit = next((ev for ev in events if ev.get("name") == event_name), None)
        if hit is not None:
            matched = hit
            break
        if len(events) == 1:
            single_candidates.append(events[0])
    if matched is None and len(single_candidates) == 1:
        # A date-scoped query usually returns exactly one UFC event. Only
        # accept this when ONE day in the window produced a lone event --
        # two would mean guessing which is ours.
        matched = single_candidates[0]
    if matched is None:
        print(f"[card_discovery] ESPN: could not match {event_name!r} near {event_date} "
              f"(searched {event_date} +/- 1 day)")
        return []

    # Prefer the event's OWN date over the calendar's UTC-shifted one.
    actual = matched.get("date")
    if actual:
        try:
            local = pd.Timestamp(actual).tz_convert("America/New_York") \
                    if pd.Timestamp(actual).tzinfo else pd.Timestamp(actual)
            resolved = local.date().isoformat()
            if resolved != event_date:
                print(f"[card_discovery] {event_name!r}: calendar said {event_date}, "
                      f"ESPN's event date is {resolved} -- using {resolved}")
            event_date = resolved
        except (ValueError, TypeError):
            pass

    competitions = matched.get("competitions", [])
    positions = _infer_card_positions(competitions)

    venue = (competitions[0].get("venue") if competitions else {}) or {}
    address = venue.get("address", {})
    location_parts = [p for p in [venue.get("fullName"), address.get("city"), address.get("state") or address.get("country")] if p]
    event_location = ", ".join(location_parts)

    prelims_time_et = None
    main_card_time_et = None
    rows = []
    for i, comp in enumerate(competitions):
        competitors = comp.get("competitors", [])
        if len(competitors) != 2:
            continue
        by_order = sorted(competitors, key=lambda c: c.get("order", 99))
        a_name = by_order[0].get("athlete", {}).get("fullName")
        b_name = by_order[1].get("athlete", {}).get("fullName")
        if not a_name or not b_name:
            continue
        if is_placeholder_fighter_name(a_name) or is_placeholder_fighter_name(b_name):
            print(f"[card_discovery] skipping not-yet-confirmed bout ({a_name} vs {b_name}) -- "
                  f"one side is still a placeholder, nothing real to track yet")
            continue

        weight_class, is_womens = _weight_class_from_espn(comp.get("type", {}).get("abbreviation", "Unknown"))
        card_position = positions.get(i, "Main Card")

        start_iso = comp.get("date")
        if start_iso:
            try:
                utc_dt = dt.datetime.fromisoformat(start_iso.replace("Z", "+00:00"))
                et_dt = utc_dt.astimezone(ZoneInfo("America/New_York"))
                if card_position in ("Prelims", "Early Prelims") and (prelims_time_et is None or et_dt.strftime("%H:%M") < prelims_time_et):
                    prelims_time_et = et_dt.strftime("%H:%M")
                # The REAL main-card start, straight from ESPN. Previously the
                # main card was only ever ESTIMATED as a fixed offset from the
                # prelims start, which assumes a constant-length prelim block --
                # it isn't. A standard US card runs 19:00 -> 21:00 (2h) while a
                # short international card runs 10:00 -> 13:00 (3h), because the
                # gap depends on how many prelim fights there are. Reading the
                # published time removes the guess entirely.
                if card_position in ("Main Card", "Main Event") and (main_card_time_et is None or et_dt.strftime("%H:%M") < main_card_time_et):
                    main_card_time_et = et_dt.strftime("%H:%M")
            except (ValueError, TypeError):
                pass

        rows.append({
            "event_name": event_name, "event_date": event_date, "card_position": card_position,
            # CANONICALISED ON THE WAY IN, or this file re-imports the split.
            # ESPN calls one man "Jose Miguel Delgado" while our stats, our
            # spine and our graded record all call him "Jose Delgado" -- so a
            # card written straight from ESPN pointed at a fighter with no
            # per-bout stats and half an Elo history. Fixing the data without
            # fixing the writer would have lasted until the next refresh.
            "weight_class": weight_class,
            "fighter_a": canonical_name(a_name), "fighter_b": canonical_name(b_name),
            "event_start_time_et": None,  # filled in below once the earliest prelims time is known
            "is_womens_division": is_womens, "event_location": event_location,
        })

    # event_start_time_et reflects the Prelims start (existing convention
    # in this file, matching src/schedule.py's DEFAULT_SEGMENT_START usage) --
    # falls back to the earliest fight's time if no fight was classified
    # as Prelims/Early Prelims (e.g. a very short, main-card-only event).
    if prelims_time_et is None and rows:
        all_times = [c.get("date") for c in competitions if c.get("date")]
        if all_times:
            try:
                earliest = dt.datetime.fromisoformat(min(all_times).replace("Z", "+00:00")).astimezone(ZoneInfo("America/New_York"))
                prelims_time_et = earliest.strftime("%H:%M")
            except (ValueError, TypeError):
                prelims_time_et = DEFAULT_START_TIME_ET
    for r in rows:
        r["event_start_time_et"] = prelims_time_et or DEFAULT_START_TIME_ET
        # Left blank when ESPN hasn't published main-card times; the schedule
        # then falls back to its offset estimate rather than inventing one.
        r["event_main_card_time_et"] = main_card_time_et or ""

    # Reversed before billing-order sorting: display order within a given
    # segment (prelims or main) should run from the soonest-to-happen
    # fight at the top down to the earliest -- explicit user preference,
    # not a guess. `rows` here is always freshly fetched from ESPN in
    # forward-chronological order (fight 1 first), never already-reversed
    # stored data, so reversing it on every call is safe and stable --
    # unlike reversing inside _sort_into_billing_order itself, which is
    # ALSO called on existing stored future_cards.csv rows elsewhere
    # (normalize_existing_card_order) that could already be in the
    # correct order; unconditionally reversing there caused a real
    # flip-flopping bug once already (see that function's own docstring).
    # A plain list reversal here correctly flips order WITHIN each
    # segment while leaving segment-level billing order (Main Event
    # first, etc.) untouched, since _sort_into_billing_order re-groups by
    # segment regardless of what order it's handed.
    return _sort_into_billing_order(rows[::-1])


def _fetch_calendar(dates: str | None = None) -> list[dict]:
    """
    One ESPN scoreboard calendar, optionally scoped to a year.

    THE BARE CALL IS NOT "THE FULL YEAR", which is what this used to
    assume. With no `dates` the scoreboard answers for the CURRENT season
    and its calendar stops at the last event of it -- so the further into
    December you are, the less of the future it describes, until in the
    last weeks it lists nothing ahead at all. Observed live: on
    2026-12-13 the bare calendar's final entry was UFC 335 that same day,
    while `?dates=2027` returned eight already-announced cards through
    March. Same API, same shape, same inferred card positions; the only
    difference is the scope.

    Returns [] rather than raising -- a supplementary year failing is not
    a reason to lose the events we did get.
    """
    url = ESPN_SCOREBOARD_URL + (f"?dates={dates}" if dates else "")
    try:
        resp = requests.get(url, headers=BASE_HEADERS, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        leagues = resp.json().get("leagues", [])
        return leagues[0].get("calendar", []) if leagues else []
    except (requests.RequestException, ValueError, IndexError, AttributeError) as e:
        print(f"[card_discovery] calendar fetch failed for dates={dates or 'current'}: {e}")
        return []


def discover_and_append_new_cards(future_cards_path: str = "data/future_cards.csv",
                                   current_event_name: str | None = None,
                                   days_ahead: int = 120) -> int:
    """
    Entry point called from generate_site.py. Returns the number of rows
    added or removed -- never raises. Reads ESPN's scoreboard calendar
    (covers the full year), finds UFC events within `days_ahead` that
    aren't already in future_cards.csv or currently the active card
    (current_event_name), fetches each one's full fight card, and adds
    it. A tracked event whose booking changed (a fighter dropped out,
    the event got renamed for the replacement) is detected by matching
    on event_date against the calendar's current name for that date, and
    the stale entry is replaced -- covering both the case where the new
    name needs fetching fresh, and the case where it's already separately
    tracked (both old and new names present as two "different" events).
    Any other existing row is read but never modified.
    """
    try:
        existing = pd.read_csv(future_cards_path)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        existing = pd.DataFrame(columns=FUTURE_CARDS_COLUMNS)

    known_event_names = set(existing["event_name"].unique()) if "event_name" in existing.columns else set()
    if current_event_name:
        known_event_names.add(current_event_name)

    # Current season first, through the same seam as the supplementary
    # years below -- one place that knows how to read a calendar, so a test
    # can stub one function and drive the whole discovery path.
    calendar = _fetch_calendar()

    today = dt.datetime.now(dt.timezone.utc).date()
    cutoff = today + dt.timedelta(days=days_ahead)

    # EVERY YEAR THE WINDOW TOUCHES, not just this one. The bare response
    # above is the current season only, so from roughly mid-December the
    # window runs months past anything it can describe and discovery had
    # nothing to add -- which is how the forward-looking sections ended up
    # with none of the six already-announced early-2027 cards.
    #
    # Added rather than substituted: the current-season response is still
    # the one that carries the in-progress card, and a year-scoped call is
    # not guaranteed to repeat it.
    for _year in range(today.year + 1, cutoff.year + 1):
        _extra = _fetch_calendar(str(_year))
        if _extra:
            calendar = calendar + _extra
            print(f"[card_discovery] calendar: +{len(_extra)} entries for {_year}")

    # Same event from two scopes is the same event. Keyed on the pair the
    # loops below read, so a duplicate can never be processed twice.
    _seen_cal: set = set()
    _merged = []
    for _entry in calendar:
        _k = (_entry.get("label"), (_entry.get("startDate") or "")[:10])
        if _k in _seen_cal:
            continue
        _seen_cal.add(_k)
        _merged.append(_entry)
    calendar = _merged

    if not calendar:
        print("[card_discovery] ESPN calendar was empty or unavailable this run")
        return 0

    existing_dates_to_names: dict = {}
    if "event_name" in existing.columns and "event_date" in existing.columns:
        for name, date_str in existing[["event_name", "event_date"]].drop_duplicates().itertuples(index=False):
            existing_dates_to_names.setdefault(str(date_str), name)

    # Self-healing: the calendar is ground truth for "what UFC currently
    # calls the event on date X." If an existing tracked event's name
    # doesn't match that, it's a stale pre-replacement name -- including
    # the case where the CURRENT name is already separately tracked too
    # (both "vs. Rountree Jr." and "vs. Guskov" present as two different
    # events), which the discovery loop below can't catch on its own since
    # it skips any calendar entry whose name is already known, before ever
    # checking whether that name replaced something else on the same date.
    calendar_current_name_by_date: dict = {}
    for entry in calendar:
        label, start = entry.get("label"), entry.get("startDate")
        if not label or not start:
            continue
        try:
            d = dt.datetime.fromisoformat(start.replace("Z", "+00:00")).date().isoformat()
        except (ValueError, TypeError):
            continue
        calendar_current_name_by_date[d] = label

    stale_event_names = set()
    for date_str, tracked_name in existing_dates_to_names.items():
        current_name = calendar_current_name_by_date.get(date_str)
        # Only remove the old entry here if the replacement is ALREADY a
        # separately-tracked event with real data -- safe, since nothing is
        # lost. If the replacement isn't tracked yet, leave this alone and
        # let the main loop below fetch it first; that loop only marks an
        # old entry as replaced after confirming the fetch actually
        # succeeded, which this pre-pass must not bypass.
        if current_name and current_name != tracked_name and current_name in known_event_names:
            stale_event_names.add(tracked_name)
            print(f"[card_discovery] '{tracked_name}' is stale -- ESPN now calls this date's event "
                  f"'{current_name}', which is already tracked separately. Removing the stale entry.")

    new_rows = []
    added_events = []
    replaced_event_names = set()
    for entry in calendar:
        label = entry.get("label")
        start = entry.get("startDate")
        if not label or not start or label in known_event_names:
            continue
        if is_excluded_event(label):
            continue
        try:
            event_date = dt.datetime.fromisoformat(start.replace("Z", "+00:00")).date()
        except (ValueError, TypeError):
            continue
        if not (today <= event_date <= cutoff):
            continue

        # Same date, different name than something already tracked -- almost
        # certainly the same booking after a lineup change (a fighter dropped
        # out, a replacement was announced, and the event got renamed for it),
        # not a second, different event UFC happens to be running the same
        # day. Replace the old entry rather than keeping both -- but only
        # once the replacement card is confirmed to actually have fights;
        # marking the old entry for removal before that would lose the event
        # entirely if this fetch fails or comes back empty.
        old_name = existing_dates_to_names.get(event_date.isoformat())

        card_rows = _fetch_espn_full_card(label, event_date.isoformat())
        if not card_rows:
            # SAY SO. This used to fall through in silence: an in-window event
            # whose card ESPN has not published (or whose fetch failed) was
            # dropped with no output at all, every run, forever. UFC.com had
            # six confirmed cards while this tracked three and printed
            # nothing to suggest anything was missing.
            # Not an error -- ESPN genuinely lags UFC.com on card
            # announcements, and an event with no bouts yet is nothing to add.
            # But it has to be visible, because "ESPN has not published it
            # yet" and "our fetch is broken" look identical from the outside.
            print(f"[card_discovery] {event_date} '{label}': ESPN returned no fights "
                  f"-- not added this run (will retry next run)")
            continue
        if card_rows:
            if old_name and old_name != label:
                print(f"[card_discovery] '{old_name}' appears to have become '{label}' (same date, {event_date}) "
                      f"-- likely a lineup change, replacing the old entry rather than tracking both")
                replaced_event_names.add(old_name)
            new_rows.extend(card_rows)
            added_events.append(label)
            known_event_names.add(label)  # avoid double-adding if the calendar lists it twice

    all_removed = stale_event_names | replaced_event_names
    if not new_rows and not all_removed:
        return 0

    if all_removed:
        existing = existing[~existing["event_name"].isin(all_removed)]

    combined = pd.concat([existing, pd.DataFrame(new_rows)], ignore_index=True) if new_rows else existing
    combined = _stamp_bout_order(combined)
    combined.to_csv(future_cards_path, index=False)
    if added_events:
        print(f"[card_discovery] added {len(added_events)} new card(s): {', '.join(added_events)} ({len(new_rows)} fights)")
    return len(new_rows) + len(all_removed)
