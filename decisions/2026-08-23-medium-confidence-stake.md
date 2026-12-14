# Medium Confidence: stake cut to 2U, and a pre-registered test

**Decided 2026-08-23. Effective 2026-08-25. Test resolves at n = 75 Medium picks.**

This file exists so the decision is made *before* the data arrives. After two more
cards the temptation will be to read whatever happened as confirmation of whichever
answer is convenient. Writing the rule down now is what stops that.

---

## What was observed

Seven cards, 88 graded picks, priced at the real market odds published at pick time.

| tier | n | win | model said | market implied | units | ROI |
|---|---|---|---|---|---|---|
| Lock of the Week | 9 | 100.0% | 83.6% | 69.5% | +46.96 | +52.2% |
| High Confidence | 11 | 90.9% | 80.3% | 73.2% | +11.80 | +21.5% |
| **Medium Confidence** | **35** | **57.1%** | **66.7%** | **60.8%** | **−7.01** | **−6.7%** |
| Low Confidence | 33 | 72.7% | 54.6% | 56.0% | +11.69 | +35.4% |

Calibration, all 88 picks:

| model says | n | actual | gap |
|---|---|---|---|
| 45–55% | 16 | 68.8% | +16.7pp |
| 55–60% | 17 | 76.5% | +19.4pp |
| **60–65%** | **14** | **50.0%** | **−12.6pp** |
| **65–70%** | **13** | **53.8%** | **−14.1pp** |
| 70–75% | 8 | 75.0% | +3.0pp |
| 75–85% | 14 | 92.9% | +13.4pp |
| 85–100% | 6 | 100% | +12.7pp |

Underconfident everywhere except one window in the middle, and the whole of Medium's
loss sits in it. The 60–65% slice alone is −9.83U over 14 picks; Medium at 0.65 and
above is +2.82U.

Bucketing every pick by model edge over the market instead, all five buckets are
profitable (+8.2%, +16.1%, +44.6%, +16.5%, +45.2%). The directional signal is not the
problem.

## What was NOT concluded

**The dip is not statistically significant, and nothing here treats it as though it
were.**

For the 60–70% band, n = 27 with 14 wins:

- P(≤ 14 wins | the model's own probabilities are correct) = **10.7%**
- P(≤ 14 wins | the *market's* implied probabilities are correct) = **34.8%**

The 60–65 slice alone: 23.9% and 46.9%. Medium's 3/11 against market underdogs, which
looked like a smoking gun: 42.7%. Medium's −7.01U is inside ordinary variance for 35
picks at a ~61% break-even, and may well revert.

That cuts both ways: at these sample sizes Low's +35.4%, High's 95% and 9/9 on Locks
are not established either. No tier structure should be rebuilt on any of them.

## What was decided, and why

**Medium's stake goes 3U → 2U, effective 2026-08-25, forward only.**

The defensible criticism is not "this tier loses money" — that is not known. It is that
the 5/3/1 ladder was set a priori from the labels' names and never from evidence, and
that Medium was carrying **three times** Low's stake while underperforming it on every
measure, at **37% of all units risked and 40% of all picks.**

Cutting to 2U removes a multiple that had no basis in the first place, keeps the ladder
monotonic with the model's stated confidence, and leaves the tier standing so the test
below can run.

Forward only is not negotiable. Restaking history would rewrite every published figure
on the site — and note the direction it would move them: the retroactive version of this
change reports **+65.77U instead of +63.44U**. A stake edit that quietly improves the
track record is precisely the thing this product cannot be caught doing. Enforced by
`scripts/check_stake_schedule.py`, which fails CI if any published figure moves.

## What was rejected

**Folding Medium into Low.** It averages the second-best cohort on the board into the
worst (merged: +13.8% ROI, against Low's +35.4% standalone). Almost all of the apparent
benefit is the stake change, not the merge — Medium alone restaked to 1U goes from
−7.01U to −2.33U, which is essentially the entire gain. It makes the question
permanently unanswerable. And the ledger holds 36 rows stamped `Medium Confidence` in an
append-only file, so a merge means either rewriting published history or carrying a
display mapping forever.

## The test

**At n = 75 graded Medium Confidence picks**, evaluated once, no peeking-and-deciding
in between:

| outcome at n = 75 | action |
|---|---|
| cumulative units **> 0** | restore 3U; the dip was variance |
| units **≤ 0** but ROI **> −5%** | hold at 2U, re-test at n = 125 |
| ROI **≤ −5%** | cut to 1U and stop publishing Medium as an actionable tier — show the pick, drop the stake |
| ROI **≤ −5%** *and* the 60–70% calibration gap is still **worse than −10pp** | the band is a model defect, not variance: fix the model, do not re-tier around it |

Measured on Medium picks **graded from 2026-08-25 onward** — the cohort that ran under
the new stake — reported alongside the full-history figure so neither can be
cherry-picked.

`compute_track_record()` prints a `[track_record] PRE-REGISTERED TEST DUE` line once the
threshold is reached, so this does not depend on anyone remembering.

## What is deliberately not being changed

- **The model.** No re-fit, no re-tuning of the 60–70% band. At p = 0.11 that would be
  fitting to noise, and it would also destroy the test.
- **The tier boundaries.** Raising Medium's floor from 0.60 to 0.65 would have turned
  −7.01U into +2.82U on the same data. That is fitting to n = 14.
- **The Medium-vs-market-underdog rule** (3/11, model said 65.4%, market implied 34.9%).
  The most interesting pattern in the data and the least supported. Revisit at n ≥ 30.

---

# Outcome — resolved 2026-12-14 at n = 115

**Row 3 fired. Medium goes to the 1U floor effective 2026-12-15 and stops being
published as an actionable tier.**

## The two figures the test commits to

| cohort | n | units | staked | ROI | win rate |
|---|---|---|---|---|---|
| **2U, graded from 2026-08-25** (the primary measure) | **80** | **−14.25** | 160.0U | **−8.9%** | 57.5% |
| 3U, pre-decision (the original observation, for reference) | 35 | −7.01 | 105.0U | −6.7% | 57.1% |
| Full history (the companion figure) | 115 | −21.26 | 265.0U | −8.0% | 57.8% |

Both the primary and the companion are past `ROI ≤ −5%`, so the two cannot be
played off against each other. Splitting the record by the stake each pick was
graded at reproduces the 3U row of the original table exactly — −7.01U, −6.7%,
20/35 — which is the check that the split is the right one and not a
reconstruction.

**Row 4 did not fire.** It needs the 60–70% calibration gap to still be worse
than −10pp. Over all 276 graded picks that band is n = 88, model 64.6%, actual
58.0%, **gap −6.7pp**. So this is not being treated as a model defect and
nothing is re-fit.

## Why this is now a finding where n = 35 was not

The 2026-08-23 note was explicit that −7.01U at n = 35 was inside ordinary
variance. At n = 115 it is not, by the same test:

- P(≤ 67 wins in 115 | the model's own probabilities are correct) = **3.1%**.
  On the 80-pick test cohort alone, 6.0%. The equivalent figure in August was
  10.7%.
- The win rate is **stable across both stake regimes** — 57.1% then 57.5%,
  against a model-stated 66.4%. That is a level, not a swing.
- It is **not one card.** Across the 15 cards in the 2U cohort Medium lost on
  **11 of 15**, median −1.62U, worst −5.11U (Hooker vs. Parnasse, 2/5), best
  +7.21U (UFC 333, 5/7). Excluding the single worst card it is still −9.14U
  over 75 picks. This is the "4.2× worse than baseline" artefact from CLAUDE.md
  §7 checked for and ruled out.

## The hypothesis that did NOT survive

The original note said "the whole of Medium's loss sits in" the 60–65% window,
−12.6pp at n = 14. **It largely reverted: −2.8pp at n = 47.** The tier
underperforms; the reason given for it in August was wrong.

What is negative now is 65–70% at −11.1pp (n = 41, P = 9.1%) and a newly
negative 70–75% at −11.1pp (n = 31, which was +3.0pp at n = 8). **Neither is
being reported as a finding.** They are sub-bands picked out after the fact from
seven comparisons, which is exactly the argmax/selection artefact §7 and the
August note both warn about, and at P = 0.09 neither clears on its own terms
either. Recorded here as something to watch, with no action attached.

## What changed in the code

- `STAKE_SCHEDULE` gains `("2026-12-15", {… "Medium Confidence": 1.0 …})`,
  newest-first, **forward only**. 2026-12-15 sits between cards by
  construction: the last result graded 2026-12-13 (UFC 335), the next card is
  2027-01-23. `scripts/check_stake_schedule.py` passes unchanged — its frozen
  cohort ends 2026-08-23, so no published figure moves.
- Medium still grades at 1U rather than at nothing. A tier priced at zero is a
  tier that can never be checked again, and row 2's `re-test at n = 125` logic
  only means anything if measurement continues.
- `MEDIUM_UNSTAKED_FROM` drives an explicit marker on every Medium pick on the
  card — the pick and its probability are unchanged, the marker states that the
  tier is not staked and why. The units caption says the same once, because
  with Medium at the floor the ladder now reads "1U medium · 1U low", which
  without an explanation looks like a typo rather than a decision.
- `PREREGISTERED_MEDIUM_RESOLVED` closes the test, so the
  `[track_record] PRE-REGISTERED TEST DUE` line stops printing on every build.

## Worth stating plainly

**No real money changes.** The plays ledger has backed only Lock of the Week and
High Confidence since the changeover — all 16 rows — so no stake on a Medium
pick was ever actually placed. What row 3 removes is the tier-size figure and
the presentation of Medium as a call to back, not a wager. The pre-registered
action is carried out in full regardless; this is context for how much it moves,
not a reason to soften it.

## One deviation from the pre-registration, recorded rather than hidden

The test was due at n = 75 and was resolved at n = 115, so roughly eight cards
of Medium picks landed between the threshold and the reading. Those 40 picks are
included in every figure above. The threshold fired on schedule and printed on
every build from n = 75 onward; the delay was in acting on it, not in measuring.
It cuts against the pre-registration's intent — more data than was committed to,
read at a moment of our choosing — and it is noted because the direction it
could bias in is unknowable from here. The 75-pick cohort would have resolved to
the same row: −12.81U on 150.0U staked, ROI −8.5%, 43/75.
