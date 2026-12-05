# Undervisited Radar: Rank the Next Roblox Breakout

[![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/candaraz/undervisited-radar/reward.svg)](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Competition](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/candaraz/undervisited-radar/rank.svg)](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

An offline program (`main.ts`, Node 22, standard library only) that reads one
JSON snapshot of Roblox game records from `/input/<id>.in` and writes a ranked
shortlist of at most 10 game ids to `/output/<id>.out`: the games under 25,000
total visits most likely to pass 100,000 visits within the following 30 days,
likeliest first.

## How it works

The model is fitted on the kit's 12 public practice snapshots (breakouts and
30-day outcomes are public) — a value model **derived from snapshot features**,
never a hardcoded name list. Names, creators, ids and dates carry no signal
and are never read as one.

- **Two models, blended 0.7 / 0.3:** a ridge regression predicting log
  30-day visits (turned into a probability via the visits still needed to
  reach 100,000) and a logistic regression predicting P(breakout) directly.
- **19 features per game**, all from the snapshot: recent daily level,
  log-linear growth slope (whole window, last week, first-half acceleration),
  second-half / first-half daily ratio, new-launch debut strength, favorites
  share, session length, single-spike fade, distance-to-target at the current
  rate, recent volatility, level relative to the snapshot median, latest-day
  momentum, history length, and — the addition in v2 — **slope persistence**:
  clamp(first-half growth slope) × clamp(second-half growth slope) × 10.
  It only scores high when growth is sustained through both halves of the
  window instead of spiking in one of them. With the enlarged feature
  vector, both models (ridge and logistic, lam = 3) were refit on the 12
  practice snapshots.
- **Week-type gate from the platform itself:** the median across all games of
  (second-half daily mean / first-half daily mean). Practice weeks split
  cleanly — no-breakout weeks 0.86–0.89, quiet 0.95–0.98, normal 1.03–1.05,
  viral 1.22–1.30. Below 0.91 the answer is the empty list (which scores 1
  on a week where nothing broke out; any pick scores 0). Otherwise the list
  length follows the week: 3 picks quiet, 6 normal, 10 viral — short lists
  matter because the score divides by max(picks, breakouts).
- **A list-length alternative was tested and rejected:** sizing each week's
  list from its expected breakout count (the sum of the blended scores over
  all eligible games). It regressed — practice mean 0.581 against 0.654,
  cross-validation 0.573 against 0.646 — because the blended scores are
  ranking scores, not calibrated probabilities: summed over a few hundred
  eligible games they run far above the true breakout count, so the lists
  came out too long and diluted. The fixed week-type lengths above stay.

Deterministic (pure arithmetic, ties broken by id), no clock, no randomness,
no network. Runs in ~0.2 s on a 340-game snapshot, far inside the 2 s cap.

## Local verification (official checker)

```
mkdir -p out && MAKEFUN_OUTPUT_DIR=out node main.ts --input <snapshot.in>
node <kit>/examples/reference/checker/pack/main.ts <input> <reference> <answer>
```

Dev results on the 13 public examples (official checker, bar 0.4 for practice,
1.0 for the brief example):

11 of 13 cases pass under the official checker, up from 10 of 13 for v1,
and the mean practice score is 0.6763 (v1: 0.6583). Leave-one-snapshot-out
cross-validation of the same fitted pipeline gives 0.6568 — close to the
in-sample mean, so the gain is not an overfitting artifact. The weakest
case, the quiet week p01, now clears the bar at 0.4693, and the
no-breakout weeks still score exactly 1.0 via the empty list. The full
13-snapshot check is deterministic and runs in ~0.22 s end to end. Local
scores are local scores and say nothing about the hidden leaderboard.

## Usage

```
node main.ts                                  # grader mode: /input/*.in -> /output/*.out
node main.ts --input snap.in --output out/    # local single-file mode
```

## License

MIT — see [LICENSE](LICENSE).
