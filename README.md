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
- **18 features per game**, all from the snapshot: recent daily level,
  log-linear growth slope (whole window, last week, first-half acceleration),
  second-half / first-half daily ratio, new-launch debut strength, favorites
  share, session length, single-spike fade, distance-to-target at the current
  rate, recent volatility, level relative to the snapshot median, latest-day
  momentum, and history length.
- **Week-type gate from the platform itself:** the median across all games of
  (second-half daily mean / first-half daily mean). Practice weeks split
  cleanly — no-breakout weeks 0.86–0.89, quiet 0.95–0.98, normal 1.03–1.05,
  viral 1.22–1.30. Below 0.91 the answer is the empty list (which scores 1
  on a week where nothing broke out; any pick scores 0). Otherwise the list
  length follows the week: 3 picks quiet, 6 normal, 10 viral — short lists
  matter because the score divides by max(picks, breakouts).

Deterministic (pure arithmetic, ties broken by id), no clock, no randomness,
no network. Runs in ~0.2 s on a 340-game snapshot, far inside the 2 s cap.

## Local verification (official checker)

```
mkdir -p out && MAKEFUN_OUTPUT_DIR=out node main.ts --input <snapshot.in>
node <kit>/examples/reference/checker/pack/main.ts <input> <reference> <answer>
```

Dev results on the 13 public examples (official checker, bar 0.4 for practice,
1.0 for the brief example):

| case | score | | case | score |
|---|---|---|---|---|
| ex1 | 1.0000 ✅ | | p07 (viral) | 0.7027 ✅ |
| p01 (quiet) | 0.2346 | | p08 (viral) | 0.7530 ✅ |
| p02 (quiet) | 0.2961 | | p09 (viral) | 0.7467 ✅ |
| p03 (quiet) | 0.7654 ✅ | | p10 (none) | 1.0000 ✅ |
| p04 (normal) | 0.5842 ✅ | | p11 (none) | 1.0000 ✅ |
| p05 (normal) | 0.4935 ✅ | | p12 (none) | 1.0000 ✅ |
| p06 (normal) | 0.3226 | | | |

10 of 13 cases pass (76 of 100 dev points); mean practice score 0.651.
Leave-one-snapshot-out cross-validation of the same fitted pipeline: mean
0.652, 9 of 12 practice cases pass — the in-sample numbers are not an
overfitting artifact. Quiet weeks are the weak spot (few breakouts, noisy
signal); viral and no-breakout weeks are strong. Local scores are local
scores and say nothing about the hidden leaderboard.

## Usage

```
node main.ts                                  # grader mode: /input/*.in -> /output/*.out
node main.ts --input snap.in --output out/    # local single-file mode
```

## License

MIT — see [LICENSE](LICENSE).
