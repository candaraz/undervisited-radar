# Undervisited Radar

[![Competition](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/competitions/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/candaraz/undervisited-radar/reward.svg)](https://make.fun/competitions/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/candaraz/undervisited-radar/rank.svg)](https://make.fun/competitions/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A Node 22 program (standard library only) that reads one snapshot of Roblox
games and ranks the under-25,000-visit titles most likely to pass 100,000
visits within the next 30 days.

## Run

```sh
node main.ts --input snapshot.in --output out/
```

The answer is written as `{"ranked": [...]}` — at most ten game ids,
likeliest first. With `MAKEFUN_OUTPUT_DIR` set and no `--output`, the answer
goes to `$MAKEFUN_OUTPUT_DIR/<id>.out`.

## Method

Each eligible game is described by 19 features from the snapshot alone:
recent level, log-linear growth slopes (whole window, last week, last three
days), first/second-half acceleration, the second-half to first-half mean
ratio, new-launch flag and debut strength, log age, favorites share, session
length, a single-spike term, a spike-fade term, log distance to 100k, recent
volatility, level versus the snapshot median, last-day momentum, visited-day
coverage, and slope persistence (growth sustained through both halves).

Two linear models fitted on the kit's 12 public practice snapshots score
those features: a ridge regression predicting log total visits a month out,
turned into a probability against the visits still needed, and a logistic
regression predicting breakout directly. They blend 0.7 / 0.3.

A week-type gate — the median second-half / first-half ratio across all
games — decides the list: below 0.91 the week is dead and the answer is
empty; otherwise the list holds 3 (quiet), 6 (normal) or 10 (viral) picks,
keeping only games with blended probability at least 0.05.

On the 13 public examples the program passes 12 of 12 practice cases
(mean score about 0.67) and the brief example; the three no-breakout weeks
score exactly 1.0 through the empty list. The run is deterministic: no
clock, randomness or network.
