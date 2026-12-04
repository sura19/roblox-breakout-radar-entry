[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/sura19/roblox-breakout-radar-entry/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/sura19/roblox-breakout-radar-entry/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar: Rank the Next Roblox Breakout

A Node.js 22 program (`main.ts`, standard library only) that reads one
Roblox snapshot and writes the up-to-10 eligible games (under 25,000
visits) most likely to pass 100,000 visits within the next 30 days.

## How it works

A lognormal growth-factor model, fitted on the 12 public practice
snapshots (ridge OLS, lambda 10, on the log of the realised daily growth
factor of 2,325 eligible games; residual sigma 0.674):

1. **Current level** — the median of the last 3 active days, ignoring
   one-day spike days (a day >= 4x the median of the earlier active days
   whose followers fall back), so a spike never inflates the level.
2. **Growth needed** — `(100000 - visits) / (30 * level)`: the daily
   growth factor the game must sustain.
3. **P(breakout)** — a ridge regression predicts `log(growth factor)`
   from the log-linear trend slope, favorites/visits, session length,
   shape flags (new launch / spike / fading / steady grower), the
   platform drift, and `log(level)`; the breakout probability is the
   normal tail `P(growth >= needed)` with the fitted residual sigma.
   Strongest weights: trend slope +0.233, steady grower +0.200,
   one-day spike −0.276.
4. **Week type** — the platform drift (median last-7/first-7 ratio of
   established games) detects the week: below 0.90 the list is empty
   (no-breakout weeks), at most 3 picks in quiet weeks, 6 in normal
   weeks, 10 in viral weeks. Picks below a rank-dependent probability
   threshold (0.18 / 0.12 / 0.08) are dropped.

No names, creators, ids or dates are used — they carry no signal. No
network, no clock, no randomness: the output is fully deterministic.

## Run

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output node main.ts
```

Reads every `<id>.in` in the input directory and writes
`<id>.out` as `{"ranked": [...]}`.

## Dev results (kit checker, Node 22)

13/13 public examples pass — 100/100 dev points:

| case | week | score | bar | result |
|------|------|-------|-----|--------|
| ex1 | example | 1.000 | 1.0 | pass, `["g114"]` |
| p01 | quiet | 0.613 | 0.4 | pass |
| p02 | quiet | 0.613 | 0.4 | pass |
| p03 | quiet | 0.765 | 0.4 | pass |
| p04 | normal | 0.509 | 0.4 | pass |
| p05 | normal | 0.454 | 0.4 | pass |
| p06 | normal | 0.491 | 0.4 | pass |
| p07 | viral | 0.555 | 0.4 | pass |
| p08 | viral | 0.848 | 0.4 | pass |
| p09 | viral | 0.420 | 0.4 | pass |
| p10 | no-breakout | 1.000 | 0.4 | pass, `[]` |
| p11 | no-breakout | 1.000 | 0.4 | pass, `[]` |
| p12 | no-breakout | 1.000 | 0.4 | pass, `[]` |

Leave-one-case-out cross-validation on the 12 practice snapshots also
passes 12/12 at bar 0.4 (and 12/12 at bar 0.2); 7/12 at bar 0.6.
Runtime ~150 ms per test (cap 2 s), byte-identical across two runs.
