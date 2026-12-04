// Undervisited Radar: rank the next Roblox breakout.
//
// Approach: a lognormal growth-factor model. For every eligible game we
// estimate its current daily level (spike-aware median of the last active
// days) and the daily growth factor it would need to reach 100k visits in
// 30 days. A ridge regression fitted on the 12 public practice snapshots
// predicts log(growth factor) from the trend slope, the favorites ratio,
// the session length, shape flags and the platform drift; the breakout
// probability is the normal tail P(growth >= needed) under the fitted
// residual sigma. Games are ranked by that probability, and the list
// length follows the detected week type: empty when the platform drifts
// down hard (a no-breakout week), short in quiet weeks, longer in viral
// weeks where many games break out. Names, creators, ids and dates carry
// no signal and are never used. No network, no clock, no randomness.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

type Game = {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

// Fitted on the 12 public practice snapshots (ridge OLS on the log of the
// realised daily growth factor, lambda 10; residual sigma 0.6738).
// Features, in order: slope, fav, sess, is_new, is_spike, is_fading,
// is_grower, drift, log_lvl. Each feature is standardised with its
// training mean/sd before the weight is applied.
const BIAS = -0.03105249825083948;
const SIGMA = 0.6738124808628609;
const W = [
  0.23333348063531897, 0.04869199139284246, 0.08011316873029596,
  0.013080113355839161, -0.27628869501772824, -0.1551636749418905,
  0.19999301778335732, 0.11574789456987833, -0.06269253605360713,
];
const MEAN = [
  0.017927709102305137, 0.052325606350446856, 0.6859075268817204,
  0.12731182795698925, 0.10193548387096774, 0.1432258064516129,
  0.09419354838709677, 0.0054532282449419505, 4.638058395093082,
];
const SD = [
  0.08152640135834388, 0.029315632385092383, 0.3626238224524317,
  0.3333219561013634, 0.3025634495423388, 0.35030297574799163,
  0.29209779839866035, 0.13813253373011183, 1.5491981328334403,
];

function median(xs: number[]): number {
  const s = [...xs].sort((a, b) => a - b);
  const n = s.length;
  if (n === 0) return 0;
  return n % 2 === 1 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2;
}

function mean(xs: number[]): number {
  return xs.length === 0 ? 0 : xs.reduce((a, b) => a + b, 0) / xs.length;
}

// A day is a one-day spike when it towers (>=4x) over the median of the
// earlier active days and the days after it fall back below 60% of it
// (or, when it is the last active day, when it is >=8x that median).
function isSpikeDay(d: number[], i: number): boolean {
  const v = d[i];
  const before = d.slice(0, i).filter((x) => x > 0);
  if (before.length === 0) return false;
  const med = median(before);
  if (med <= 0 || v < 4 * med) return false;
  const after = d.slice(i + 1).filter((x) => x > 0);
  if (after.length > 0) return median(after) < 0.6 * v;
  return v >= 8 * med;
}

// Current daily level: median of the last 3 active days, ignoring spike
// days (a spike day must not inflate the level), plus the log-linear trend
// slope over all positive days and the shape flags.
function levelAndShape(g: Game): {
  lvl: number;
  anySpike: boolean;
  isNew: boolean;
  slope: number;
} {
  const d = g.daily_visits;
  const active: [number, number][] = [];
  for (let i = 0; i < d.length; i++) if (d[i] > 0) active.push([i, d[i]]);
  const nact = active.length;
  let lvl = 1;
  if (nact > 0) {
    const last3 = active.slice(-3);
    let good = last3.filter(([i]) => !isSpikeDay(d, i)).map(([, v]) => v);
    if (good.length === 0) {
      const firstSpike = Math.min(
        ...last3.filter(([i]) => isSpikeDay(d, i)).map(([i]) => i),
      );
      const before = active.filter(([i]) => i < firstSpike).map(([, v]) => v);
      good = before.length > 0 ? before.slice(-3) : last3.map(([, v]) => v);
    }
    lvl = Math.max(1, median(good));
  }
  let slope = 0;
  if (active.length >= 3) {
    const xs = active.map(([i]) => i);
    const ys = active.map(([, v]) => Math.log(v));
    const xm = mean(xs);
    const ym = mean(ys);
    let num = 0;
    let den = 0;
    for (let k = 0; k < xs.length; k++) {
      num += (xs[k] - xm) * (ys[k] - ym);
      den += (xs[k] - xm) * (xs[k] - xm);
    }
    slope = den === 0 ? 0 : num / den;
  }
  const anySpike = active.some(([i]) => isSpikeDay(d, i));
  return { lvl, anySpike, isNew: nact <= 4, slope };
}

// Platform drift: median over established games (visits >= 25000) of the
// ratio mean(last 7 days) / mean(first 7 days). About 0.85 on a
// no-breakout week, ~0.93 quiet, ~1.00 normal, ~1.22 viral.
function platformDrift(games: Game[]): number {
  const ratios: number[] = [];
  for (const g of games) {
    if (g.visits < 25000) continue;
    const d = g.daily_visits;
    const b = mean(d.slice(0, 7));
    if (b <= 0) continue;
    ratios.push(mean(d.slice(-7)) / b);
  }
  return ratios.length === 0 ? 0 : median(ratios);
}

// Standard normal CDF via the Abramowitz-Stegun erf approximation.
// Phi(z) = 0.5 * (1 + erf(z / sqrt(2))): the polynomial approximates erf
// at x = z / sqrt(2), so the argument must be scaled BEFORE the
// polynomial is applied — feeding z straight in inflates every
// probability.
function normCdf(z: number): number {
  const x = z / Math.SQRT2;
  const t = 1 / (1 + 0.3275911 * Math.abs(x));
  const poly =
    t *
    (0.254829592 +
      t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
  const erf = 1 - poly * Math.exp(-x * x);
  return 0.5 * (1 + (x >= 0 ? erf : -erf));
}

// How many picks a week type allows, and the probability a pick at a
// given rank must clear. The DCG denominator is fixed once the list is
// no longer than the number of breakouts (capped at 10), so in a viral
// week — where breakouts outnumber the 10 slots — filling every slot is
// free in the denominator and only a wrong pick placed above a right one
// costs; in a quiet week the denominator grows with every extra pick, so
// the list stays short and the bar stays high.
const WEEK_PLANS = [
  { maxLen: 3, thresholds: [0.18, 0.12, 0.08] }, // drift < 1.00: quiet
  { maxLen: 6, thresholds: [0.18, 0.12, 0.08] }, // drift < 1.10: normal
  { maxLen: 10, thresholds: [0.18, 0.12, 0.08] }, // drift >= 1.10: viral
] as const;

function weekPlan(drift: number): { maxLen: number; thresholds: readonly number[] } {
  if (drift < 1.0) return WEEK_PLANS[0];
  if (drift < 1.1) return WEEK_PLANS[1];
  return WEEK_PLANS[2];
}

function rankGames(games: Game[]): string[] {
  const drift = platformDrift(games);
  if (drift < 0.9) return []; // platform sinking: a no-breakout week.
  const scored: [string, number][] = [];
  for (const g of games) {
    if (g.visits >= 25000) continue; // only eligible games may be picked
    const { lvl, anySpike, isNew, slope } = levelAndShape(g);
    const fav = g.visits > 0 ? Math.min(0.15, g.favorites / g.visits) : 0;
    const sess = Math.min(30, g.avg_session_min) / 20;
    const isGrower = slope >= 0.08 && !anySpike && !isNew ? 1 : 0;
    const isFading = slope <= -0.05 && !anySpike && !isNew ? 1 : 0;
    const x = [
      Math.max(-0.1, Math.min(0.35, slope)),
      fav,
      sess,
      isNew ? 1 : 0,
      anySpike ? 1 : 0,
      isFading,
      isGrower,
      drift - 1,
      Math.log(lvl),
    ];
    let mu = BIAS;
    for (let j = 0; j < 9; j++) mu += W[j] * ((x[j] - MEAN[j]) / SD[j]);
    const need = Math.max(0.02, (100000 - g.visits) / (30 * lvl));
    const p = 1 - normCdf((Math.log(need) - mu) / SIGMA);
    scored.push([g.id, p]);
  }
  scored.sort((a, b) => b[1] - a[1]); // stable: ties keep snapshot order
  const { maxLen, thresholds } = weekPlan(drift);
  const out: string[] = [];
  for (let i = 0; i < scored.length && i < maxLen; i++) {
    const thr = i < 3 ? thresholds[0] : i < 6 ? thresholds[1] : thresholds[2];
    if (scored[i][1] < thr) break;
    out.push(scored[i][0]);
  }
  return out;
}

const inputDir = process.env.MAKEFUN_INPUT_DIR ?? "/input";
const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
mkdirSync(outputDir, { recursive: true });
for (const file of readdirSync(inputDir)) {
  if (!file.endsWith(".in")) continue;
  const id = file.slice(0, -3);
  const snap = JSON.parse(readFileSync(join(inputDir, file), "utf8")) as {
    games: Game[];
  };
  const ranked = rankGames(snap.games);
  writeFileSync(join(outputDir, `${id}.out`), `${JSON.stringify({ ranked })}\n`);
}
