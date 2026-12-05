// Undervisited Radar: rank the Roblox games under 25,000 visits most likely to
// pass 100,000 visits within the 30 days after the snapshot.
//
// Model (fitted offline on the kit's 12 public practice snapshots, whose
// breakouts and 30-day outcomes are public; nothing here is a hardcoded name
// list and no game id, name or creator is ever read as a signal):
//
//   * Two models, blended 0.7 / 0.3:
//       - ridge regression predicting log(30-day visits after the snapshot),
//         turned into a probability with a logistic link on
//         (predicted log visits - log(visits still needed to reach 100k)) / 1.2;
//       - logistic regression predicting P(breakout) directly.
//   * Both models share one 19-feature vector per game, standardised with the
//     practice-set means / sds shipped below. The features are all derived
//     from the snapshot: recent daily level, log-linear growth slope (whole
//     window, last week, and first-half acceleration), second-half / first-half
//     daily ratio, new-launch debut strength, favorites share, session
//     length, single-spike fade, distance-to-target at the current rate,
//     recent volatility, level relative to the snapshot median, latest-day
//     momentum, history length, and slope persistence (the product of the
//     first-half and second-half growth slopes: growth sustained across both
//     halves of the window, added in v2 — it lifted both the in-sample mean
//     and leave-one-out CV on the practice snapshots).
//   * v2 also evaluated setting the list length from the week's expected
//     breakout count (the sum of blended probabilities): rejected. The
//     blended scores are ranking scores, not calibrated counts — summed over
//     ~300 eligible games they run far above the true breakout count in
//     every week type, so the lists came out too long and diluted the score
//     (practice mean 0.58 vs 0.65). The week-type lengths below stay.
//   * Week-type gate from the platform itself: the median across ALL games of
//     (second-half daily mean / first-half daily mean). Practice weeks split
//     cleanly: no-breakout weeks 0.86-0.89, quiet 0.95-0.98, normal 1.03-1.05,
//     viral 1.22-1.30. Below 0.91 the snapshot is a week where nothing broke
//     out, so the answer is the empty list (an empty list scores 1 there and
//     any pick scores 0). Otherwise the list length follows the week: 3 picks
//     in a quiet week, 6 in a normal week, 10 in a viral week, keeping only
//     picks with blended probability >= 0.05. Short lists matter because the
//     score divides by max(picks, breakouts): extra wrong picks cost points.
//
// Deterministic: pure arithmetic, fixed iteration order, ties broken by id.
// No clock, no randomness, no network, no environment reads beyond the two
// documented directory variables. Runs in milliseconds on a 340-game snapshot.
//
// Local check:
//   mkdir -p out && MAKEFUN_OUTPUT_DIR=out node main.ts --input <snapshot.in>
//   (writes out/<id>.out); or point --input at a directory of *.in files.
import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { basename, join } from "node:path";

// --- fitted model (12 practice snapshots, ridge lam=3, logreg lam=3) ---------
// Feature order: [log last3, slope, slope^2, slope7, accel, log ratio,
//   is-new, new*log last1, log age, favr*10, sess/10, log spike,
//   spike*faded, log(need/last3), cv, log(last3/plat median), log(last1/last3),
//   nonzero-days/14, slope persistence]. Weights include the bias as element 0.
const FEAT_MU = [4.681772, 0.016264, 0.00943, 0.014196, 0.007963, 0.900398, 0.143656, 0.83646, 3.572775, 0.524672, 1.389871, 0.602535, 0.302304, 6.76521, 0.294106, -0.571251, 0.014919, 0.852258, 0.02404];
const FEAT_SD = [1.589163, 0.095735, 0.017986, 0.128079, 0.135239, 1.496204, 0.35074, 2.079303, 1.581743, 0.29847, 0.774814, 0.762052, 0.568202, 1.621902, 0.329076, 1.589273, 0.309001, 0.287697, 0.139102];
const RIDGE_W = [9.04955, -0.535974, 0.392939, 0.02394, -0.046629, -0.216326, -0.421789, 0.193643, -0.103605, 0.635126, 0.045856, 0.047725, -0.09616, 0.166296, -1.505308, -0.299081, 0.438484, 0.200079, -0.445404, 0.182379];
const LOGREG_W = [-5.78357, 0.535721, 0.806634, 0.021037, -0.052171, -0.351439, 0.245086, 0.216445, 0.055131, -0.032488, 0.42978, 0.302464, 0.109086, -0.768183, -0.526375, -0.546775, 0.766715, 0.676185, 0.662335, 0.505928];

const PLAT_EMPTY = 0.91; // platform ratio below this: week where nothing broke out
const PROB_MIN = 0.05; // minimum blended probability to list a game
const RIDGE_SIGMA = 1.2;
const BLEND_RIDGE = 0.7;

type Game = {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

function mean(xs: number[]): number {
  if (xs.length === 0) return 0;
  let s = 0;
  for (const x of xs) s += x;
  return s / xs.length;
}

function median(xs: number[]): number {
  if (xs.length === 0) return 0;
  const s = [...xs].sort((a, b) => a - b);
  return s[Math.floor(s.length / 2)]!;
}

// Log-linear slope of log(daily) over the given day indices (positive days only).
function logSlope(d: number[], idx: number[]): number {
  const xs: number[] = [];
  const ys: number[] = [];
  for (const i of idx) {
    const v = d[i]!;
    if (v > 0) {
      xs.push(i);
      ys.push(Math.log(v));
    }
  }
  if (xs.length < 2) return 0;
  const mx = mean(xs);
  const my = mean(ys);
  let num = 0;
  let den = 0;
  for (let k = 0; k < xs.length; k++) {
    num += (xs[k]! - mx) * (ys[k]! - my);
    den += (xs[k]! - mx) * (xs[k]! - mx);
  }
  return den === 0 ? 0 : num / den;
}

function clamp(x: number, lo: number, hi: number): number {
  return x < lo ? lo : x > hi ? hi : x;
}

function sigmoid(z: number): number {
  if (z > 30) return 1;
  if (z < -30) return 0;
  return 1 / (1 + Math.exp(-z));
}

// --- per-game features ------------------------------------------------------
function features(g: Game, platMedLast3: number): number[] {
  const d = g.daily_visits;
  const n = d.length;
  const h = Math.floor(n / 2);
  const firstMean = mean(d.slice(0, h));
  const secondMean = mean(d.slice(h));
  const ratio = secondMean / Math.max(firstMean, 0.5);
  const last3 = mean(d.slice(Math.max(0, n - 3)));
  const last1 = n > 0 ? d[n - 1]! : 0;
  const last7 = d.slice(Math.max(0, n - 7));
  const allIdx = d.map((_, i) => i);
  const slope = clamp(logSlope(d, allIdx), -0.3, 0.35);
  const slope7 = clamp(logSlope(d, last7.map((_, k) => n - last7.length + k)), -0.3, 0.35);
  const slope1 = logSlope(d, d.slice(0, h).map((_, i) => i));
  const slope2 = logSlope(d, d.slice(h).map((_, k) => h + k));
  // Slope persistence: product of the two half-window slopes (each clamped).
  // Positive when growth (or decline) agrees across both halves, negative
  // when the halves disagree; scaled by 10 to sit near the other features.
  const persist =
    clamp(slope1, -0.3, 0.35) * clamp(slope2, -0.3, 0.35) * 10;
  const nz = d.filter((v) => v > 0).length;
  const sorted = [...d].sort((a, b) => a - b);
  const med = sorted.length > 0 ? sorted[Math.floor(sorted.length / 2)]! : 0;
  const mxd = d.length > 0 ? Math.max(...d) : 0;
  const spikeRaw = mxd / Math.max(med, 1);
  const spike = nz >= 10 ? Math.log(Math.min(spikeRaw, 20)) : 0;
  const postSpikeDrop = last3 / Math.max(mxd, 1);
  const pos7 = last7.filter((v) => v > 0);
  let cv = 0;
  if (pos7.length >= 2) {
    const m = mean(pos7);
    if (m > 0) {
      let ss = 0;
      for (const v of pos7) ss += (v - m) * (v - m);
      cv = Math.sqrt(ss / pos7.length) / m;
    }
  }
  const isNew = g.days_since_release <= 5 ? 1 : 0;
  const need = 100000 - g.visits;
  const l3 = Math.max(last3, 1);
  const l1 = Math.max(last1, 1);
  return [
    Math.log(l3),
    slope,
    slope * slope,
    slope7,
    slope7 - slope1,
    Math.log(Math.min(ratio, 50)),
    isNew,
    isNew * Math.log(l1),
    Math.log(Math.max(g.days_since_release, 1)),
    (g.favorites / Math.max(g.visits, 1)) * 10,
    g.avg_session_min / 10,
    spike,
    spike * Math.max(0, 1 - postSpikeDrop),
    Math.log(Math.max(need, 1) / l3),
    cv,
    Math.log(l3 / Math.max(platMedLast3, 1)),
    Math.log(l1 / l3),
    Math.min(nz, 14) / 14,
    persist,
  ];
}

function linear(w: number[], x: number[]): number {
  let s = w[0]!;
  for (let i = 0; i < x.length; i++) s += w[i + 1]! * ((x[i]! - FEAT_MU[i]!) / FEAT_SD[i]!);
  return s;
}

// Blended breakout probability for one eligible game.
function breakoutProb(g: Game, platMedLast3: number): number {
  const x = features(g, platMedLast3);
  const need = Math.max(100000 - g.visits, 1);
  const pRidge = sigmoid((linear(RIDGE_W, x) - Math.log(need)) / RIDGE_SIGMA);
  const pLog = sigmoid(linear(LOGREG_W, x));
  return BLEND_RIDGE * pRidge + (1 - BLEND_RIDGE) * pLog;
}

// --- snapshot ranking -------------------------------------------------------
function rankSnapshot(snap: { games: Game[] }): string[] {
  const games = snap.games;
  // Platform week-type signal: median halves-ratio over ALL games.
  const ratios: number[] = [];
  let last3s: number[] = [];
  for (const g of games) {
    const d = g.daily_visits;
    if (d.length === 0) continue;
    const h = Math.floor(d.length / 2);
    const firstMean = mean(d.slice(0, h));
    const secondMean = mean(d.slice(h));
    if (firstMean > 0) ratios.push(secondMean / firstMean);
    last3s.push(mean(d.slice(Math.max(0, d.length - 3))));
  }
  const plat = median(ratios);
  if (plat < PLAT_EMPTY) return []; // week where nothing broke out
  const platMedLast3 = median(last3s);
  const scored: { id: string; p: number }[] = [];
  for (const g of games) {
    if (g.visits >= 25000) continue; // ineligible
    const p = breakoutProb(g, platMedLast3);
    if (p >= PROB_MIN) scored.push({ id: g.id, p });
  }
  scored.sort((a, b) => (b.p - a.p !== 0 ? b.p - a.p : a.id < b.id ? -1 : 1));
  const k = plat < 1.0 ? 3 : plat < 1.15 ? 6 : 10;
  return scored.slice(0, k).map((s) => s.id);
}

// --- file I/O: /input/<id>.in -> /output/<id>.out ---------------------------
function arg(name: string, fallback: string): string {
  const at = process.argv.indexOf(`--${name}`);
  if (at >= 0 && at + 1 < process.argv.length) return process.argv[at + 1]!;
  const eq = process.argv.find((a) => a.startsWith(`--${name}=`));
  return eq === undefined ? fallback : eq.slice(name.length + 3);
}

function processFile(inPath: string, outPath: string): void {
  let text = readFileSync(inPath, "utf8");
  if (text.charCodeAt(0) === 0xfeff) text = text.slice(1);
  const snap = JSON.parse(text) as { games: Game[] };
  const ranked = rankSnapshot(snap);
  writeFileSync(outPath, JSON.stringify({ ranked }) + "\n", "utf8");
}

const inputArg = arg("input", process.env.MAKEFUN_INPUT_DIR ?? "/input");
const outputArg = arg("output", process.env.MAKEFUN_OUTPUT_DIR ?? "/output");

if (inputArg.endsWith(".in")) {
  // Single-file mode (local testing): --input snap.in --output out/<id>.out
  const outPath = outputArg.endsWith(".out")
    ? outputArg
    : join(outputArg, basename(inputArg).replace(/\.in$/, ".out"));
  mkdirSync(join(outPath, ".."), { recursive: true });
  processFile(inputArg, outPath);
} else {
  // Directory mode (grader): every *.in in the input dir -> same stem *.out.
  mkdirSync(outputArg, { recursive: true });
  for (const f of readdirSync(inputArg).sort()) {
    if (!f.endsWith(".in")) continue;
    processFile(join(inputArg, f), join(outputArg, f.replace(/\.in$/, ".out")));
  }
}
