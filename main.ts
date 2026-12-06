// Undervisited Radar — rank the Roblox games most likely to pass 100,000 visits
// within 30 days of the snapshot. Node 22, standard library only.
//
// How it works, in brief: every eligible game (under 25,000 visits) is turned
// into 19 numbers describing its recent level, its growth shape, its staying
// power and how far it still has to go. Two small linear models fitted on the
// kit's twelve public practice snapshots score those numbers — one predicts
// the log of the game's total visits a month out, the other predicts the
// breakout chance directly — and the two are blended 0.7 / 0.3. A separate
// read of the whole snapshot (the median second-half / first-half daily
// ratio) tells which kind of week this is; in a week where nothing is moving
// the answer is an empty list, and in livelier weeks the list grows.
//
// Nothing here uses the clock, randomness or the network, so two runs over
// the same snapshot write byte-identical answers.

import { readFileSync, writeFileSync, mkdirSync, existsSync, statSync } from "node:fs";
import { basename, join, dirname } from "node:path";

// --- Fitted constants (from the 12 public practice snapshots, 2,325 eligible games) ---
// Feature order: logLast3, slopeAll, slopeWk, accel, halfRatio, newLaunch, debut,
// logAge, favShare, sess10, spike, fade, logNeed, cv7, vsMedian, lastVsMean,
// nzFrac, persist, slope3.
const MEANS = [4.681772, 0.016294, 0.015594, 0.009362, 2.022285, 0.143656, 0.83646, 3.572775, 0.524672, 1.389871, 0.498916, -0.540603, 6.76521, 0.294106, -0.564585, 0.014919, 0.852258, 0.018038, 0.010575];
const STDS = [1.589163, 0.101134, 0.152121, 0.159708, 2.481303, 0.35074, 2.079303, 1.581743, 0.29847, 0.774814, 0.498907, 0.516917, 1.621902, 0.329076, 1.58917, 0.309001, 0.287697, 0.049044, 0.299681];
const RIDGE_INTERCEPT = 9.04955;
const RIDGE_W = [-1.651765, 0.288905, -0.161748, 0.045215, -0.067501, 0.189397, -0.119311, 0.637115, 0.049837, 0.041358, -0.223182, -0.227917, -2.549224, -0.259126, 0.502182, 0.256513, -0.053298, 0.265005, -0.091156];
const LOGIT_B = -6.625053;
const LOGIT_W = [0.121139, 1.257552, -0.981743, -0.046572, 0.196184, 1.190426, -0.391323, -0.037953, 0.455374, 0.356235, -0.204668, 1.230662, -0.359997, -0.045837, 1.722525, 1.644481, 1.057718, 0.464479, -1.073245];

// --- Small numeric helpers ---
const logFloor = (x) => Math.log(Math.max(x, 1));
const clamp = (x, lo, hi) => (x < lo ? lo : x > hi ? hi : x);

function olsSlope(xs, ys) {
  const n = xs.length;
  if (n < 2) return 0;
  let mx = 0, my = 0;
  for (let i = 0; i < n; i++) { mx += xs[i]; my += ys[i]; }
  mx /= n; my /= n;
  let num = 0, den = 0;
  for (let i = 0; i < n; i++) {
    num += (xs[i] - mx) * (ys[i] - my);
    den += (xs[i] - mx) * (xs[i] - mx);
  }
  return den === 0 ? 0 : num / den;
}

function median(values) {
  if (values.length === 0) return 0;
  const s = [...values].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 === 1 ? s[m] : (s[m - 1] + s[m]) / 2;
}

function sigmoid(z) {
  if (z > 30) return 1;
  if (z < -30) return 0;
  return 1 / (1 + Math.exp(-z));
}

// Split a daily series into its two halves; for an odd length the middle day
// belongs to neither half.
function halves(d) {
  const h = Math.floor(d.length / 2);
  return [d.slice(0, h), d.slice(d.length - h)];
}

// Log-linear slope fitted only on the days that actually had visits, using
// each day's own index. A game with fewer than two visited days has no
// measurable slope, so it scores 0 rather than a jump from a run of zeros.
function slopeOnVisited(days) {
  const idx = [];
  const vals = [];
  for (let i = 0; i < days.length; i++) {
    if (days[i] > 0) { idx.push(i); vals.push(Math.log(days[i])); }
  }
  return olsSlope(idx, vals);
}

// --- Feature extraction: 19 numbers per game, all from the snapshot alone ---
// Names, creators, ids and dates carry no signal and are never used.
function gameFeatures(g, snapshotMedianLast3) {
  const d = (Array.isArray(g.daily_visits) ? g.daily_visits : []).map(Number);
  const n = d.length;
  const visits = Number(g.visits) || 0;
  const age = Number(g.days_since_release) || 1;
  const last = n > 0 ? d[n - 1] : 0;
  const last3 = d.slice(-3);
  const last3Mean = last3.length > 0 ? last3.reduce((a, b) => a + b, 0) / last3.length : 0;
  const last7 = d.slice(-7);
  const [firstHalf, secondHalf] = halves(d);
  const meanOf = (xs) => (xs.length > 0 ? xs.reduce((a, b) => a + b, 0) / xs.length : 0);
  const firstMean = meanOf(firstHalf);
  const secondMean = meanOf(secondHalf);
  const nonzero = d.filter((x) => x > 0).length;
  const maxDay = n > 0 ? Math.max(...d) : 0;

  // Level and growth shape.
  const logLast3 = logFloor(last3Mean);
  const slopeAll = slopeOnVisited(d);
  const slopeWk = slopeOnVisited(last7);
  const slopeFirst = slopeOnVisited(firstHalf);
  const slopeSecond = slopeOnVisited(secondHalf);
  const accel = slopeSecond - slopeFirst;
  const halfRatio = firstMean > 0 ? secondMean / firstMean : secondMean === 0 ? 1 : 2;
  const slope3 = slopeOnVisited(last3);

  // Launch character.
  const newLaunch = age <= 5 ? 1 : 0;
  const debut = newLaunch * logFloor(last);
  const logAge = Math.log(Math.max(age, 1));

  // Staying power: what share of visits became favorites, and how long
  // players stay.
  const favShare = visits > 0 ? (Number(g.favorites) || 0) / visits * 10 : 0;
  const sess10 = (Number(g.avg_session_min) || 0) / 10;

  // One-day spikes, and whether the recent days have already faded from them.
  // The spike term only fires once a game has ten visited days behind it.
  const spike = nonzero >= 10 ? Math.log(maxDay / Math.max(meanOf(d), 1)) : 0;
  const fade = Math.log(Math.max(last3Mean, 1) / Math.max(maxDay, 1));

  // Distance to the goal, and how jumpy the last week was.
  const need = 100000 - visits;
  const logNeed = Math.log(Math.max(need, 1) / Math.max(last3Mean, 1));
  const positive7 = last7.filter((x) => x > 0);
  let cv7 = 0;
  if (positive7.length >= 2) {
    const m7 = meanOf(positive7);
    const var7 = positive7.reduce((a, x) => a + (x - m7) * (x - m7), 0) / positive7.length;
    cv7 = m7 > 0 ? Math.sqrt(var7) / m7 : 0;
  }

  // Level against the snapshot, momentum into the snapshot, coverage, and
  // whether growth held up through both halves. Persistence only counts
  // growth: each half's slope is clipped at zero below and 0.15 above, so
  // the product is high only when both halves grew steadily.
  const vsMedian = Math.log(Math.max(last3Mean, 1) / Math.max(snapshotMedianLast3, 1));
  const lastVsMean = Math.log(Math.max(last, 1) / Math.max(last3Mean, 1));
  const nzFrac = nonzero / 14;
  const persist = clamp(slopeFirst, 0, 0.15) * clamp(slopeSecond, 0, 0.15) * 10;

  return [logLast3, slopeAll, slopeWk, accel, halfRatio, newLaunch, debut,
    logAge, favShare, sess10, spike, fade, logNeed, cv7, vsMedian,
    lastVsMean, nzFrac, persist, slope3];
}

// Median second-half / first-half ratio across the snapshot, skipping games
// whose first half is empty (a ratio over zero visited days means nothing).
// This is the week-type read: dead weeks sit near 0.87, quiet ones near 0.95,
// ordinary weeks near 1.04, viral weeks near 1.25.
function weekGate(games) {
  const ratios = [];
  for (const g of games) {
    const d = (Array.isArray(g.daily_visits) ? g.daily_visits : []).map(Number);
    const [firstHalf, secondHalf] = halves(d);
    const firstMean = firstHalf.length > 0
      ? firstHalf.reduce((a, b) => a + b, 0) / firstHalf.length : 0;
    if (firstMean <= 0) continue;
    const secondMean = secondHalf.length > 0
      ? secondHalf.reduce((a, b) => a + b, 0) / secondHalf.length : 0;
    ratios.push(secondMean / firstMean);
  }
  return median(ratios);
}

// --- Scoring: blend the two models, then apply the week-type gate ---
function rankSnapshot(snapshot) {
  const games = Array.isArray(snapshot?.games) ? snapshot.games : [];
  if (games.length === 0) return [];

  const medianLast3 = median(games.map((g) => {
    const d = (Array.isArray(g.daily_visits) ? g.daily_visits : []).map(Number);
    const last3 = d.slice(-3);
    return last3.length > 0 ? last3.reduce((a, b) => a + b, 0) / last3.length : 0;
  }));

  // Dead week: nothing broke out in any practice week like this, and any
  // pick would score zero, so answer with the empty list.
  const gate = weekGate(games);
  if (gate < 0.91) return [];
  const listLen = gate < 1.0 ? 3 : gate < 1.15 ? 6 : 10;

  const scored = [];
  for (const g of games) {
    const visits = Number(g.visits) || 0;
    if (visits >= 25000) continue;
    const feats = gameFeatures(g, medianLast3);
    let pred = RIDGE_INTERCEPT;
    let logit = LOGIT_B;
    for (let i = 0; i < feats.length; i++) {
      const z = (feats[i] - MEANS[i]) / STDS[i];
      pred += RIDGE_W[i] * z;
      logit += LOGIT_W[i] * z;
    }
    const need = 100000 - visits;
    const fromRidge = clamp((pred - Math.log(Math.max(need, 1))) / 1.2, 0, 1);
    const fromLogit = sigmoid(logit);
    const blended = 0.7 * fromRidge + 0.3 * fromLogit;
    scored.push({ id: String(g.id), p: blended });
  }
  scored.sort((a, b) => (b.p - a.p) || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
  return scored.filter((s) => s.p >= 0.05).slice(0, listLen).map((s) => s.id);
}

// --- Entry point ---
function main() {
  const args = process.argv.slice(2);
  let inputPath = null;
  let outputPath = null;
  for (let i = 0; i < args.length; i++) {
    if ((args[i] === "--input" || args[i] === "-i") && i + 1 < args.length) inputPath = args[++i];
    else if (args[i].startsWith("--input=")) inputPath = args[i].slice("--input=".length);
    else if ((args[i] === "--output" || args[i] === "-o") && i + 1 < args.length) outputPath = args[++i];
    else if (args[i].startsWith("--output=")) outputPath = args[i].slice("--output=".length);
    else if (!args[i].startsWith("-") && inputPath === null) inputPath = args[i];
  }
  if (inputPath === null) {
    process.stderr.write("usage: node main.ts --input <snapshot.in> [--output <file|dir>]\n");
    process.exit(2);
  }

  let snapshot;
  try {
    snapshot = JSON.parse(readFileSync(inputPath, "utf8"));
  } catch {
    snapshot = { games: [] };
  }
  const ranked = rankSnapshot(snapshot);
  const text = JSON.stringify({ ranked }) + "\n";

  if (outputPath === null) {
    const outDir = process.env.MAKEFUN_OUTPUT_DIR;
    if (outDir) {
      const base = basename(inputPath).replace(/\.in$/, "") + ".out";
      outputPath = join(outDir, base);
    }
  }
  if (outputPath !== null) {
    let target = outputPath;
    if (target.endsWith("/") || (existsSync(target) && statSync(target).isDirectory())) {
      const base = basename(inputPath).replace(/\.in$/, "") + ".out";
      target = join(target, base);
    }
    mkdirSync(dirname(target), { recursive: true });
    writeFileSync(target, text, "utf8");
  } else {
    process.stdout.write(text);
  }
}

main();
