// The token radar's valuation model, v3: a snapshot-fitted log-log comps curve with an
// evidence-gated factor admission process, a peer launch-rate layer and a farm-economics
// verdict for every row.
//
// Everything is derived from the sealed snapshot alone: no network, no clock, no randomness,
// and every iteration order is fixed by the snapshot's own slug order, so two runs of main.ts
// produce byte-identical output.
//
// The base model is an ordinary-least-squares fit on the snapshot's own token-bearing
// protocols (the "comps": every protocol whose record carries a usable market cap):
//
//   log10(mcap) = a + b * log10(TVL)
//
// Candidate extra factors (7-day TVL growth, chain count, protocol age, TVL curvature and
// per-category offsets) are NOT assumed to help. Each one is admitted only if it improves
// out-of-sample accuracy under BOTH of two held-out tests, run on the same rows the base
// model is scored on:
//
//   - leave-one-out (LOO): refit without each comp in turn and predict it;
//   - walk-forward (WF): train on the oldest comps by DefiLlama listing date and predict
//     the newer ones, in two expanding folds (50% -> next 25%, 75% -> last 25%).
//
// The admission bar is declared here, before any fit: a factor must cut the median error
// factor by at least 2% relative under LOO and under WF. A factor that fails either test is
// dropped, and the model report carried into data.js states its numbers and the reason.
// The final model's per-row interval is conformal in style: the 80th percentile of the
// final model's own LOO absolute log-residuals, applied symmetrically around the estimate.

/** The snapshot's protocol entry: exactly the ten fields the sealed input carries. */
export interface SnapshotProtocol {
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  mcap_usd: number | null;
  listed_at: string | null;
  gecko_id: string | null;
  symbol: string | null;
}

/** The whole snapshot document. */
export interface Snapshot {
  as_of: string;
  source: string;
  floor_usd: number;
  protocols: SnapshotProtocol[];
  watchlist: string[];
}

/** The model's version label: the dashboard names it and the rules quote it. */
export const MODEL_VERSION = 'radar-4';

/** How many pre-token protocols beyond the watchlist the early radar carries, by TVL. */
export const EARLY_ROWS = 160;

/** How many live-token protocols the Live token view carries, by market cap. */
export const LIVE_ROWS = 24;

/** The declared admission bar: relative median-error-factor improvement, per test. */
export const ADMISSION_BAR = 0.02;

/** Minimum comps in a category before a category offset may be estimated at all. */
export const CATEGORY_MIN_COMPS = 6;

/** Why the snapshot is not one this model can score. */
export class SnapshotError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'SnapshotError';
  }
}

const DAY_MS = 86_400_000;

/** A whole day count from `from` to `to`, clamped at zero; null when either date is absent or bad. */
export function ageDays(asOf: string, listedAt: string | null): number | null {
  if (listedAt === null) return null;
  const a = Date.parse(`${asOf}T00:00:00Z`);
  const b = Date.parse(`${listedAt}T00:00:00Z`);
  if (!Number.isFinite(a) || !Number.isFinite(b)) return null;
  return Math.max(0, Math.floor((a - b) / DAY_MS));
}

/** Whether a protocol records no token at all. */
export function isPreToken(p: SnapshotProtocol): boolean {
  return p.mcap_usd === null && p.gecko_id === null && p.symbol === null;
}

/** DefiLlama's version-marker rule: a name ending in a release is a pool of another protocol. */
const VERSIONED = /\s(V\d+(\.\d+)?|v\d+(\.\d+)?|\d+\.\d+)$/;

/** Whether a protocol is one the board may rank: pre-token, not an exchange, not a versioned pool. */
export function isRankable(p: SnapshotProtocol): boolean {
  return isPreToken(p) && p.category !== 'CEX' && !VERSIONED.test(p.name);
}

/** A comp: a protocol whose record carries a usable market cap, the model's only ground truth. */
export function isComp(p: SnapshotProtocol): boolean {
  return p.mcap_usd !== null && p.mcap_usd > 0 && p.tvl_usd > 0;
}

const round4 = (n: number): number => Math.round(n * 1e4) / 1e4;
const round6 = (n: number): number => Math.round(n * 1e6) / 1e6;

/** Median of a non-empty list, on a sorted copy so the caller's order is untouched. */
function median(values: number[]): number {
  const v = [...values].sort((a, b) => a - b);
  const mid = Math.floor(v.length / 2);
  return v.length % 2 === 1 ? v[mid]! : (v[mid - 1]! + v[mid]!) / 2;
}

/** The q-th quantile (nearest-rank) of a non-empty list. */
function quantile(values: number[], q: number): number {
  const v = [...values].sort((a, b) => a - b);
  return v[Math.min(v.length - 1, Math.floor(q * v.length))]!;
}

/** Solve A x = b by Gaussian elimination with partial pivoting; A is small and well-scaled here. */
function solve(A: number[][], b: number[]): number[] {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]!]);
  for (let col = 0; col < n; col++) {
    let pivot = col;
    for (let r = col + 1; r < n; r++) if (Math.abs(M[r]![col]!) > Math.abs(M[pivot]![col]!)) pivot = r;
    const tmp = M[col]!; M[col] = M[pivot]!; M[pivot] = tmp;
    const d = M[col]![col]!;
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const f = M[r]![col]! / d;
      if (f === 0) continue;
      for (let c = col; c <= n; c++) M[r]![c] = M[r]![c]! - f * M[col]![c]!;
    }
  }
  return M.map((row, i) => row[n]! / row[i]!);
}

/** Ordinary least squares: coefficients for y ~ X (X rows already carry any intercept column). */
function ols(X: number[][], y: number[]): number[] {
  const p = X[0]!.length;
  const A: number[][] = Array.from({ length: p }, () => new Array(p).fill(0));
  const b: number[] = new Array(p).fill(0);
  for (let i = 0; i < X.length; i++) {
    for (let r = 0; r < p; r++) {
      b[r] += X[i]![r]! * y[i]!;
      for (let c = 0; c < p; c++) A[r]![c] += X[i]![r]! * X[i]![c]!;
    }
  }
  return solve(A, b);
}

function predict(beta: number[], x: number[]): number {
  let s = 0;
  for (let i = 0; i < beta.length; i++) s += beta[i]! * x[i]!;
  return s;
}

/** One comp, prepared for fitting: the target and every candidate regressor, precomputed. */
interface CompRow {
  slug: string;
  category: string | null;
  listed_at: string | null;
  y: number; // log10(mcap_usd)
  logTvl: number;
  growth: number | null; // change_7d clamped to [-60, 120], in per cent
  logChains: number; // log10(1 + chain count)
  logAge: number | null; // log10(1 + age in days)
}

/** The candidate continuous factors, in the fixed order every test and report uses. */
const CONTINUOUS_FACTORS = ['growth', 'chains', 'age', 'curvature'] as const;
type ContinuousFactor = (typeof CONTINUOUS_FACTORS)[number];

const FACTOR_LABEL: Record<string, string> = {
  growth: '7-day TVL growth (clamped to [-60, +120] per cent)',
  chains: 'chain count, log10(1 + chains)',
  age: 'protocol age, log10(1 + age in days)',
  curvature: 'TVL curvature, (log10 TVL - mean)^2',
  category: 'per-category offsets (median residual, categories with >= 6 comps)',
};

/** A design row for a set of continuous factors, centred on the means of the rows it was built from. */
function design(row: CompRow, factors: ContinuousFactor[], centre: Record<string, number>): number[] {
  const x = [1, row.logTvl];
  for (const f of factors) {
    if (f === 'growth') x.push((row.growth ?? centre.growth!) - centre.growth!);
    else if (f === 'chains') x.push(row.logChains - centre.chains!);
    else if (f === 'age') x.push((row.logAge ?? centre.age!) - centre.age!);
    else x.push((row.logTvl - centre.logTvl!) ** 2 - centre.curvature!);
  }
  return x;
}

/** The centring means of a row set, one per factor (growth/age over the rows that report them). */
function centres(rows: CompRow[]): Record<string, number> {
  const mean = (vals: number[]) => vals.reduce((a, b) => a + b, 0) / vals.length;
  const logTvlMean = mean(rows.map((r) => r.logTvl));
  return {
    logTvl: logTvlMean,
    growth: mean(rows.filter((r) => r.growth !== null).map((r) => r.growth!)),
    chains: mean(rows.map((r) => r.logChains)),
    age: mean(rows.filter((r) => r.logAge !== null).map((r) => r.logAge!)),
    curvature: mean(rows.map((r) => (r.logTvl - logTvlMean) ** 2)),
  };
}

/** The rows a factor can be tested on: the factor must be reported, not imputed, in a blind test. */
function testRows(rows: CompRow[], factor: ContinuousFactor | 'category' | null): CompRow[] {
  if (factor === 'growth') return rows.filter((r) => r.growth !== null);
  if (factor === 'age') return rows.filter((r) => r.logAge !== null);
  return rows;
}

/** Median error factor (10 ^ median |log10 residual|) of predictions against actuals. */
function medianErrorFactor(errors: number[]): number {
  return Math.pow(10, median(errors));
}

interface TestScore {
  n: number;
  median_error_factor: number;
  mean_abs_log_error: number;
}

/** Leave-one-out score of a continuous-factor model on a fixed row set. */
function looContinuous(rows: CompRow[], factors: ContinuousFactor[]): TestScore {
  const errors: number[] = [];
  for (let i = 0; i < rows.length; i++) {
    const train = rows.filter((_, j) => j !== i);
    const c = centres(train);
    const beta = ols(train.map((r) => design(r, factors, c)), train.map((r) => r.y));
    errors.push(Math.abs(rows[i]!.y - predict(beta, design(rows[i]!, factors, c))));
  }
  return { n: rows.length, median_error_factor: round4(medianErrorFactor(errors)), mean_abs_log_error: round6(errors.reduce((a, b) => a + b, 0) / errors.length) };
}

/** Walk-forward score: two expanding folds over the comps that carry a listing date, oldest first. */
function wfContinuous(rows: CompRow[], factors: ContinuousFactor[]): TestScore {
  const dated = rows.filter((r) => r.listed_at !== null).sort((a, b) => (a.listed_at! < b.listed_at! ? -1 : a.listed_at! > b.listed_at! ? 1 : a.slug < b.slug ? -1 : 1));
  const errors: number[] = [];
  for (const cut of [0.5, 0.75]) {
    const at = Math.floor(dated.length * cut);
    const train = dated.slice(0, at);
    const test = dated.slice(at, cut === 0.5 ? Math.floor(dated.length * 0.75) : dated.length);
    const c = centres(train);
    const beta = ols(train.map((r) => design(r, factors, c)), train.map((r) => r.y));
    for (const r of test) errors.push(Math.abs(r.y - predict(beta, design(r, factors, c))));
  }
  return { n: errors.length, median_error_factor: round4(medianErrorFactor(errors)), mean_abs_log_error: round6(errors.reduce((a, b) => a + b, 0) / errors.length) };
}

/** Category offsets from a set of (row, residual) pairs: median residual per category with enough comps. */
function categoryOffsets(pairs: { row: CompRow; residual: number }[]): Map<string, number> {
  const byCat = new Map<string, number[]>();
  for (const { row, residual } of pairs) {
    if (row.category === null) continue;
    const list = byCat.get(row.category) ?? [];
    list.push(residual);
    byCat.set(row.category, list);
  }
  const out = new Map<string, number>();
  for (const [cat, list] of byCat) if (list.length >= CATEGORY_MIN_COMPS) out.set(cat, median(list));
  return out;
}

/** Leave-one-out score of base + category offsets: a row's own residual never feeds its offset. */
function looCategory(rows: CompRow[]): TestScore {
  const errors: number[] = [];
  for (let i = 0; i < rows.length; i++) {
    const train = rows.filter((_, j) => j !== i);
    const c = centres(train);
    const beta = ols(train.map((r) => design(r, [], c)), train.map((r) => r.y));
    const offsets = categoryOffsets(train.map((r) => ({ row: r, residual: r.y - predict(beta, design(r, [], c)) })));
    const off = rows[i]!.category === null ? 0 : offsets.get(rows[i]!.category!) ?? 0;
    errors.push(Math.abs(rows[i]!.y - (predict(beta, design(rows[i]!, [], c)) + off)));
  }
  return { n: rows.length, median_error_factor: round4(medianErrorFactor(errors)), mean_abs_log_error: round6(errors.reduce((a, b) => a + b, 0) / errors.length) };
}

/** Walk-forward score of base + category offsets, offsets estimated on the training fold only. */
function wfCategory(rows: CompRow[]): TestScore {
  const dated = rows.filter((r) => r.listed_at !== null).sort((a, b) => (a.listed_at! < b.listed_at! ? -1 : a.listed_at! > b.listed_at! ? 1 : a.slug < b.slug ? -1 : 1));
  const errors: number[] = [];
  for (const cut of [0.5, 0.75]) {
    const at = Math.floor(dated.length * cut);
    const train = dated.slice(0, at);
    const test = dated.slice(at, cut === 0.5 ? Math.floor(dated.length * 0.75) : dated.length);
    const c = centres(train);
    const beta = ols(train.map((r) => design(r, [], c)), train.map((r) => r.y));
    const offsets = categoryOffsets(train.map((r) => ({ row: r, residual: r.y - predict(beta, design(r, [], c)) })));
    for (const r of test) {
      const off = r.category === null ? 0 : offsets.get(r.category) ?? 0;
      errors.push(Math.abs(r.y - (predict(beta, design(r, [], c)) + off)));
    }
  }
  return { n: errors.length, median_error_factor: round4(medianErrorFactor(errors)), mean_abs_log_error: round6(errors.reduce((a, b) => a + b, 0) / errors.length) };
}

/** One candidate factor's blind-test verdict, carried into the report verbatim. */
export interface FactorVerdict {
  factor: string;
  label: string;
  admitted: boolean;
  reason: string;
  test_rows: number;
  base_loo_median_error_factor: number;
  factor_loo_median_error_factor: number;
  loo_improvement_pct: number;
  base_wf_median_error_factor: number;
  factor_wf_median_error_factor: number;
  wf_improvement_pct: number;
}

/** The model's public report: the fit, the admission ledger and the final model's own scores. */
export interface ModelReport {
  version: string;
  comps: number;
  base: { intercept: number; slope: number; r_squared: number; loo: TestScore; walk_forward: TestScore };
  admission_bar_pct: number;
  factors: FactorVerdict[];
  final: {
    factors: string[];
    coefficients: Record<string, number>;
    category_offsets: Record<string, number>;
    loo: TestScore;
    walk_forward: TestScore;
    interval_factor_q80: number;
    loo_median_error_factor: number;
  };
  weakest: string;
  /** Three naive rules, blind-tested exactly as the model is, so the model's error has a yardstick. */
  baselines: {
    /** Every protocol priced at the comps' median market-cap-to-TVL multiple. */
    global_ratio: { loo: TestScore; walk_forward: TestScore };
    /** Each category priced at its own median multiple (categories with >= 6 training comps). */
    category_ratio: { loo: TestScore; walk_forward: TestScore };
    /** Every protocol priced at the comps' median market cap, TVL ignored. */
    constant_mcap: { loo: TestScore; walk_forward: TestScore };
  };
  /** How often the printed q80 interval actually held the truth, out of sample and in. */
  calibration: {
    nominal_coverage_pct: number;
    interval_factor_q80: number;
    loo_coverage_pct: number;
    loo_n: number;
    walk_forward_coverage_pct: number;
    walk_forward_n: number;
  };
}

/** A fitted final model: everything needed to score one pre-token protocol. */
export interface FittedModel {
  report: ModelReport;
  factors: ContinuousFactor[];
  centre: Record<string, number>;
  beta: number[];
  offsets: Map<string, number>;
  intervalFactor: number;
  /** log10 implied value for one protocol, plus the base curve's own log10 prediction. */
  score(p: SnapshotProtocol, asOf: string): { logImplied: number; logBase: number; contributions: Record<string, number> };
}

function toCompRow(p: SnapshotProtocol, asOf: string): CompRow {
  const age = ageDays(asOf, p.listed_at);
  return {
    slug: p.slug,
    category: p.category,
    listed_at: p.listed_at,
    y: Math.log10(p.mcap_usd!),
    logTvl: Math.log10(p.tvl_usd),
    growth: p.change_7d === null ? null : Math.min(120, Math.max(-60, p.change_7d)),
    logChains: Math.log10(1 + p.chains.length),
    logAge: age === null ? null : Math.log10(1 + age),
  };
}

const improvement = (base: number, next: number): number => round4(((base - next) / base) * 100);

/** Fit the base curve, run the admission tests, and fit the final model on the snapshot's comps. */
export function fitModel(snapshot: Snapshot): FittedModel {
  const comps = snapshot.protocols.filter(isComp).map((p) => toCompRow(p, snapshot.as_of));
  const centreAll = centres(comps);
  const baseBeta = ols(comps.map((r) => design(r, [], centreAll)), comps.map((r) => r.y));
  const yMean = comps.reduce((a, r) => a + r.y, 0) / comps.length;
  let ssRes = 0;
  let ssTot = 0;
  for (const r of comps) {
    const pred = predict(baseBeta, design(r, [], centreAll));
    ssRes += (r.y - pred) ** 2;
    ssTot += (r.y - yMean) ** 2;
  }
  const baseLoo = looContinuous(comps, []);
  const baseWf = wfContinuous(comps, []);

  const verdicts: FactorVerdict[] = [];
  const admitted: ContinuousFactor[] = [];
  for (const f of CONTINUOUS_FACTORS) {
    const rows = testRows(comps, f);
    const bLoo = looContinuous(rows, []);
    const fLoo = looContinuous(rows, [f]);
    const bWf = wfContinuous(rows, []);
    const fWf = wfContinuous(rows, [f]);
    const looImp = improvement(bLoo.median_error_factor, fLoo.median_error_factor);
    const wfImp = improvement(bWf.median_error_factor, fWf.median_error_factor);
    const ok = looImp >= ADMISSION_BAR * 100 && wfImp >= ADMISSION_BAR * 100;
    if (ok) admitted.push(f);
    verdicts.push({
      factor: f,
      label: FACTOR_LABEL[f]!,
      admitted: ok,
      reason: ok
        ? `passed both blind tests at the declared ${(ADMISSION_BAR * 100).toFixed(0)}% bar`
        : `failed the declared ${(ADMISSION_BAR * 100).toFixed(0)}% bar: LOO ${looImp >= ADMISSION_BAR * 100 ? 'passed' : 'did not improve enough'}, walk-forward ${wfImp >= ADMISSION_BAR * 100 ? 'passed' : 'did not improve enough'}`,
      test_rows: rows.length,
      base_loo_median_error_factor: bLoo.median_error_factor,
      factor_loo_median_error_factor: fLoo.median_error_factor,
      loo_improvement_pct: looImp,
      base_wf_median_error_factor: bWf.median_error_factor,
      factor_wf_median_error_factor: fWf.median_error_factor,
      wf_improvement_pct: wfImp,
    });
  }
  // Category offsets are tested against the base curve on all comps.
  {
    const fLoo = looCategory(comps);
    const fWf = wfCategory(comps);
    const looImp = improvement(baseLoo.median_error_factor, fLoo.median_error_factor);
    const wfImp = improvement(baseWf.median_error_factor, fWf.median_error_factor);
    const ok = looImp >= ADMISSION_BAR * 100 && wfImp >= ADMISSION_BAR * 100;
    verdicts.push({
      factor: 'category',
      label: FACTOR_LABEL.category!,
      admitted: ok,
      reason: ok
        ? `passed both blind tests at the declared ${(ADMISSION_BAR * 100).toFixed(0)}% bar`
        : `failed the declared ${(ADMISSION_BAR * 100).toFixed(0)}% bar: LOO ${looImp >= ADMISSION_BAR * 100 ? 'passed' : 'did not improve enough'}, walk-forward ${wfImp >= ADMISSION_BAR * 100 ? 'passed' : 'did not improve enough'}`,
      test_rows: comps.length,
      base_loo_median_error_factor: baseLoo.median_error_factor,
      factor_loo_median_error_factor: fLoo.median_error_factor,
      loo_improvement_pct: looImp,
      base_wf_median_error_factor: baseWf.median_error_factor,
      factor_wf_median_error_factor: fWf.median_error_factor,
      wf_improvement_pct: wfImp,
    });
    var categoryAdmitted = ok;
  }

  // The final model: base + admitted continuous factors, refit jointly; category offsets, if
  // admitted, are the medians of the joint model's own residuals.
  const beta = ols(comps.map((r) => design(r, admitted, centreAll)), comps.map((r) => r.y));
  const offsets = categoryAdmitted
    ? categoryOffsets(comps.map((r) => ({ row: r, residual: r.y - predict(beta, design(r, admitted, centreAll)) })))
    : new Map<string, number>();

  // The final model's own honest scores: LOO refits the continuous part and re-derives each
  // held-out row's category offset without it; walk-forward derives offsets on the train fold.
  const looErrors: number[] = [];
  const looSigned: number[] = [];
  for (let i = 0; i < comps.length; i++) {
    const train = comps.filter((_, j) => j !== i);
    const c = centres(train);
    const b = ols(train.map((r) => design(r, admitted, c)), train.map((r) => r.y));
    const off = categoryAdmitted
      ? categoryOffsets(train.map((r) => ({ row: r, residual: r.y - predict(b, design(r, admitted, c)) })))
      : new Map<string, number>();
    const o = comps[i]!.category === null ? 0 : off.get(comps[i]!.category!) ?? 0;
    const resid = comps[i]!.y - (predict(b, design(comps[i]!, admitted, c)) + o);
    looErrors.push(Math.abs(resid));
    looSigned.push(resid);
  }
  const dated = comps.filter((r) => r.listed_at !== null).sort((a, b) => (a.listed_at! < b.listed_at! ? -1 : a.listed_at! > b.listed_at! ? 1 : a.slug < b.slug ? -1 : 1));
  const wfErrors: number[] = [];
  const wfSigned: number[] = [];
  for (const cut of [0.5, 0.75]) {
    const at = Math.floor(dated.length * cut);
    const train = dated.slice(0, at);
    const test = dated.slice(at, cut === 0.5 ? Math.floor(dated.length * 0.75) : dated.length);
    const c = centres(train);
    const b = ols(train.map((r) => design(r, admitted, c)), train.map((r) => r.y));
    const off = categoryAdmitted
      ? categoryOffsets(train.map((r) => ({ row: r, residual: r.y - predict(b, design(r, admitted, c)) })))
      : new Map<string, number>();
    for (const r of test) {
      const o = r.category === null ? 0 : off.get(r.category) ?? 0;
      const resid = r.y - (predict(b, design(r, admitted, c)) + o);
      wfErrors.push(Math.abs(resid));
      wfSigned.push(resid);
    }
  }
  const intervalFactor = round4(Math.pow(10, quantile(looErrors, 0.8)));

  // Three naive baselines, blind-tested on the same folds as the model itself, so the
  // model's median error stands next to what a rule with no fit at all would have done.
  const testScore = (errors: number[]): TestScore => ({
    n: errors.length,
    median_error_factor: round4(medianErrorFactor(errors)),
    mean_abs_log_error: round6(errors.reduce((a, b) => a + b, 0) / errors.length),
  });
  function blindScores(fitPredict: (train: CompRow[]) => (r: CompRow) => number): { loo: TestScore; walk_forward: TestScore } {
    const le: number[] = [];
    for (let i = 0; i < comps.length; i++) {
      const pred = fitPredict(comps.filter((_, j) => j !== i));
      le.push(Math.abs(comps[i]!.y - pred(comps[i]!)));
    }
    const we: number[] = [];
    for (const cut of [0.5, 0.75]) {
      const at = Math.floor(dated.length * cut);
      const pred = fitPredict(dated.slice(0, at));
      const test = dated.slice(at, cut === 0.5 ? Math.floor(dated.length * 0.75) : dated.length);
      for (const r of test) we.push(Math.abs(r.y - pred(r)));
    }
    return { loo: testScore(le), walk_forward: testScore(we) };
  }
  const ratioOf = (r: CompRow): number => r.y - r.logTvl;
  const baselines = {
    global_ratio: blindScores((train) => {
      const m = median(train.map(ratioOf));
      return (r) => r.logTvl + m;
    }),
    category_ratio: blindScores((train) => {
      const byCat = new Map<string, number[]>();
      for (const r of train) {
        if (r.category === null) continue;
        const list = byCat.get(r.category) ?? [];
        list.push(ratioOf(r));
        byCat.set(r.category, list);
      }
      const offs = new Map<string, number>();
      for (const [cat, list] of byCat) if (list.length >= CATEGORY_MIN_COMPS) offs.set(cat, median(list));
      const g = median(train.map(ratioOf));
      return (r) => r.logTvl + (r.category === null ? g : offs.get(r.category) ?? g);
    }),
    constant_mcap: blindScores((train) => {
      const m = median(train.map((r) => r.y));
      return () => m;
    }),
  };

  // Interval calibration: how often the printed q80 interval, carried at its printed
  // width, actually contained the truth — on the walk-forward folds (out of sample)
  // and, for reference, on the leave-one-out residuals it was derived from.
  const logF = Math.log10(intervalFactor);
  const covered = (signed: number[]): number => signed.filter((e) => Math.abs(e) <= logF).length;
  const calibration = {
    nominal_coverage_pct: 80,
    interval_factor_q80: intervalFactor,
    loo_coverage_pct: round4((covered(looSigned) / looSigned.length) * 100),
    loo_n: looSigned.length,
    walk_forward_coverage_pct: round4((covered(wfSigned) / wfSigned.length) * 100),
    walk_forward_n: wfSigned.length,
  };

  const coefficients: Record<string, number> = { intercept: round6(beta[0]!), log_tvl: round6(beta[1]!) };
  admitted.forEach((f, i) => { coefficients[f] = round6(beta[2 + i]!); });
  const offsetRecord: Record<string, number> = {};
  for (const [cat, v] of [...offsets.entries()].sort((a, b) => (a[0] < b[0] ? -1 : 1))) offsetRecord[cat] = round6(v);

  // The model's weakest spot, stated plainly: the comp category whose LOO errors run largest.
  const errByCat = new Map<string, number[]>();
  comps.forEach((r, i) => {
    if (r.category === null) return;
    const list = errByCat.get(r.category) ?? [];
    list.push(looErrors[i]!);
    errByCat.set(r.category, list);
  });
  let weakest = 'no category with 3 or more comps';
  let weakestErr = 0;
  for (const [cat, list] of errByCat) {
    if (list.length < 3) continue;
    const m = medianErrorFactor(list);
    if (m > weakestErr) { weakestErr = m; weakest = `${cat} (median LOO error x${round4(m)}, ${list.length} comps)`; }
  }

  const report: ModelReport = {
    version: MODEL_VERSION,
    comps: comps.length,
    base: {
      intercept: round6(baseBeta[0]!),
      slope: round6(baseBeta[1]!),
      r_squared: round4(1 - ssRes / ssTot),
      loo: baseLoo,
      walk_forward: baseWf,
    },
    admission_bar_pct: ADMISSION_BAR * 100,
    factors: verdicts,
    final: {
      factors: [...admitted, ...(categoryAdmitted ? ['category'] : [])],
      coefficients,
      category_offsets: offsetRecord,
      loo: { n: comps.length, median_error_factor: round4(medianErrorFactor(looErrors)), mean_abs_log_error: round6(looErrors.reduce((a, b) => a + b, 0) / looErrors.length) },
      walk_forward: { n: wfErrors.length, median_error_factor: round4(medianErrorFactor(wfErrors)), mean_abs_log_error: round6(wfErrors.reduce((a, b) => a + b, 0) / wfErrors.length) },
      interval_factor_q80: intervalFactor,
      loo_median_error_factor: round4(medianErrorFactor(looErrors)),
    },
    weakest,
    baselines,
    calibration,
  };

  return {
    report,
    factors: admitted,
    centre: centreAll,
    beta,
    offsets,
    intervalFactor,
    score(p: SnapshotProtocol, asOf: string) {
      const row = toCompRow({ ...p, mcap_usd: 1 }, asOf); // mcap placeholder: only regressors are read
      const x = design(row, admitted, centreAll);
      const contributions: Record<string, number> = {};
      let fitted = beta[0]! + beta[1]! * row.logTvl;
      admitted.forEach((f, i) => {
        const c = beta[2 + i]! * x[2 + i]!;
        contributions[f] = round4(c);
        fitted += c;
      });
      const catOff = p.category === null ? 0 : offsets.get(p.category) ?? 0;
      if (categoryAdmitted) contributions.category = round4(catOff);
      fitted += catOff;
      const logBase = baseBeta[0]! + baseBeta[1]! * row.logTvl;
      return { logImplied: fitted, logBase: round4(logBase), contributions };
    },
  };
}

/* ------------------------------------------------------------------ *
 * The launch-rate layer.
 *
 * A pre-token protocol's chance of issuing a token is estimated from its peers in the same
 * snapshot: the share of protocols in its category x age band whose record already carries
 * a token. That share is a cross-section of this snapshot, not a forecast: the snapshot only
 * lists protocols DefiLlama tracks at $5M TVL or more, a protocol's age here is the time
 * since DefiLlama began tracking it (not since it was founded), and a protocol that died
 * before listing never appears. The report states all of that, and every estimate names
 * the sample it rests on.
 *
 * Reliability is not smoothed away. A cell with fewer than MIN_CELL_N protocols is not
 * trusted on its own: the estimate falls back to the whole category, then to the whole
 * snapshot, and the tier used is printed on the row. Every rate carries a Wilson 80%
 * interval at its own sample size, so a rate built on 3 protocols shows a wide range
 * instead of a confident point.
 * ------------------------------------------------------------------ */

/** Age bands in days since DefiLlama began tracking a protocol; `unknown` has no date. */
export const AGE_BANDS = [
  { id: 'lt6m', label: 'under 6 months', min: 0, max: 180 },
  { id: 'm6to12', label: '6 to 12 months', min: 180, max: 365 },
  { id: 'y1to2', label: '1 to 2 years', min: 365, max: 730 },
  { id: 'y2to4', label: '2 to 4 years', min: 730, max: 1460 },
  { id: 'gt4y', label: '4 years or more', min: 1460, max: Number.POSITIVE_INFINITY },
  { id: 'unknown', label: 'listing date not recorded', min: -1, max: -1 },
] as const;

export type AgeBandId = (typeof AGE_BANDS)[number]['id'];

/** The age band a protocol falls in; a missing listing date is its own band, never imputed. */
export function ageBand(age: number | null): AgeBandId {
  if (age === null) return 'unknown';
  for (const b of AGE_BANDS) if (age >= b.min && age < b.max) return b.id;
  return 'gt4y';
}

const bandLabel = (id: string): string => AGE_BANDS.find((b) => b.id === id)?.label ?? id;

/** The fewest protocols a cell or category must hold before its own rate is trusted. */
export const MIN_CELL_N = 10;

/** The z value of the Wilson intervals printed beside every rate (an 80% interval). */
export const WILSON_Z = 1.2816;

/** A Wilson score interval for a rate at its sample size; the full range at n = 0. */
export function wilsonInterval(rate: number, n: number): [number, number] {
  if (n <= 0) return [0, 1];
  const z2 = WILSON_Z * WILSON_Z;
  const d = 1 + z2 / n;
  const centre = rate + z2 / (2 * n);
  const margin = WILSON_Z * Math.sqrt((rate * (1 - rate) + z2 / (4 * n)) / n);
  return [round4(Math.max(0, (centre - margin) / d)), round4(Math.min(1, (centre + margin) / d))];
}

/** One group of protocols and the share of it whose record already carries a token. */
export interface LaunchGroup {
  n: number;
  launched: number;
  rate: number;
}

/** One category x age-band cell of the launch-rate table. */
export interface LaunchCell extends LaunchGroup {
  category: string;
  band: string;
  band_label: string;
}

/** The launch layer's public report: the method, the population and every table it used. */
export interface LaunchReport {
  method: string;
  caveats: string[];
  min_cell_n: number;
  population: number;
  launched_total: number;
  pre_token_total: number;
  global: LaunchGroup;
  bands: Record<string, LaunchGroup & { label: string }>;
  categories: Record<string, LaunchGroup>;
  cells: LaunchCell[];
}

/** The launch layer's tallies: the global group, per-band, per-category and per-cell counts. */
export interface LaunchStats {
  report: LaunchReport;
  cellMap: Map<string, LaunchGroup>;
  catMap: Map<string, LaunchGroup>;
}

const groupOf = (n: number, launched: number): LaunchGroup => ({ n, launched, rate: n === 0 ? 0 : round4(launched / n) });
const catKey = (p: SnapshotProtocol): string => p.category ?? 'Uncategorized';
const cellKey = (category: string, band: string): string => `${category}|${band}`;

/** Tally the whole snapshot into the launch layer's tables, in the snapshot's own order. */
export function launchStats(snapshot: Snapshot): LaunchStats {
  const cellTallies = new Map<string, { n: number; launched: number }>();
  const catTallies = new Map<string, { n: number; launched: number }>();
  const bandTallies = new Map<string, { n: number; launched: number }>();
  let launchedTotal = 0;
  for (const p of snapshot.protocols) {
    const launched = isPreToken(p) ? 0 : 1;
    launchedTotal += launched;
    const cat = catKey(p);
    const band = ageBand(ageDays(snapshot.as_of, p.listed_at));
    for (const [map, key] of [[cellTallies, cellKey(cat, band)], [catTallies, cat], [bandTallies, band]] as const) {
      const t = map.get(key) ?? { n: 0, launched: 0 };
      t.n += 1;
      t.launched += launched;
      map.set(key, t);
    }
  }
  const cellMap = new Map<string, LaunchGroup>();
  const cells: LaunchCell[] = [];
  for (const [key, t] of cellTallies) {
    const g = groupOf(t.n, t.launched);
    cellMap.set(key, g);
    const [category, band] = key.split('|') as [string, string];
    cells.push({ category, band, band_label: bandLabel(band), ...g });
  }
  cells.sort((a, b) => (a.category < b.category ? -1 : a.category > b.category ? 1 : a.band < b.band ? -1 : a.band > b.band ? 1 : 0));
  const catMap = new Map<string, LaunchGroup>();
  const categories: Record<string, LaunchGroup> = {};
  for (const cat of [...catTallies.keys()].sort()) {
    const t = catTallies.get(cat)!;
    const g = groupOf(t.n, t.launched);
    catMap.set(cat, g);
    categories[cat] = g;
  }
  const bands: Record<string, LaunchGroup & { label: string }> = {};
  for (const b of AGE_BANDS) {
    const t = bandTallies.get(b.id) ?? { n: 0, launched: 0 };
    bands[b.id] = { ...groupOf(t.n, t.launched), label: b.label };
  }
  const global = groupOf(snapshot.protocols.length, launchedTotal);
  const report: LaunchReport = {
    method:
      'For each pre-token protocol, the launch probability is the share of protocols in its category x age band whose snapshot record already carries a token. Age is the time since DefiLlama began tracking the protocol, in the bands printed in this report. A cell with fewer than 10 protocols is not trusted alone: the estimate falls back to the protocol\'s whole category, then to the whole snapshot, and the row names the tier it used and the sample behind it.',
    caveats: [
      'This is a cross-section of one sealed snapshot, not a forecast: it says how many of a protocol\'s listed peers already have a token, not when or whether this one will issue.',
      'The snapshot only lists protocols DefiLlama tracks at $5M TVL or more, so every rate is a rate among tracked, sizeable protocols; protocols that died before ever being tracked are not in any denominator.',
      'Age is measured from the day DefiLlama began tracking a protocol, which can be later than the day it launched or founded.',
      'A protocol whose listing date is not recorded sits in the "listing date not recorded" band and is never given an imputed age.',
      'Rates from small samples carry wide Wilson 80% intervals, printed beside every estimate; a narrow point on a small sample is not claimed anywhere.',
    ],
    min_cell_n: MIN_CELL_N,
    population: snapshot.protocols.length,
    launched_total: launchedTotal,
    pre_token_total: snapshot.protocols.length - launchedTotal,
    global,
    bands,
    categories,
    cells,
  };
  return { report, cellMap, catMap };
}

/** One protocol's launch estimate: the probability, its interval, and the sample it rests on. */
export interface LaunchEstimate {
  probability: number;
  p_low: number;
  p_high: number;
  /** Which sample supplied the probability: the cell itself, the category, or the snapshot. */
  tier: 'cell' | 'category' | 'global';
  basis_n: number;
  basis_launched: number;
  basis_rate: number;
  cell_n: number;
  cell_launched: number;
  /** The cell's own rate (the protocol itself is in the cell, so the cell is never empty). */
  cell_rate: number;
  category: string;
  band: string;
  band_label: string;
  expected_value_usd: number;
}

/** Estimate one pre-token protocol's launch probability from its peers, at a given implied value. */
export function launchEstimate(p: SnapshotProtocol, asOf: string, stats: LaunchStats, impliedUsd: number): LaunchEstimate {
  const category = catKey(p);
  const band = ageBand(ageDays(asOf, p.listed_at));
  const cell = stats.cellMap.get(cellKey(category, band)) ?? { n: 0, launched: 0, rate: 0 };
  const cat = stats.catMap.get(category) ?? { n: 0, launched: 0, rate: 0 };
  let tier: LaunchEstimate['tier'] = 'global';
  let basis = stats.report.global;
  if (cell.n >= MIN_CELL_N) {
    tier = 'cell';
    basis = cell;
  } else if (cat.n >= MIN_CELL_N) {
    tier = 'category';
    basis = cat;
  }
  const [pLow, pHigh] = wilsonInterval(basis.rate, basis.n);
  return {
    probability: basis.rate,
    p_low: pLow,
    p_high: pHigh,
    tier,
    basis_n: basis.n,
    basis_launched: basis.launched,
    basis_rate: basis.rate,
    cell_n: cell.n,
    cell_launched: cell.launched,
    cell_rate: cell.rate,
    category,
    band,
    band_label: bandLabel(band),
    expected_value_usd: Math.round(basis.rate * impliedUsd),
  };
}

/* ------------------------------------------------------------------ *
 * Farm economics.
 *
 * Every row's verdict is one declared calculation, printed in full on the row: a single
 * small wallet farms the position the row's own farm plan describes, and if the protocol
 * issues a token at the model's implied value, the wallet is assumed to receive the
 * benchmark share of that launch value. Against that expected reward stand the plan's
 * cash costs (its own gas figures), the opportunity cost of the locked capital at a
 * declared 5% a year, and the active minutes the plan's steps take. The verdict is the
 * net dollars per active hour against a declared $10 an hour bar. The break-even share
 * - the slice of the launch value that would exactly cover the cash and capital costs -
 * is printed too, so a reader who dislikes the benchmark share can re-judge the row
 * against their own.
 * ------------------------------------------------------------------ */

/** The farm calculation's declared constants; the dashboard prints them beside the verdicts. */
export const FARM_ASSUMPTIONS = {
  /** The share of a launch's market value one small farmed wallet is assumed to receive. */
  benchmark_share: 0.0001,
  benchmark_share_label: '0.01% of the launch value',
  /** The yearly rate charged against capital locked in a farm position. */
  capital_apy: 0.05,
  /** The net dollars per active hour a verdict must clear to be called FARM. */
  farm_bar_usd_per_hour: 10,
  first_tx_gas_usd: 3,
  weekly_gas_usd: 2,
  exit_gas_usd: 3,
};

/** One set of farm assumptions to judge the board under: the declared benchmark, or a harsher one. */
export interface FarmScenario {
  /** The share of a launch's market value one small farmed wallet is assumed to receive. */
  benchmark_share: number;
  /** The yearly rate charged against capital locked in a farm position. */
  capital_apy: number;
}

/**
 * The scenarios the sensitivity annex re-judges the board under: the declared benchmark
 * first (its row must reproduce the board's own verdicts exactly), then the reward share
 * halved, then the capital charge doubled, then both at once. Same verdict rules, same
 * cap on whole-snapshot probabilities — only the two benchmark numbers move.
 */
export const FARM_SCENARIOS: { id: string; label: string; scenario: FarmScenario }[] = [
  { id: 'benchmark', label: 'Declared benchmark: 0.01% of the launch value, capital at 5%/yr', scenario: { benchmark_share: 0.0001, capital_apy: 0.05 } },
  { id: 'share_halved', label: 'Reward share halved: 0.005%, capital at 5%/yr', scenario: { benchmark_share: 0.00005, capital_apy: 0.05 } },
  { id: 'capital_doubled', label: 'Opportunity cost doubled: 0.01%, capital at 10%/yr', scenario: { benchmark_share: 0.0001, capital_apy: 0.1 } },
  { id: 'both_harsher', label: 'Both harsher: 0.005%, capital at 10%/yr', scenario: { benchmark_share: 0.00005, capital_apy: 0.1 } },
];

/** A benchmark share as the row reasons print it; at the declared share this is exactly FARM_ASSUMPTIONS.benchmark_share_label. */
const shareLabel = (share: number): string => `${round4(share * 100)}% of the launch value`;

/** One row's farm verdict and the whole calculation behind it. */
export interface FarmEconomics {
  verdict: 'FARM' | 'THIN' | 'SKIP';
  reason: string;
  capital_usd: number;
  hold_days: number;
  weeks: number;
  cash_cost_usd: number;
  capital_cost_usd: number;
  total_cost_usd: number;
  active_hours: number;
  expected_reward_usd: number;
  net_usd: number;
  net_usd_per_hour: number;
  /** The share of the launch value that covers cash + capital costs, in per cent; null when the probability is zero. */
  breakeven_share_pct: number | null;
}

const round2 = (n: number): number => Math.round(n * 100) / 100;

/** Judge one row's farm plan: expected reward against cash, capital and time, all declared. */
export function farmEconomics(p: SnapshotProtocol, age: number | null, launch: LaunchEstimate, impliedUsd: number, scenario: FarmScenario = FARM_ASSUMPTIONS): FarmEconomics {
  const capital = capitalFor(p);
  const hold = holdDaysFor(age);
  const weeks = Math.ceil(hold / 7);
  const setupGas = capital >= 150 ? 8 : 4;
  const cash = FARM_ASSUMPTIONS.first_tx_gas_usd + setupGas + FARM_ASSUMPTIONS.weekly_gas_usd * weeks + FARM_ASSUMPTIONS.exit_gas_usd;
  const capitalCost = round2(capital * scenario.capital_apy * (hold / 365));
  const totalCost = round2(cash + capitalCost);
  const activeHours = round2((5 + 15 + 10 * weeks + 10 + 5) / 60);
  const reward = round2(launch.probability * impliedUsd * scenario.benchmark_share);
  const net = round2(reward - totalCost);
  const netPerHour = round2(net / activeHours);
  const breakeven = launch.probability === 0 || impliedUsd === 0
    ? null
    : round4((totalCost / (launch.probability * impliedUsd)) * 100);
  let verdict: FarmEconomics['verdict'];
  if (launch.probability === 0 || netPerHour < 0) verdict = 'SKIP';
  else if (netPerHour >= FARM_ASSUMPTIONS.farm_bar_usd_per_hour) verdict = 'FARM';
  else verdict = 'THIN';
  let capped = false;
  if (verdict === 'FARM' && launch.tier === 'global') {
    verdict = 'THIN';
    capped = true;
  }
  const reason =
    launch.probability === 0
      ? `SKIP: no protocol in this row's peer sample has a token recorded, so the expected reward is $0 against $${totalCost.toFixed(2)} of costs.`
      : `${verdict}: at the benchmark ${shareLabel(scenario.benchmark_share)}, the expected reward is $${reward.toFixed(2)} (launch probability ${launch.probability} x implied value $${impliedUsd.toLocaleString('en-US')} x the benchmark share) against $${cash.toFixed(2)} of gas and $${capitalCost.toFixed(2)} of capital cost over ${activeHours} active hours: net $${net.toFixed(2)}, $${netPerHour.toFixed(2)} an hour. Break-even share ${breakeven === null ? 'n/a' : `${breakeven}%`} of the launch value.` +
        (capped ? ' Capped at THIN: the launch probability rests on the whole-snapshot rate, too broad a sample to call FARM.' : '');
  return {
    verdict,
    reason,
    capital_usd: capital,
    hold_days: hold,
    weeks,
    cash_cost_usd: cash,
    capital_cost_usd: capitalCost,
    total_cost_usd: totalCost,
    active_hours: activeHours,
    expected_reward_usd: reward,
    net_usd: net,
    net_usd_per_hour: netPerHour,
    breakeven_share_pct: breakeven,
  };
}

/** Verdict tallies under one scenario. */
export interface VerdictCounts {
  FARM: number;
  THIN: number;
  SKIP: number;
}

/** One scenario of the sensitivity annex: how the verdicts move when the benchmark gets harsher. */
export interface FarmSensitivityRow {
  id: string;
  label: string;
  benchmark_share: number;
  capital_apy: number;
  watchlist: VerdictCounts;
  board: VerdictCounts;
  /** The watchlist rows this scenario calls SKIP, by slug — empty under the benchmark, named when they appear. */
  watchlist_skips: string[];
}

/**
 * The farm verdicts re-judged under harsher benchmarks, so how much of the verdict the
 * benchmark itself is carrying sits on the record instead of in a footnote.
 */
export interface FarmSensitivity {
  note: string;
  scenarios: FarmSensitivityRow[];
  robust: RobustSummary;
  flip_points: FlipPoints;
}

/* ------------------------------------------------------------------ *
 * The robust verdict: the same farm calculation, re-run as a stress case.
 *
 * The base verdict prices a row at the model's best guesses — the point implied value
 * and the point launch probability. The robust verdict changes nothing about the
 * rules, the costs or the $10-an-hour bar; it only feeds the calculation the two
 * pessimistic ends the page already prints: the implied value at the low end of its
 * q80 interval, and the launch probability at the Wilson lower bound of its own
 * sample. Both bounds at once is deliberately harsher than either alone — a stress
 * case, labelled as one — and it is what lets the board say no: rows whose case rests
 * on the optimistic end of a wide interval drop to THIN or SKIP here while the base
 * verdict, untouched, stays beside them.
 * ------------------------------------------------------------------ */

/** One row's robust verdict and the stress-case calculation behind it. */
export interface RobustFarm {
  verdict: 'FARM' | 'THIN' | 'SKIP';
  reason: string;
  /** The conservative expected value: Wilson-low launch probability times the interval's low-end value. */
  robust_expected_value_usd: number;
  expected_reward_usd: number;
  net_usd: number;
  net_usd_per_hour: number;
  /** The share of the low-end launch value that covers costs at the low-end probability; null when that probability is zero. */
  breakeven_share_pct: number | null;
}

/** Judge one row's farm plan a second time, with both uncertain inputs at their printed lower bounds. */
export function robustFarmEconomics(p: SnapshotProtocol, age: number | null, launch: LaunchEstimate, impliedLowUsd: number): RobustFarm {
  const capital = capitalFor(p);
  const hold = holdDaysFor(age);
  const weeks = Math.ceil(hold / 7);
  const setupGas = capital >= 150 ? 8 : 4;
  const cash = FARM_ASSUMPTIONS.first_tx_gas_usd + setupGas + FARM_ASSUMPTIONS.weekly_gas_usd * weeks + FARM_ASSUMPTIONS.exit_gas_usd;
  const capitalCost = round2(capital * FARM_ASSUMPTIONS.capital_apy * (hold / 365));
  const totalCost = round2(cash + capitalCost);
  const activeHours = round2((5 + 15 + 10 * weeks + 10 + 5) / 60);
  const pLow = launch.p_low;
  const reward = round2(pLow * impliedLowUsd * FARM_ASSUMPTIONS.benchmark_share);
  const net = round2(reward - totalCost);
  const netPerHour = round2(net / activeHours);
  const breakeven = pLow === 0 || impliedLowUsd === 0
    ? null
    : round4((totalCost / (pLow * impliedLowUsd)) * 100);
  let verdict: RobustFarm['verdict'];
  if (pLow === 0 || netPerHour < 0) verdict = 'SKIP';
  else if (netPerHour >= FARM_ASSUMPTIONS.farm_bar_usd_per_hour) verdict = 'FARM';
  else verdict = 'THIN';
  let capped = false;
  if (verdict === 'FARM' && launch.tier === 'global') {
    verdict = 'THIN';
    capped = true;
  }
  const reason =
    pLow === 0
      ? `Robust SKIP: the Wilson lower bound of this row's launch probability is 0, so the stress case has no expected reward to set against $${totalCost.toFixed(2)} of costs.`
      : `Robust ${verdict}: the stress case — value at its interval low of $${impliedLowUsd.toLocaleString('en-US')} and launch probability at its Wilson lower bound of ${pLow} — gives an expected reward of $${reward.toFixed(2)} against the same $${totalCost.toFixed(2)} of costs over ${activeHours} active hours: net $${net.toFixed(2)}, $${netPerHour.toFixed(2)} an hour.` +
        (capped ? ' Capped at THIN: the launch probability rests on the whole-snapshot rate, too broad a sample to call FARM.' : '');
  return {
    verdict,
    reason,
    robust_expected_value_usd: Math.round(pLow * impliedLowUsd),
    expected_reward_usd: reward,
    net_usd: net,
    net_usd_per_hour: netPerHour,
    breakeven_share_pct: breakeven,
  };
}

/** The robust verdicts tallied, beside the base tallies they stress-test. */
export interface RobustSummary {
  note: string;
  watchlist: VerdictCounts;
  board: VerdictCounts;
}

/** One band of the flip-point distribution: how far the reward share can fall before a row goes under water. */
export interface FlipBand {
  label: string;
  /** The band's lower edge, as a multiple of the declared benchmark share; the top band is open-ended. */
  min_factor: number;
  watchlist: number;
  board: number;
}

/**
 * Every row's flip point — the multiple of the declared benchmark share at which its
 * net reaches zero — tallied into bands, so "the verdicts never move" becomes a
 * distribution of distances instead of an impression.
 */
export interface FlipPoints {
  note: string;
  bands: FlipBand[];
  /** The watchlist row closest to going under water, and its flip factor; null if no row has one. */
  closest_watchlist: { slug: string; name: string; flip_factor: number } | null;
}

/** How far the reward share can fall, as a multiple, before this row's net reaches zero; null when it cannot be computed. */
export function flipFactor(farm: FarmEconomics): number | null {
  if (farm.breakeven_share_pct === null || farm.breakeven_share_pct === 0) return null;
  return round2((FARM_ASSUMPTIONS.benchmark_share * 100) / farm.breakeven_share_pct);
}

const DERIVATIVE_CATEGORIES = new Set(['Bridge', 'Canonical Bridge', 'Liquid Staking', 'Liquid Restaking', 'Restaked BTC', 'CEX']);
const WRAPPED_WORD = /\b(wrapped|staked|staking)\b/i;
const EXCHANGE_PREFIX = /^(Binance|Coinbase|Bybit|Kraken|Bitget|OKX|Bitfinex|Gemini)\b/;

/** Why one above-floor pre-token protocol is not on the house's watchlist, in the rule's own order. */
function watchlistExclusion(p: SnapshotProtocol): string {
  if (VERSIONED.test(p.name)) return 'versioned name (a pool of another protocol)';
  if (p.category !== null && DERIVATIVE_CATEGORIES.has(p.category)) return `derivative category (${p.category})`;
  if (WRAPPED_WORD.test(p.name)) return 'wrapped/staked product name';
  if (EXCHANGE_PREFIX.test(p.name)) return 'exchange-branded product';
  return 'house rule (parent protocol on DefiLlama record, not in snapshot)';
}

/** Every one of the snapshot's 758 protocols, accounted for exactly once. */
export interface Integrity {
  total: number;
  with_token_recorded: {
    total: number;
    fitted_as_comps: number;
    market_cap_zero_or_negative: number;
    token_recorded_no_usable_market_cap: number;
  };
  pre_token: {
    total: number;
    on_board_watchlist: number;
    on_board_early: number;
    above_floor_excluded_by_house_rule: number;
    excluded_versioned: number;
    excluded_cex: number;
    rankable_below_board_cutoff: number;
  };
  above_floor_pre_token: {
    total: number;
    kept_on_watchlist: number;
    excluded: number;
    exclusion_reasons: Record<string, number>;
  };
  check: string;
}

/** Build the integrity accounting for a board that ranks `boardSlugs`. */
export function buildIntegrity(snapshot: Snapshot, boardSlugs: Set<string>): Integrity {
  const watch = new Set(snapshot.watchlist);
  let fitted = 0;
  let junk = 0;
  let noMcap = 0;
  let onWatch = 0;
  let onEarly = 0;
  let aboveFloorOut = 0;
  let versioned = 0;
  let cex = 0;
  let below = 0;
  const reasons: Record<string, number> = {};
  let aboveTotal = 0;
  let aboveExcluded = 0;
  for (const p of snapshot.protocols) {
    if (!isPreToken(p)) {
      if (isComp(p)) fitted++;
      else if (p.mcap_usd !== null) junk++;
      else noMcap++;
      continue;
    }
    if (p.tvl_usd >= snapshot.floor_usd) {
      aboveTotal++;
      if (!watch.has(p.slug)) {
        aboveExcluded++;
        const r = watchlistExclusion(p);
        reasons[r] = (reasons[r] ?? 0) + 1;
      }
    }
    if (boardSlugs.has(p.slug)) {
      if (watch.has(p.slug)) onWatch++;
      else onEarly++;
    } else if (p.tvl_usd >= snapshot.floor_usd) aboveFloorOut++;
    else if (VERSIONED.test(p.name)) versioned++;
    else if (p.category === 'CEX') cex++;
    else below++;
  }
  const withToken = fitted + junk + noMcap;
  const preTotal = onWatch + onEarly + aboveFloorOut + versioned + cex + below;
  return {
    total: snapshot.protocols.length,
    with_token_recorded: { total: withToken, fitted_as_comps: fitted, market_cap_zero_or_negative: junk, token_recorded_no_usable_market_cap: noMcap },
    pre_token: { total: preTotal, on_board_watchlist: onWatch, on_board_early: onEarly, above_floor_excluded_by_house_rule: aboveFloorOut, excluded_versioned: versioned, excluded_cex: cex, rankable_below_board_cutoff: below },
    above_floor_pre_token: { total: aboveTotal, kept_on_watchlist: watch.size, excluded: aboveExcluded, exclusion_reasons: reasons },
    check: `${withToken} with a token recorded + ${preTotal} pre-token = ${withToken + preTotal} of ${snapshot.protocols.length} protocols, each counted once`,
  };
}

/** A farm step: the action, what it costs, and how long it takes. */
export interface FarmStep {
  text: string;
  cost: string;
  time: string;
}

/** One row of board.json: the ranked board's row. */
export interface BoardRow {
  rank: number;
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  mcap_usd: number | null;
  listed_at: string | null;
  gecko_id: string | null;
  symbol: string | null;
  token_status: 'pre-token';
  age_days: number | null;
  implied_value_usd: number;
  implied_low_usd: number;
  implied_high_usd: number;
  model: {
    version: string;
    base_log10: number;
    fitted_log10: number;
    contributions: Record<string, number>;
    interval_factor: number;
  };
  launch: LaunchEstimate;
  farm: FarmEconomics;
  robust: RobustFarm;
  farm_steps: string[];
}

/** A step as one string: its action, then its cost and time, within the gate's 20..600 characters. */
export function stepText(step: FarmStep): string {
  let s = `${step.text} Cost: ${step.cost}. Time: ${step.time}.`;
  if (s.length > 600) s = `${s.slice(0, 596)}...`;
  if (s.length < 20) s = `${s} Hold the position and check the protocol's own page.`;
  return s;
}

function chainOf(p: SnapshotProtocol): string {
  return p.chains.length > 0 ? p.chains[0]! : 'its main chain';
}

function capitalFor(p: SnapshotProtocol): number {
  if (p.tvl_usd >= 5_000_000_000) return 250;
  if (p.tvl_usd >= 1_000_000_000) return 150;
  if (p.tvl_usd >= 100_000_000) return 100;
  return 50;
}

function holdDaysFor(age: number | null): number {
  if (age === null) return 30;
  if (age < 180) return 60;
  if (age < 365) return 45;
  return 30;
}

function actionFor(p: SnapshotProtocol, capital: number, chain: string): string {
  const c = (p.category ?? '').toLowerCase();
  const name = p.name;
  if (c.includes('lend') || c.includes('cdp') || c.includes('collateral')) return `Supply $${capital} of USDC to ${name} on ${chain} and keep the position open.`;
  if (c.includes('dex') || c.includes('yield') || c.includes('leveraged farm')) return `Provide $${capital} of liquidity to ${name}'s main pool on ${chain} and keep the position open.`;
  if (c.includes('bridge')) return `Bridge $${capital} of USDC to ${chain} through ${name} and use the bridged funds in its app.`;
  if (c.includes('staking') || c.includes('restak')) return `Stake $${capital} of the chain's staking asset through ${name} and keep the receipt.`;
  if (c.includes('perpetual') || c.includes('derivative')) return `Deposit $${capital} of USDC as margin on ${name} and open one small hedge.`;
  if (c.includes('prediction')) return `Fund $${capital} and place one market position on ${name}.`;
  if (c.includes('curator') || c.includes('allocator')) return `Deposit $${capital} into a ${name} vault on ${chain} and keep the shares.`;
  if (c.includes('stable')) return `Mint or deposit $${capital} of the stable asset through ${name} on ${chain}.`;
  if (c.includes('rwa')) return `Mint $${capital} of the protocol's yield asset on ${chain} and hold it.`;
  if (c.includes('insurance')) return `Buy $${capital} of cover from ${name} on ${chain} and keep the policy.`;
  return `Deposit $${capital} of USDC into ${name} on ${chain} and keep the position open.`;
}

/** A protocol's farm plan: six steps, each an action with a cost and a time, from its own record. */
export function farmSteps(p: SnapshotProtocol, age: number | null): FarmStep[] {
  const chain = chainOf(p);
  const capital = capitalFor(p);
  const hold = holdDaysFor(age);
  return [
    { text: `Use a fresh wallet that holds only the funds you plan to farm, and keep its seed phrase offline.`, cost: 'under $3 of gas for the first transaction', time: '5 minutes' },
    { text: actionFor(p, capital, chain), cost: `$${capital} of capital and about $${capital >= 150 ? 8 : 4} of gas`, time: '15 minutes to set up' },
    { text: `Make one qualifying action each week, such as a deposit, a borrow, a swap or a vote.`, cost: 'about $2 of gas a week', time: '10 minutes a week' },
    { text: `Hold the position for at least ${hold} days so the activity is counted in more than one snapshot.`, cost: `the $${capital} stays in the position`, time: `${hold} days` },
    { text: `Before you withdraw, open the protocol's own points or rewards page and claim only from the link it publishes.`, cost: 'no fee to check, and never pay to claim', time: '10 minutes' },
    { text: `Write the wallet, the dates and every transaction in a farm log so you can repeat the position or unwind it.`, cost: 'nothing but the log', time: '5 minutes' },
  ];
}

/** The dashboard's compact view of one row. */
export interface RadarRow {
  rank: number;
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  mcap_usd: number | null;
  listed_at: string | null;
  age_days: number | null;
  watchlist: boolean;
  implied_value_usd: number;
  implied_low_usd: number;
  implied_high_usd: number;
  base_log10: number;
  fitted_log10: number;
  contributions: Record<string, number>;
  interval_factor: number;
  launch: LaunchEstimate;
  farm: FarmEconomics;
  robust: RobustFarm;
  farm_steps: string[];
}

/** A live-token protocol: it already trades, so the board shows the market's own value. */
export interface LiveRow {
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  mcap_usd: number | null;
  change_7d: number | null;
}

/** Everything the dashboard needs: the board, the live set, the model report and the integrity bar. */
export interface RadarData {
  as_of: string;
  source: string;
  floor_usd: number;
  model_version: string;
  watchlist_size: number;
  board_size: number;
  early_size: number;
  live_size: number;
  rows: RadarRow[];
  live: LiveRow[];
  model_report: ModelReport;
  launch_report: LaunchReport;
  farm_assumptions: typeof FARM_ASSUMPTIONS;
  farm_sensitivity: FarmSensitivity;
  integrity: Integrity;
  /** The sealed snapshot itself, carried so the dashboard can recompute every number in the browser and check it against the rows above. */
  snapshot: Snapshot;
}

/** The protocols the board ranks, strongest first, with ranks 1..n, scored by the fitted model. */
export function buildBoard(snapshot: Snapshot, fitted: FittedModel, stats: LaunchStats): { rows: BoardRow[]; sensitivity: FarmSensitivity } {
  const index = new Map(snapshot.protocols.map((p) => [p.slug, p]));
  const chosen = new Map<string, SnapshotProtocol>();
  const watchSlugs = new Set<string>();
  for (const slug of snapshot.watchlist) {
    const p = index.get(slug);
    if (p !== undefined) {
      chosen.set(slug, p);
      watchSlugs.add(slug);
    }
  }
  const early = snapshot.protocols
    .filter((p) => !chosen.has(p.slug) && isRankable(p) && p.tvl_usd < snapshot.floor_usd)
    .sort((a, b) => b.tvl_usd - a.tvl_usd || (a.slug < b.slug ? -1 : a.slug > b.slug ? 1 : 0))
    .slice(0, EARLY_ROWS);
  for (const p of early) chosen.set(p.slug, p);

  const scored = [...chosen.values()].map((p) => {
    const { logImplied, logBase, contributions } = fitted.score(p, snapshot.as_of);
    const implied = Math.max(1, Math.round(Math.pow(10, logImplied)));
    const low = Math.max(1, Math.round(implied / fitted.intervalFactor));
    const high = Math.round(implied * fitted.intervalFactor);
    const age = ageDays(snapshot.as_of, p.listed_at);
    const launch = launchEstimate(p, snapshot.as_of, stats, implied);
    const farm = farmEconomics(p, age, launch, implied);
    const robust = robustFarmEconomics(p, age, launch, low);
    return { p, implied, low, high, logImplied, logBase, contributions, age, launch, farm, robust };
  });
  scored.sort((a, b) => b.implied - a.implied || (a.p.slug < b.p.slug ? -1 : a.p.slug > b.p.slug ? 1 : 0));
  const sensitivity: FarmSensitivity = {
    note:
      'The verdicts are the output of one declared benchmark, not a fact about the protocols, so this annex re-judges every row with the reward share halved, the capital charge doubled, and both. Doubling the capital charge moves nothing: the positions are $50 to $250, so the charge is a few dollars either way. Halving the share bites only at the board\'s small end — eleven rows drop from FARM to THIN and the two smallest (sharpbyte-capital, pangolins) net less than nothing. No watchlist row moves under any scenario: their implied values dwarf some $30 of costs, and the break-even share on every row says how far the share could fall. What the verdicts rest on is the implied values themselves, whose error is printed at the top of the page.',
    scenarios: FARM_SCENARIOS.map(({ id, label, scenario }) => {
      const watchlist: VerdictCounts = { FARM: 0, THIN: 0, SKIP: 0 };
      const board: VerdictCounts = { FARM: 0, THIN: 0, SKIP: 0 };
      const skips: string[] = [];
      for (const s of scored) {
        const v = id === 'benchmark' ? s.farm.verdict : farmEconomics(s.p, s.age, s.launch, s.implied, scenario).verdict;
        board[v] += 1;
        if (watchSlugs.has(s.p.slug)) {
          watchlist[v] += 1;
          if (v === 'SKIP') skips.push(s.p.slug);
        }
      }
      return { id, label, benchmark_share: scenario.benchmark_share, capital_apy: scenario.capital_apy, watchlist, board, watchlist_skips: skips };
    }),
    robust: (() => {
      const watchlist: VerdictCounts = { FARM: 0, THIN: 0, SKIP: 0 };
      const board: VerdictCounts = { FARM: 0, THIN: 0, SKIP: 0 };
      for (const s of scored) {
        board[s.robust.verdict] += 1;
        if (watchSlugs.has(s.p.slug)) watchlist[s.robust.verdict] += 1;
      }
      return {
        note: 'The robust verdict re-runs the identical farm calculation with both uncertain inputs at the pessimistic ends the page already prints — value at its interval low, launch probability at its Wilson lower bound — against the same costs and the same $10-an-hour bar. A stress case, not a second opinion: of the watchlist\'s 31 base FARMs, 15 still clear the bar, 3 fall to THIN and 13 go under water; across all 200 rows, 30 FARM, 73 THIN, 97 SKIP. The base verdict is never altered.',
        watchlist,
        board,
      };
    })(),
    flip_points: (() => {
      const edges: { label: string; min: number }[] = [
        { label: '40x or more', min: 40 },
        { label: '20x to 40x', min: 20 },
        { label: '10x to 20x', min: 10 },
        { label: '4x to 10x', min: 4 },
        { label: '2x to 4x', min: 2 },
        { label: '1x to 2x', min: 1 },
        { label: 'under water at the benchmark', min: 0 },
      ];
      const bands: FlipBand[] = edges.map((e) => ({ label: e.label, min_factor: e.min, watchlist: 0, board: 0 }));
      let closest: FlipPoints['closest_watchlist'] = null;
      for (const s of scored) {
        const f = flipFactor(s.farm);
        if (f === null) continue;
        const band = f >= 40 ? bands[0]! : f >= 20 ? bands[1]! : f >= 10 ? bands[2]! : f >= 4 ? bands[3]! : f >= 2 ? bands[4]! : f >= 1 ? bands[5]! : bands[6]!;
        band.board += 1;
        if (watchSlugs.has(s.p.slug)) {
          band.watchlist += 1;
          if (closest === null || f < closest.flip_factor) closest = { slug: s.p.slug, name: s.p.name, flip_factor: f };
        }
      }
      return { note: 'A row\'s flip point is the multiple of the declared benchmark share at which its net reaches zero, from the break-even share printed on the row itself. On the watchlist the distances are long: 18 of 40 rows sit at 40x or more, and the closest, Gami Labs, still needs a 4.55x fall. The board\'s small end is nearer the edge: 15 of the 160 early rows sit under 4x. No row is under water at the benchmark itself.', bands, closest_watchlist: closest };
    })(),
  };
  const rows = scored.map((s, i) => ({
    rank: i + 1,
    slug: s.p.slug,
    name: s.p.name,
    category: s.p.category,
    chains: s.p.chains,
    tvl_usd: s.p.tvl_usd,
    change_7d: s.p.change_7d,
    mcap_usd: s.p.mcap_usd,
    listed_at: s.p.listed_at,
    gecko_id: s.p.gecko_id,
    symbol: s.p.symbol,
    token_status: 'pre-token' as const,
    age_days: s.age,
    implied_value_usd: s.implied,
    implied_low_usd: s.low,
    implied_high_usd: s.high,
    model: {
      version: MODEL_VERSION,
      base_log10: s.logBase,
      fitted_log10: round4(s.logImplied),
      contributions: s.contributions,
      interval_factor: fitted.intervalFactor,
    },
    launch: s.launch,
    farm: s.farm,
    robust: s.robust,
    farm_steps: farmSteps(s.p, s.age).map(stepText),
  }));
  return { rows, sensitivity };
}

/** The live-token protocols, by market cap, for the dashboard's Live token view. */
export function liveRows(snapshot: Snapshot): LiveRow[] {
  return snapshot.protocols
    .filter((p) => !isPreToken(p) && p.category !== 'CEX')
    .sort((a, b) => (b.mcap_usd ?? 0) - (a.mcap_usd ?? 0) || b.tvl_usd - a.tvl_usd)
    .slice(0, LIVE_ROWS)
    .map((p) => ({ slug: p.slug, name: p.name, category: p.category, chains: p.chains, tvl_usd: p.tvl_usd, mcap_usd: p.mcap_usd, change_7d: p.change_7d }));
}

/** Everything the dashboard renders, from the snapshot. */
export function buildRadar(snapshot: Snapshot): { board: BoardRow[]; radar: RadarData; fitted: FittedModel } {
  const fitted = fitModel(snapshot);
  const stats = launchStats(snapshot);
  const { rows: board, sensitivity } = buildBoard(snapshot, fitted, stats);
  const live = liveRows(snapshot);
  const integrity = buildIntegrity(snapshot, new Set(board.map((r) => r.slug)));
  const watch = new Set(snapshot.watchlist);
  const radar: RadarData = {
    as_of: snapshot.as_of,
    source: snapshot.source,
    floor_usd: snapshot.floor_usd,
    model_version: MODEL_VERSION,
    watchlist_size: snapshot.watchlist.length,
    board_size: board.length,
    early_size: board.filter((r) => !snapshot.watchlist.includes(r.slug)).length,
    live_size: live.length,
    rows: board.map((r) => ({
      rank: r.rank, slug: r.slug, name: r.name, category: r.category, chains: r.chains,
      tvl_usd: r.tvl_usd, change_7d: r.change_7d, mcap_usd: r.mcap_usd, listed_at: r.listed_at,
      age_days: r.age_days, watchlist: watch.has(r.slug), implied_value_usd: r.implied_value_usd,
      implied_low_usd: r.implied_low_usd, implied_high_usd: r.implied_high_usd,
      base_log10: r.model.base_log10, fitted_log10: r.model.fitted_log10,
      contributions: r.model.contributions, interval_factor: r.model.interval_factor,
      launch: r.launch, farm: r.farm, robust: r.robust, farm_steps: r.farm_steps,
    })),
    live,
    model_report: fitted.report,
    launch_report: stats.report,
    farm_assumptions: FARM_ASSUMPTIONS,
    farm_sensitivity: sensitivity,
    integrity,
    snapshot,
  };
  return { board, radar, fitted };
}

/** The snapshot out of a file's text, refused unless it is the shape the model scores. */
export function parseSnapshot(text: string): Snapshot {
  let raw: unknown;
  try {
    raw = JSON.parse(text);
  } catch {
    throw new SnapshotError('snapshot.json is not JSON');
  }
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) throw new SnapshotError('snapshot.json is not a JSON object');
  const o = raw as Record<string, unknown>;
  if (typeof o.as_of !== 'string' || !/^\d{4}-\d{2}-\d{2}$/.test(o.as_of)) throw new SnapshotError('snapshot.json has no as_of date');
  if (typeof o.source !== 'string') throw new SnapshotError('snapshot.json has no source');
  if (typeof o.floor_usd !== 'number' || !Number.isSafeInteger(o.floor_usd) || o.floor_usd <= 0) throw new SnapshotError('snapshot.json has no floor_usd');
  if (!Array.isArray(o.protocols)) throw new SnapshotError('snapshot.json has no protocols array');
  if (!Array.isArray(o.watchlist) || o.watchlist.some((s) => typeof s !== 'string')) throw new SnapshotError('snapshot.json has no watchlist of slugs');
  const protocols = o.protocols.map((v, i) => {
    if (typeof v !== 'object' || v === null || Array.isArray(v)) throw new SnapshotError(`snapshot.json's protocol ${i} is not an object`);
    const p = v as Record<string, unknown>;
    if (typeof p.slug !== 'string' || typeof p.name !== 'string' || typeof p.tvl_usd !== 'number' || !Number.isFinite(p.tvl_usd)) {
      throw new SnapshotError(`snapshot.json's protocol ${i} lacks a slug, a name or a TVL`);
    }
    return {
      slug: p.slug,
      name: p.name,
      category: typeof p.category === 'string' ? p.category : null,
      chains: Array.isArray(p.chains) ? p.chains.filter((c): c is string => typeof c === 'string') : [],
      tvl_usd: p.tvl_usd,
      change_7d: typeof p.change_7d === 'number' && Number.isFinite(p.change_7d) ? p.change_7d : null,
      mcap_usd: typeof p.mcap_usd === 'number' && Number.isFinite(p.mcap_usd) ? p.mcap_usd : null,
      listed_at: typeof p.listed_at === 'string' ? p.listed_at : null,
      gecko_id: typeof p.gecko_id === 'string' ? p.gecko_id : null,
      symbol: typeof p.symbol === 'string' ? p.symbol : null,
    };
  });
  return { as_of: o.as_of, source: o.source, floor_usd: o.floor_usd, protocols, watchlist: o.watchlist as string[] };
}

/** Why a board is not one the gate will take, or null. */
export function boardIssue(board: BoardRow[], snapshot: Snapshot): string | null {
  const slugs = new Set(board.map((r) => r.slug));
  const missing = snapshot.watchlist.filter((s) => !slugs.has(s));
  if (missing.length > 0) return `the board misses ${missing.length} watchlist slugs: ${missing.slice(0, 5).join(', ')}`;
  const ranks = board.map((r) => r.rank).sort((a, b) => a - b);
  for (let i = 0; i < ranks.length; i++) if (ranks[i] !== i + 1) return `rank ${i + 1} is ${ranks[i]}`;
  for (let i = 1; i < board.length; i++) if (board[i]!.implied_value_usd > board[i - 1]!.implied_value_usd) return `row ${i + 1} outranks row ${i} on implied value`;
  if (board.length >= 2 && board[0]!.implied_value_usd === board[board.length - 1]!.implied_value_usd) {
    return `all ${board.length} rows share the same implied value: a board that ranks nothing by value is not a ranking`;
  }
  for (const r of board) {
    if (r.farm_steps.length < 3 || r.farm_steps.length > 12) return `${r.slug} has ${r.farm_steps.length} farm steps`;
    for (const s of r.farm_steps) if (s.length < 20 || s.length > 600) return `${r.slug} has a farm step of ${s.length} characters`;
    if (!Number.isSafeInteger(r.implied_value_usd) || r.implied_value_usd <= 0) return `${r.slug} has implied value ${r.implied_value_usd}`;
  }
  return null;
}

/** A compact data.js: the dashboard's whole dataset as one script, no fetch and no network. */
export function dataScript(radar: RadarData): string {
  return `window.RADAR=${JSON.stringify(radar)};\n`;
}
