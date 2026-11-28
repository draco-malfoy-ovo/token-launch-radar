// The radar model, ported line for line from lib/model.ts so the page can recompute
// every number it shows, in the browser, from the sealed snapshot carried in data.js.
'use strict';
const MODEL_VERSION = 'radar-4';
const EARLY_ROWS = 160, LIVE_ROWS = 24, ADMISSION_BAR = 0.02, CATEGORY_MIN_COMPS = 6;
const MIN_CELL_N = 10, WILSON_Z = 1.2816;
const AGE_BANDS = [
  { id: 'lt6m', label: 'under 6 months', min: 0, max: 180 },
  { id: 'm6to12', label: '6 to 12 months', min: 180, max: 365 },
  { id: 'y1to2', label: '1 to 2 years', min: 365, max: 730 },
  { id: 'y2to4', label: '2 to 4 years', min: 730, max: 1460 },
  { id: 'gt4y', label: '4 years or more', min: 1460, max: Infinity },
  { id: 'unknown', label: 'listing date not recorded', min: -1, max: -1 },
];
const FARM_ASSUMPTIONS = { benchmark_share: 0.0001, benchmark_share_label: '0.01% of the launch value', capital_apy: 0.05, farm_bar_usd_per_hour: 10, first_tx_gas_usd: 3, weekly_gas_usd: 2, exit_gas_usd: 3 };
const FARM_SCENARIOS = [
  { id: 'benchmark', label: 'Declared benchmark: 0.01% of the launch value, capital at 5%/yr', scenario: { benchmark_share: 0.0001, capital_apy: 0.05 } },
  { id: 'share_halved', label: 'Reward share halved: 0.005%, capital at 5%/yr', scenario: { benchmark_share: 0.00005, capital_apy: 0.05 } },
  { id: 'capital_doubled', label: 'Opportunity cost doubled: 0.01%, capital at 10%/yr', scenario: { benchmark_share: 0.0001, capital_apy: 0.1 } },
  { id: 'both_harsher', label: 'Both harsher: 0.005%, capital at 10%/yr', scenario: { benchmark_share: 0.00005, capital_apy: 0.1 } },
];
const shareLabel = (share) => `${round4(share * 100)}% of the launch value`;
const DAY_MS = 86400000;
const round2 = (n) => Math.round(n * 100) / 100;
const round4 = (n) => Math.round(n * 1e4) / 1e4;
const round6 = (n) => Math.round(n * 1e6) / 1e6;
function ageDays(asOf, listedAt) {
  if (listedAt === null) return null;
  const a = Date.parse(asOf + 'T00:00:00Z'), b = Date.parse(listedAt + 'T00:00:00Z');
  if (!Number.isFinite(a) || !Number.isFinite(b)) return null;
  return Math.max(0, Math.floor((a - b) / DAY_MS));
}
const isPreToken = (p) => p.mcap_usd === null && p.gecko_id === null && p.symbol === null;
const VERSIONED = /\s(V\d+(\.\d+)?|v\d+(\.\d+)?|\d+\.\d+)$/;
const isRankable = (p) => isPreToken(p) && p.category !== 'CEX' && !VERSIONED.test(p.name);
const isComp = (p) => p.mcap_usd !== null && p.mcap_usd > 0 && p.tvl_usd > 0;
function median(values) {
  const v = [...values].sort((a, b) => a - b);
  const mid = Math.floor(v.length / 2);
  return v.length % 2 === 1 ? v[mid] : (v[mid - 1] + v[mid]) / 2;
}
function quantile(values, q) {
  const v = [...values].sort((a, b) => a - b);
  return v[Math.min(v.length - 1, Math.floor(q * v.length))];
}
function solve(A, b) {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let col = 0; col < n; col++) {
    let pivot = col;
    for (let r = col + 1; r < n; r++) if (Math.abs(M[r][col]) > Math.abs(M[pivot][col])) pivot = r;
    const tmp = M[col]; M[col] = M[pivot]; M[pivot] = tmp;
    const d = M[col][col];
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const f = M[r][col] / d;
      if (f === 0) continue;
      for (let c = col; c <= n; c++) M[r][c] = M[r][c] - f * M[col][c];
    }
  }
  return M.map((row, i) => row[n] / row[i]);
}
function ols(X, y) {
  const p = X[0].length;
  const A = Array.from({ length: p }, () => new Array(p).fill(0));
  const b = new Array(p).fill(0);
  for (let i = 0; i < X.length; i++) for (let r = 0; r < p; r++) {
    b[r] += X[i][r] * y[i];
    for (let c = 0; c < p; c++) A[r][c] += X[i][r] * X[i][c];
  }
  return solve(A, b);
}
function predict(beta, x) { let s = 0; for (let i = 0; i < beta.length; i++) s += beta[i] * x[i]; return s; }
function toCompRow(p, asOf) {
  const age = ageDays(asOf, p.listed_at);
  return {
    slug: p.slug, category: p.category, listed_at: p.listed_at,
    y: Math.log10(p.mcap_usd), logTvl: Math.log10(p.tvl_usd),
    growth: p.change_7d === null ? null : Math.min(120, Math.max(-60, p.change_7d)),
    logChains: Math.log10(1 + p.chains.length),
    logAge: age === null ? null : Math.log10(1 + age),
  };
}
const CONTINUOUS_FACTORS = ['growth', 'chains', 'age', 'curvature'];
const FACTOR_LABEL = {
  growth: '7-day TVL growth (clamped to [-60, +120] per cent)',
  chains: 'chain count, log10(1 + chains)',
  age: 'protocol age, log10(1 + age in days)',
  curvature: 'TVL curvature, (log10 TVL - mean)^2',
  category: 'per-category offsets (median residual, categories with >= 6 comps)',
};
function design(row, factors, centre) {
  const x = [1, row.logTvl];
  for (const f of factors) {
    if (f === 'growth') x.push((row.growth ?? centre.growth) - centre.growth);
    else if (f === 'chains') x.push(row.logChains - centre.chains);
    else if (f === 'age') x.push((row.logAge ?? centre.age) - centre.age);
    else x.push((row.logTvl - centre.logTvl) ** 2 - centre.curvature);
  }
  return x;
}
function centres(rows) {
  const mean = (vals) => vals.reduce((a, b) => a + b, 0) / vals.length;
  const logTvlMean = mean(rows.map((r) => r.logTvl));
  return {
    logTvl: logTvlMean,
    growth: mean(rows.filter((r) => r.growth !== null).map((r) => r.growth)),
    chains: mean(rows.map((r) => r.logChains)),
    age: mean(rows.filter((r) => r.logAge !== null).map((r) => r.logAge)),
    curvature: mean(rows.map((r) => (r.logTvl - logTvlMean) ** 2)),
  };
}
function testRows(rows, factor) {
  if (factor === 'growth') return rows.filter((r) => r.growth !== null);
  if (factor === 'age') return rows.filter((r) => r.logAge !== null);
  return rows;
}
const medianErrorFactor = (errors) => Math.pow(10, median(errors));
function looContinuous(rows, factors) {
  const errors = [];
  for (let i = 0; i < rows.length; i++) {
    const train = rows.filter((_, j) => j !== i);
    const c = centres(train);
    const beta = ols(train.map((r) => design(r, factors, c)), train.map((r) => r.y));
    errors.push(Math.abs(rows[i].y - predict(beta, design(rows[i], factors, c))));
  }
  return { n: rows.length, median_error_factor: round4(medianErrorFactor(errors)), mean_abs_log_error: round6(errors.reduce((a, b) => a + b, 0) / errors.length) };
}
function datedSort(a, b) { return a.listed_at < b.listed_at ? -1 : a.listed_at > b.listed_at ? 1 : a.slug < b.slug ? -1 : 1; }
function wfContinuous(rows, factors) {
  const dated = rows.filter((r) => r.listed_at !== null).sort(datedSort);
  const errors = [];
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
function categoryOffsets(pairs) {
  const byCat = new Map();
  for (const { row, residual } of pairs) {
    if (row.category === null) continue;
    const list = byCat.get(row.category) ?? [];
    list.push(residual);
    byCat.set(row.category, list);
  }
  const out = new Map();
  for (const [cat, list] of byCat) if (list.length >= CATEGORY_MIN_COMPS) out.set(cat, median(list));
  return out;
}
function looCategory(rows) {
  const errors = [];
  for (let i = 0; i < rows.length; i++) {
    const train = rows.filter((_, j) => j !== i);
    const c = centres(train);
    const beta = ols(train.map((r) => design(r, [], c)), train.map((r) => r.y));
    const offsets = categoryOffsets(train.map((r) => ({ row: r, residual: r.y - predict(beta, design(r, [], c)) })));
    const off = rows[i].category === null ? 0 : offsets.get(rows[i].category) ?? 0;
    errors.push(Math.abs(rows[i].y - (predict(beta, design(rows[i], [], c)) + off)));
  }
  return { n: rows.length, median_error_factor: round4(medianErrorFactor(errors)), mean_abs_log_error: round6(errors.reduce((a, b) => a + b, 0) / errors.length) };
}
function wfCategory(rows) {
  const dated = rows.filter((r) => r.listed_at !== null).sort(datedSort);
  const errors = [];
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
const improvement = (base, next) => round4(((base - next) / base) * 100);
function fitModel(snapshot) {
  const comps = snapshot.protocols.filter(isComp).map((p) => toCompRow(p, snapshot.as_of));
  const centreAll = centres(comps);
  const baseBeta = ols(comps.map((r) => design(r, [], centreAll)), comps.map((r) => r.y));
  const yMean = comps.reduce((a, r) => a + r.y, 0) / comps.length;
  let ssRes = 0, ssTot = 0;
  for (const r of comps) {
    const pred = predict(baseBeta, design(r, [], centreAll));
    ssRes += (r.y - pred) ** 2;
    ssTot += (r.y - yMean) ** 2;
  }
  const baseLoo = looContinuous(comps, []);
  const baseWf = wfContinuous(comps, []);
  const verdicts = [];
  const admitted = [];
  for (const f of CONTINUOUS_FACTORS) {
    const rows = testRows(comps, f);
    const bLoo = looContinuous(rows, []), fLoo = looContinuous(rows, [f]);
    const bWf = wfContinuous(rows, []), fWf = wfContinuous(rows, [f]);
    const looImp = improvement(bLoo.median_error_factor, fLoo.median_error_factor);
    const wfImp = improvement(bWf.median_error_factor, fWf.median_error_factor);
    const ok = looImp >= ADMISSION_BAR * 100 && wfImp >= ADMISSION_BAR * 100;
    if (ok) admitted.push(f);
    verdicts.push({ factor: f, admitted: ok, test_rows: rows.length, loo_improvement_pct: looImp, wf_improvement_pct: wfImp });
  }
  let categoryAdmitted = false;
  {
    const fLoo = looCategory(comps), fWf = wfCategory(comps);
    const looImp = improvement(baseLoo.median_error_factor, fLoo.median_error_factor);
    const wfImp = improvement(baseWf.median_error_factor, fWf.median_error_factor);
    categoryAdmitted = looImp >= ADMISSION_BAR * 100 && wfImp >= ADMISSION_BAR * 100;
    verdicts.push({ factor: 'category', admitted: categoryAdmitted, test_rows: comps.length, loo_improvement_pct: looImp, wf_improvement_pct: wfImp });
  }
  const beta = ols(comps.map((r) => design(r, admitted, centreAll)), comps.map((r) => r.y));
  const offsets = categoryAdmitted
    ? categoryOffsets(comps.map((r) => ({ row: r, residual: r.y - predict(beta, design(r, admitted, centreAll)) })))
    : new Map();
  const looErrors = [], looSigned = [];
  for (let i = 0; i < comps.length; i++) {
    const train = comps.filter((_, j) => j !== i);
    const c = centres(train);
    const b = ols(train.map((r) => design(r, admitted, c)), train.map((r) => r.y));
    const off = categoryAdmitted ? categoryOffsets(train.map((r) => ({ row: r, residual: r.y - predict(b, design(r, admitted, c)) }))) : new Map();
    const o = comps[i].category === null ? 0 : off.get(comps[i].category) ?? 0;
    const resid = comps[i].y - (predict(b, design(comps[i], admitted, c)) + o);
    looErrors.push(Math.abs(resid));
    looSigned.push(resid);
  }
  const dated = comps.filter((r) => r.listed_at !== null).sort(datedSort);
  const wfErrors = [], wfSigned = [];
  for (const cut of [0.5, 0.75]) {
    const at = Math.floor(dated.length * cut);
    const train = dated.slice(0, at);
    const test = dated.slice(at, cut === 0.5 ? Math.floor(dated.length * 0.75) : dated.length);
    const c = centres(train);
    const b = ols(train.map((r) => design(r, admitted, c)), train.map((r) => r.y));
    const off = categoryAdmitted ? categoryOffsets(train.map((r) => ({ row: r, residual: r.y - predict(b, design(r, admitted, c)) }))) : new Map();
    for (const r of test) {
      const o = r.category === null ? 0 : off.get(r.category) ?? 0;
      const resid = r.y - (predict(b, design(r, admitted, c)) + o);
      wfErrors.push(Math.abs(resid));
      wfSigned.push(resid);
    }
  }
  const intervalFactor = round4(Math.pow(10, quantile(looErrors, 0.8)));
  const testScore = (errors) => ({ n: errors.length, median_error_factor: round4(medianErrorFactor(errors)), mean_abs_log_error: round6(errors.reduce((a, b) => a + b, 0) / errors.length) });
  function blindScores(fitPredict) {
    const le = [], we = [];
    for (let i = 0; i < comps.length; i++) {
      const pred = fitPredict(comps.filter((_, j) => j !== i));
      le.push(Math.abs(comps[i].y - pred(comps[i])));
    }
    for (const cut of [0.5, 0.75]) {
      const at = Math.floor(dated.length * cut);
      const pred = fitPredict(dated.slice(0, at));
      const test = dated.slice(at, cut === 0.5 ? Math.floor(dated.length * 0.75) : dated.length);
      for (const r of test) we.push(Math.abs(r.y - pred(r)));
    }
    return { loo: testScore(le), walk_forward: testScore(we) };
  }
  const ratioOf = (r) => r.y - r.logTvl;
  const baselines = {
    global_ratio: blindScores((train) => { const m = median(train.map(ratioOf)); return (r) => r.logTvl + m; }),
    category_ratio: blindScores((train) => {
      const byCat = new Map();
      for (const r of train) {
        if (r.category === null) continue;
        const list = byCat.get(r.category) ?? [];
        list.push(ratioOf(r));
        byCat.set(r.category, list);
      }
      const offs = new Map();
      for (const [cat, list] of byCat) if (list.length >= CATEGORY_MIN_COMPS) offs.set(cat, median(list));
      const g = median(train.map(ratioOf));
      return (r) => r.logTvl + (r.category === null ? g : offs.get(r.category) ?? g);
    }),
    constant_mcap: blindScores((train) => { const m = median(train.map((r) => r.y)); return () => m; }),
  };
  const logF = Math.log10(intervalFactor);
  const covered = (signed) => signed.filter((e) => Math.abs(e) <= logF).length;
  const calibration = {
    nominal_coverage_pct: 80,
    interval_factor_q80: intervalFactor,
    loo_coverage_pct: round4((covered(looSigned) / looSigned.length) * 100),
    loo_n: looSigned.length,
    walk_forward_coverage_pct: round4((covered(wfSigned) / wfSigned.length) * 100),
    walk_forward_n: wfSigned.length,
  };
  const report = {
    version: MODEL_VERSION, comps: comps.length,
    base: { intercept: round6(baseBeta[0]), slope: round6(baseBeta[1]), r_squared: round4(1 - ssRes / ssTot) },
    final: {
      factors: [...admitted, ...(categoryAdmitted ? ['category'] : [])],
      interval_factor_q80: intervalFactor,
      loo_median_error_factor: round4(medianErrorFactor(looErrors)),
    },
    baselines, calibration,
  };
  return {
    report, factors: admitted, centre: centreAll, beta, offsets, intervalFactor, categoryAdmitted, baseBeta,
    score(p, asOf) {
      const row = toCompRow({ ...p, mcap_usd: 1 }, asOf);
      const x = design(row, admitted, centreAll);
      let fitted = beta[0] + beta[1] * row.logTvl;
      admitted.forEach((f, i) => { fitted += beta[2 + i] * x[2 + i]; });
      fitted += p.category === null ? 0 : offsets.get(p.category) ?? 0;
      return { logImplied: fitted, logBase: round4(baseBeta[0] + baseBeta[1] * row.logTvl) };
    },
  };
}
function ageBand(age) {
  if (age === null) return 'unknown';
  for (const b of AGE_BANDS) if (age >= b.min && age < b.max) return b.id;
  return 'gt4y';
}
const bandLabel = (id) => (AGE_BANDS.find((b) => b.id === id) ?? {}).label ?? id;
function wilsonInterval(rate, n) {
  if (n <= 0) return [0, 1];
  const z2 = WILSON_Z * WILSON_Z;
  const d = 1 + z2 / n;
  const centre = rate + z2 / (2 * n);
  const margin = WILSON_Z * Math.sqrt((rate * (1 - rate) + z2 / (4 * n)) / n);
  return [round4(Math.max(0, (centre - margin) / d)), round4(Math.min(1, (centre + margin) / d))];
}
const groupOf = (n, launched) => ({ n, launched, rate: n === 0 ? 0 : round4(launched / n) });
const catKey = (p) => p.category ?? 'Uncategorized';
const cellKey = (category, band) => category + '|' + band;
function launchStats(snapshot) {
  const cellTallies = new Map(), catTallies = new Map(), bandTallies = new Map();
  let launchedTotal = 0;
  const bump = (map, key, launched) => { const t = map.get(key) ?? { n: 0, launched: 0 }; t.n += 1; t.launched += launched; map.set(key, t); };
  for (const p of snapshot.protocols) {
    const launched = isPreToken(p) ? 0 : 1;
    launchedTotal += launched;
    bump(cellTallies, cellKey(catKey(p), ageBand(ageDays(snapshot.as_of, p.listed_at))), launched);
    bump(catTallies, catKey(p), launched);
    bump(bandTallies, ageBand(ageDays(snapshot.as_of, p.listed_at)), launched);
  }
  const cellMap = new Map(), catMap = new Map();
  for (const [key, t] of cellTallies) cellMap.set(key, groupOf(t.n, t.launched));
  for (const [key, t] of catTallies) catMap.set(key, groupOf(t.n, t.launched));
  const global = groupOf(snapshot.protocols.length, launchedTotal);
  return { cellMap, catMap, global };
}
function launchEstimate(p, asOf, stats, impliedUsd) {
  const category = catKey(p);
  const band = ageBand(ageDays(asOf, p.listed_at));
  const cell = stats.cellMap.get(cellKey(category, band)) ?? { n: 0, launched: 0, rate: 0 };
  const cat = stats.catMap.get(category) ?? { n: 0, launched: 0, rate: 0 };
  let tier = 'global', basis = stats.global;
  if (cell.n >= MIN_CELL_N) { tier = 'cell'; basis = cell; }
  else if (cat.n >= MIN_CELL_N) { tier = 'category'; basis = cat; }
  const [pLow, pHigh] = wilsonInterval(basis.rate, basis.n);
  return {
    probability: basis.rate, p_low: pLow, p_high: pHigh, tier,
    basis_n: basis.n, basis_launched: basis.launched, basis_rate: basis.rate,
    cell_n: cell.n, cell_launched: cell.launched, cell_rate: cell.rate,
    category, band, band_label: bandLabel(band),
    expected_value_usd: Math.round(basis.rate * impliedUsd),
  };
}
function chainOf(p) { return p.chains.length > 0 ? p.chains[0] : 'its main chain'; }
function capitalFor(p) {
  if (p.tvl_usd >= 5000000000) return 250;
  if (p.tvl_usd >= 1000000000) return 150;
  if (p.tvl_usd >= 100000000) return 100;
  return 50;
}
function holdDaysFor(age) {
  if (age === null) return 30;
  if (age < 180) return 60;
  if (age < 365) return 45;
  return 30;
}
function farmEconomics(p, age, launch, impliedUsd, scenario) {
  const sc = scenario || FARM_ASSUMPTIONS;
  const capital = capitalFor(p);
  const hold = holdDaysFor(age);
  const weeks = Math.ceil(hold / 7);
  const setupGas = capital >= 150 ? 8 : 4;
  const cash = FARM_ASSUMPTIONS.first_tx_gas_usd + setupGas + FARM_ASSUMPTIONS.weekly_gas_usd * weeks + FARM_ASSUMPTIONS.exit_gas_usd;
  const capitalCost = round2(capital * sc.capital_apy * (hold / 365));
  const totalCost = round2(cash + capitalCost);
  const activeHours = round2((5 + 15 + 10 * weeks + 10 + 5) / 60);
  const reward = round2(launch.probability * impliedUsd * sc.benchmark_share);
  const net = round2(reward - totalCost);
  const netPerHour = round2(net / activeHours);
  const breakeven = launch.probability === 0 || impliedUsd === 0 ? null : round4((totalCost / (launch.probability * impliedUsd)) * 100);
  let verdict;
  if (launch.probability === 0 || netPerHour < 0) verdict = 'SKIP';
  else if (netPerHour >= FARM_ASSUMPTIONS.farm_bar_usd_per_hour) verdict = 'FARM';
  else verdict = 'THIN';
  let capped = false;
  if (verdict === 'FARM' && launch.tier === 'global') { verdict = 'THIN'; capped = true; }
  const reason = launch.probability === 0
    ? `SKIP: no protocol in this row's peer sample has a token recorded, so the expected reward is $0 against $${totalCost.toFixed(2)} of costs.`
    : `${verdict}: at the benchmark ${shareLabel(sc.benchmark_share)}, the expected reward is $${reward.toFixed(2)} (launch probability ${launch.probability} x implied value $${impliedUsd.toLocaleString('en-US')} x the benchmark share) against $${cash.toFixed(2)} of gas and $${capitalCost.toFixed(2)} of capital cost over ${activeHours} active hours: net $${net.toFixed(2)}, $${netPerHour.toFixed(2)} an hour. Break-even share ${breakeven === null ? 'n/a' : breakeven + '%'} of the launch value.` + (capped ? ' Capped at THIN: the launch probability rests on the whole-snapshot rate, too broad a sample to call FARM.' : '');
  return { verdict, reason, capital_usd: capital, hold_days: hold, weeks, cash_cost_usd: cash, capital_cost_usd: capitalCost, total_cost_usd: totalCost, active_hours: activeHours, expected_reward_usd: reward, net_usd: net, net_usd_per_hour: netPerHour, breakeven_share_pct: breakeven };
}
function robustFarmEconomics(p, age, launch, impliedLowUsd) {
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
  const breakeven = pLow === 0 || impliedLowUsd === 0 ? null : round4((totalCost / (pLow * impliedLowUsd)) * 100);
  let verdict;
  if (pLow === 0 || netPerHour < 0) verdict = 'SKIP';
  else if (netPerHour >= FARM_ASSUMPTIONS.farm_bar_usd_per_hour) verdict = 'FARM';
  else verdict = 'THIN';
  let capped = false;
  if (verdict === 'FARM' && launch.tier === 'global') { verdict = 'THIN'; capped = true; }
  const reason = pLow === 0
    ? `Robust SKIP: the Wilson lower bound of this row's launch probability is 0, so the stress case has no expected reward to set against $${totalCost.toFixed(2)} of costs.`
    : `Robust ${verdict}: the stress case — value at its interval low of $${impliedLowUsd.toLocaleString('en-US')} and launch probability at its Wilson lower bound of ${pLow} — gives an expected reward of $${reward.toFixed(2)} against the same $${totalCost.toFixed(2)} of costs over ${activeHours} active hours: net $${net.toFixed(2)}, $${netPerHour.toFixed(2)} an hour.` + (capped ? ' Capped at THIN: the launch probability rests on the whole-snapshot rate, too broad a sample to call FARM.' : '');
  return { verdict, reason, robust_expected_value_usd: Math.round(pLow * impliedLowUsd), expected_reward_usd: reward, net_usd: net, net_usd_per_hour: netPerHour, breakeven_share_pct: breakeven };
}
function flipFactor(farm) {
  if (farm.breakeven_share_pct === null || farm.breakeven_share_pct === 0) return null;
  return round2((FARM_ASSUMPTIONS.benchmark_share * 100) / farm.breakeven_share_pct);
}
const DERIVATIVE_CATEGORIES = new Set(['Bridge', 'Canonical Bridge', 'Liquid Staking', 'Liquid Restaking', 'Restaked BTC', 'CEX']);
const WRAPPED_WORD = /\b(wrapped|staked|staking)\b/i;
const EXCHANGE_PREFIX = /^(Binance|Coinbase|Bybit|Kraken|Bitget|OKX|Bitfinex|Gemini)\b/;
function watchlistExclusion(p) {
  if (VERSIONED.test(p.name)) return 'versioned name (a pool of another protocol)';
  if (p.category !== null && DERIVATIVE_CATEGORIES.has(p.category)) return `derivative category (${p.category})`;
  if (WRAPPED_WORD.test(p.name)) return 'wrapped/staked product name';
  if (EXCHANGE_PREFIX.test(p.name)) return 'exchange-branded product';
  return 'house rule (parent protocol on DefiLlama record, not in snapshot)';
}

function buildBoard(snapshot, fitted, stats) {
  const index = new Map(snapshot.protocols.map((p) => [p.slug, p]));
  const chosen = new Map();
  const watchSlugs = new Set();
  for (const slug of snapshot.watchlist) { const p = index.get(slug); if (p !== undefined) { chosen.set(slug, p); watchSlugs.add(slug); } }
  const early = snapshot.protocols
    .filter((p) => !chosen.has(p.slug) && isRankable(p) && p.tvl_usd < snapshot.floor_usd)
    .sort((a, b) => b.tvl_usd - a.tvl_usd || (a.slug < b.slug ? -1 : a.slug > b.slug ? 1 : 0))
    .slice(0, EARLY_ROWS);
  for (const p of early) chosen.set(p.slug, p);
  const scored = [...chosen.values()].map((p) => {
    const { logImplied, logBase } = fitted.score(p, snapshot.as_of);
    const implied = Math.max(1, Math.round(Math.pow(10, logImplied)));
    const low = Math.max(1, Math.round(implied / fitted.intervalFactor));
    const high = Math.round(implied * fitted.intervalFactor);
    const age = ageDays(snapshot.as_of, p.listed_at);
    const launch = launchEstimate(p, snapshot.as_of, stats, implied);
    const farm = farmEconomics(p, age, launch, implied);
    const robust = robustFarmEconomics(p, age, launch, low);
    return { p, implied, low, high, logImplied, logBase, age, launch, farm, robust };
  });
  scored.sort((a, b) => b.implied - a.implied || (a.p.slug < b.p.slug ? -1 : a.p.slug > b.p.slug ? 1 : 0));
  const sensitivity = buildSensitivity(scored, watchSlugs);
  const rows = scored.map((s, i) => ({
    rank: i + 1, slug: s.p.slug, name: s.p.name, category: s.p.category, chains: s.p.chains,
    tvl_usd: s.p.tvl_usd, change_7d: s.p.change_7d, listed_at: s.p.listed_at, age_days: s.age,
    implied_value_usd: s.implied, implied_low_usd: s.low, implied_high_usd: s.high,
    launch: s.launch, farm: s.farm, robust: s.robust, farm_steps: farmSteps(s.p, s.age).map(stepText),
  }));
  return { rows, sensitivity };
}

function buildRadar(snapshot) {
  const fitted = fitModel(snapshot);
  const stats = launchStats(snapshot);
  const { rows: board, sensitivity } = buildBoard(snapshot, fitted, stats);
  const integrity = buildIntegrity(snapshot, new Set(board.map((r) => r.slug)));
  return { board, integrity, model_report: fitted.report, farm_sensitivity: sensitivity };
}
const RADAR_MODEL = { buildRadar, fitModel, launchStats, MODEL_VERSION };
if (typeof window !== 'undefined') window.RADAR_MODEL = RADAR_MODEL;
if (typeof module !== 'undefined') module.exports = RADAR_MODEL;

function buildIntegrity(snapshot, boardSlugs) {
  const watch = new Set(snapshot.watchlist);
  let fitted = 0, junk = 0, noMcap = 0, onWatch = 0, onEarly = 0, aboveFloorOut = 0, versioned = 0, cex = 0, below = 0, aboveTotal = 0, aboveExcluded = 0;
  const reasons = {};
  for (const p of snapshot.protocols) {
    if (!isPreToken(p)) {
      if (isComp(p)) fitted++;
      else if (p.mcap_usd !== null) junk++;
      else noMcap++;
      continue;
    }
    if (p.tvl_usd >= snapshot.floor_usd) {
      aboveTotal++;
      if (!watch.has(p.slug)) { aboveExcluded++; const r = watchlistExclusion(p); reasons[r] = (reasons[r] ?? 0) + 1; }
    }
    if (boardSlugs.has(p.slug)) { if (watch.has(p.slug)) onWatch++; else onEarly++; }
    else if (p.tvl_usd >= snapshot.floor_usd) aboveFloorOut++;
    else if (VERSIONED.test(p.name)) versioned++;
    else if (p.category === 'CEX') cex++;
    else below++;
  }
  const withToken = fitted + junk + noMcap;
  const preTotal = onWatch + onEarly + aboveFloorOut + versioned + cex + below;
  return {
    check: `${withToken} with a token recorded + ${preTotal} pre-token = ${withToken + preTotal} of ${snapshot.protocols.length} protocols, each counted once`,
    with_token_recorded: { total: withToken, fitted_as_comps: fitted },
    pre_token: { total: preTotal, on_board_watchlist: onWatch, on_board_early: onEarly },
    above_floor_pre_token: { total: aboveTotal, kept_on_watchlist: watch.size, excluded: aboveExcluded, exclusion_reasons: reasons },
  };
}

function buildSensitivity(scored, watchSlugs) {
  return {
    note: 'The verdicts are the output of one declared benchmark, not a fact about the protocols, so this annex re-judges every row with the reward share halved, the capital charge doubled, and both. Doubling the capital charge moves nothing: the positions are $50 to $250, so the charge is a few dollars either way. Halving the share bites only at the board\'s small end — eleven rows drop from FARM to THIN and the two smallest (sharpbyte-capital, pangolins) net less than nothing. No watchlist row moves under any scenario: their implied values dwarf some $30 of costs, and the break-even share on every row says how far the share could fall. What the verdicts rest on is the implied values themselves, whose error is printed at the top of the page.',
    scenarios: FARM_SCENARIOS.map(({ id, label, scenario }) => {
      const watchlist = { FARM: 0, THIN: 0, SKIP: 0 };
      const boardCounts = { FARM: 0, THIN: 0, SKIP: 0 };
      const skips = [];
      for (const s of scored) {
        const v = id === 'benchmark' ? s.farm.verdict : farmEconomics(s.p, s.age, s.launch, s.implied, scenario).verdict;
        boardCounts[v] += 1;
        if (watchSlugs.has(s.p.slug)) {
          watchlist[v] += 1;
          if (v === 'SKIP') skips.push(s.p.slug);
        }
      }
      return { id, label, benchmark_share: scenario.benchmark_share, capital_apy: scenario.capital_apy, watchlist, board: boardCounts, watchlist_skips: skips };
    }),
    robust: (() => {
      const watchlist = { FARM: 0, THIN: 0, SKIP: 0 };
      const board = { FARM: 0, THIN: 0, SKIP: 0 };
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
      const edges = [
        { label: '40x or more', min: 40 },
        { label: '20x to 40x', min: 20 },
        { label: '10x to 20x', min: 10 },
        { label: '4x to 10x', min: 4 },
        { label: '2x to 4x', min: 2 },
        { label: '1x to 2x', min: 1 },
        { label: 'under water at the benchmark', min: 0 },
      ];
      const bands = edges.map((e) => ({ label: e.label, min_factor: e.min, watchlist: 0, board: 0 }));
      let closest = null;
      for (const s of scored) {
        const f = flipFactor(s.farm);
        if (f === null) continue;
        const band = f >= 40 ? bands[0] : f >= 20 ? bands[1] : f >= 10 ? bands[2] : f >= 4 ? bands[3] : f >= 2 ? bands[4] : f >= 1 ? bands[5] : bands[6];
        band.board += 1;
        if (watchSlugs.has(s.p.slug)) {
          band.watchlist += 1;
          if (closest === null || f < closest.flip_factor) closest = { slug: s.p.slug, name: s.p.name, flip_factor: f };
        }
      }
      return { note: 'A row\'s flip point is the multiple of the declared benchmark share at which its net reaches zero, from the break-even share printed on the row itself. On the watchlist the distances are long: 18 of 40 rows sit at 40x or more, and the closest, Gami Labs, still needs a 4.55x fall. The board\'s small end is nearer the edge: 15 of the 160 early rows sit under 4x. No row is under water at the benchmark itself.', bands, closest_watchlist: closest };
    })(),
  };
}


function actionFor(p, capital, chain) {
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
function farmSteps(p, age) {
  const chain = chainOf(p);
  const capital = capitalFor(p);
  const hold = holdDaysFor(age);
  return [
    { text: 'Use a fresh wallet that holds only the funds you plan to farm, and keep its seed phrase offline.', cost: 'under $3 of gas for the first transaction', time: '5 minutes' },
    { text: actionFor(p, capital, chain), cost: `$${capital} of capital and about $${capital >= 150 ? 8 : 4} of gas`, time: '15 minutes to set up' },
    { text: 'Make one qualifying action each week, such as a deposit, a borrow, a swap or a vote.', cost: 'about $2 of gas a week', time: '10 minutes a week' },
    { text: `Hold the position for at least ${hold} days so the activity is counted in more than one snapshot.`, cost: `the $${capital} stays in the position`, time: `${hold} days` },
    { text: "Before you withdraw, open the protocol's own points or rewards page and claim only from the link it publishes.", cost: 'no fee to check, and never pay to claim', time: '10 minutes' },
    { text: 'Write the wallet, the dates and every transaction in a farm log so you can repeat the position or unwind it.', cost: 'nothing but the log', time: '5 minutes' },
  ];
}
function stepText(step) {
  let s = `${step.text} Cost: ${step.cost}. Time: ${step.time}.`;
  if (s.length > 600) s = s.slice(0, 596) + '...';
  if (s.length < 20) s = s + " Hold the position and check the protocol's own page.";
  return s;
}
