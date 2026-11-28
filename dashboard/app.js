// Token Launch Radar page. It renders window.RADAR (written by main.ts), then recomputes
// the entire model from the sealed snapshot with model.js — the same arithmetic as
// lib/model.ts — and checks every row it shows against the recomputation, in the open.
(function () {
  'use strict';
  var R = window.RADAR;
  if (!R) return;
  var $ = function (id) { return document.getElementById(id); };
  var esc = function (s) { return String(s).replace(/[&<>"]/g, function (c) { return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]; }); };
  function fmtUsd(n) {
    if (n === null || n === undefined || !isFinite(n)) return 'n/a';
    if (Math.abs(n) >= 1e9) return '$' + (n / 1e9).toFixed(2) + 'B';
    if (Math.abs(n) >= 1e6) return '$' + (n / 1e6).toFixed(1) + 'M';
    if (Math.abs(n) >= 1e3) return '$' + Math.round(n / 1e3) + 'K';
    return '$' + Math.round(n);
  }
  function fmtAge(d) {
    if (d === null || d === undefined) return 'unknown';
    if (d >= 365) return (d / 365).toFixed(1) + 'y';
    if (d >= 30) return Math.round(d / 30.44) + 'mo';
    return d + 'd';
  }
  var pct = function (x) { return (x * 100).toFixed(1) + '%'; };
  var bySlug = {};
  R.rows.forEach(function (r) { bySlug[r.slug] = r; });

  /* ---- the self-check: refit everything, compare every row -------------------- */
  var sc = $('selfcheck');
  try {
    var re = window.RADAR_MODEL.buildRadar(R.snapshot);
    var reBy = {};
    re.board.forEach(function (r) { reBy[r.slug] = r; });
    var ok = 0, bad = [];
    R.rows.forEach(function (row) {
      var m = reBy[row.slug], good = !!m;
      if (good) {
        ['rank', 'implied_value_usd', 'implied_low_usd', 'implied_high_usd'].forEach(function (f) {
          if (row[f] !== m[f]) { good = false; bad.push(row.slug + ': ' + f + ' shows ' + row[f] + ', recomputed ' + m[f]); }
        });
        if (row.launch.probability !== m.launch.probability || row.launch.expected_value_usd !== m.launch.expected_value_usd) { good = false; bad.push(row.slug + ': launch probability or expected value differs'); }
        if (row.farm.verdict !== m.farm.verdict || row.farm.net_usd_per_hour !== m.farm.net_usd_per_hour || row.farm.reason !== m.farm.reason) { good = false; bad.push(row.slug + ': farm verdict differs'); }
        if (row.robust.verdict !== m.robust.verdict || row.robust.net_usd_per_hour !== m.robust.net_usd_per_hour || row.robust.reason !== m.robust.reason || row.robust.robust_expected_value_usd !== m.robust.robust_expected_value_usd) { good = false; bad.push(row.slug + ': robust verdict differs'); }
        if (row.farm_steps.join('\n') !== m.farm_steps.join('\n')) { good = false; bad.push(row.slug + ': farm steps differ'); }
      } else bad.push(row.slug + ': missing from the recomputation');
      if (good) ok++;
    });
    var integOk = re.integrity.check === R.integrity.check;
    var looOk = re.model_report.final.loo_median_error_factor === R.model_report.final.loo_median_error_factor;
    var sensOk = JSON.stringify(re.farm_sensitivity) === JSON.stringify(R.farm_sensitivity);
    var baseOk = JSON.stringify(re.model_report.baselines) === JSON.stringify(R.model_report.baselines) && JSON.stringify(re.model_report.calibration) === JSON.stringify(R.model_report.calibration);
    if (ok === R.rows.length && integOk && looOk && sensOk && baseOk) {
      sc.innerHTML = '<span class="scbadge">✓ Self-check passed — recomputed in your browser, ' + ok + '/' + R.rows.length + ' rows match</span>' +
        '<details class="scdetails"><summary>What was checked</summary>This page just refitted the whole model from the sealed snapshot in your browser: implied values, intervals, launch probabilities, expected values, both verdicts with their reasons, and farm steps reproduce board.json exactly. The integrity line, the model\'s leave-one-out error, the naive-baseline scores, the interval calibration and the farm-sensitivity annex match too.</details>';
    } else {
      sc.className = 'selfcheck bad';
      sc.innerHTML = '<b>Self-check found differences.</b> ' + ok + '/' + R.rows.length + ' rows reproduce.' + (integOk ? '' : ' The integrity line differs.') + (looOk ? '' : ' The model error differs.') + (sensOk ? '' : ' The farm-sensitivity annex differs.') + (baseOk ? '' : ' The baseline scores differ.') + (bad.length ? ' First differences: ' + esc(bad.slice(0, 5).join('; ')) : '');
    }
  } catch (e) {
    sc.className = 'selfcheck bad';
    sc.textContent = 'Self-check could not run in this browser: ' + e.message;
  }

  /* ---- headline strips --------------------------------------------------------- */
  var mr = R.model_report, lr = R.launch_report, ig = R.integrity;
  var wdist = { FARM: 0, THIN: 0, SKIP: 0 }, adist = { FARM: 0, THIN: 0, SKIP: 0 };
  R.rows.forEach(function (r) { adist[r.farm.verdict]++; if (r.watchlist) wdist[r.farm.verdict]++; });
  $('sub').textContent = 'Pre-token protocols ranked by what a token would be worth, what their peers say about a launch, and whether farming one pays by the hour. Snapshot: ' + R.source + ', as of ' + R.as_of + '. Model ' + R.model_version + '.';
  var kpis = [
    [R.board_size, 'pre-token protocols ranked by implied value'],
    [ig.pre_token.on_board_watchlist + '/' + R.watchlist_size, 'of the official watchlist, all of them ranked'],
    [wdist.FARM + ' / ' + wdist.THIN + ' / ' + wdist.SKIP, 'watchlist verdicts, FARM / THIN / SKIP'],
    ['x' + mr.final.loo_median_error_factor, 'median blind error — half the model\'s predictions land within this of the truth'],
    ['x' + mr.final.interval_factor_q80, 'interval carried by every implied value (q80)'],
    [pct(lr.global.rate), 'of the ' + ig.total + ' snapshot protocols already record a token'],
  ];
  $('kpis').innerHTML = kpis.map(function (k) { return '<div class="kpi"><div class="v">' + esc(k[0]) + '</div><div class="k">' + esc(k[1]) + '</div></div>'; }).join('');
  $('limits').innerHTML = '<b>Read the error before the numbers.</b> The fit is weak and says so: R² ' + mr.base.r_squared + ' on ' + mr.comps + ' comps, and its weakest ground is <b>' + esc(mr.weakest) + '</b>. Every implied value below is a claim inside a x' + mr.final.interval_factor_q80 + ' interval, not a price.';
  var wt = ig.with_token_recorded, pt = ig.pre_token, af = ig.above_floor_pre_token;
  var reasons = Object.keys(af.exclusion_reasons).map(function (k) { return esc(k) + ' x' + af.exclusion_reasons[k]; }).join(', ');
  $('integrity').innerHTML =
    '<b>Integrity — all ' + ig.total + ' protocols, counted once.</b> ' +
    wt.total + ' record a token (' + wt.fitted_as_comps + ' fitted as comps, ' + wt.market_cap_zero_or_negative + ' with a market cap of zero or less, ' + wt.token_recorded_no_usable_market_cap + ' with a token but no usable market cap). ' +
    pt.total + ' record no token: ' + pt.on_board_watchlist + ' on the board from the watchlist and ' + pt.on_board_early + ' more as early rows; ' + pt.above_floor_excluded_by_house_rule + ' above the floor excluded by the house rule, ' + pt.excluded_versioned + ' versioned names and ' + pt.excluded_cex + ' exchange records below the floor, ' + pt.rankable_below_board_cutoff + ' rankable but below the board\'s cut.' +
    '<div class="cols"><span><b>The 132 → 40 step:</b> ' + af.total + ' pre-token protocols sit above the $50M floor; the house rule keeps ' + af.kept_on_watchlist + ' and excludes ' + af.excluded + ' — ' + reasons + '.</span></div>';

  /* ---- the answer first: conclusion, top 10, the fit with its error drawn in ----- */
  var rdist = { FARM: 0, THIN: 0, SKIP: 0 };
  R.rows.forEach(function (r) { if (r.watchlist) rdist[r.robust.verdict]++; });
  var flipOf = function (r) { var b = r.farm.breakeven_share_pct; return b ? Math.round(100 * (R.farm_assumptions.benchmark_share * 100) / b) / 100 : null; };
  var top10 = R.rows.slice(0, 10);
  var loAll = Math.log10(Math.min.apply(null, R.rows.map(function (r) { return r.implied_low_usd; })));
  var hiAll = Math.log10(Math.max.apply(null, R.rows.map(function (r) { return r.implied_high_usd; })));
  var barFor = function (r) {
    var l = (Math.log10(r.implied_low_usd) - loAll) / (hiAll - loAll) * 100;
    var w = (Math.log10(r.implied_high_usd) - Math.log10(r.implied_low_usd)) / (hiAll - loAll) * 100;
    var p = (Math.log10(r.implied_value_usd) - loAll) / (hiAll - loAll) * 100;
    return '<span class="ibar"><span class="ifill" style="left:' + l.toFixed(1) + '%;width:' + w.toFixed(1) + '%"></span><span class="ipoint" style="left:' + p.toFixed(1) + '%"></span></span>';
  };
  $('verdict').innerHTML =
    '<h2 class="boardhead">The answer first</h2>' +
    '<p class="concl">Two verdicts, one rulebook. The first prices each row at the model\'s best guess; the second re-runs the identical calculation with the value and the launch chance both cut to their pessimistic ends — act on the first, trust the second. Of the ' + R.watchlist_size + ' watchlist protocols, <b>' + wdist.FARM + ' FARM</b> at the best guess; in the stress case <b>' + rdist.FARM + ' still FARM</b>, ' + rdist.THIN + ' THIN, ' + rdist.SKIP + ' SKIP. The curve underneath, in one sentence: ten times the TVL goes with about <b>' + Math.pow(10, mr.base.slope).toFixed(1) + ' times</b> the market value.</p>' +
    '<div class="tablescroll"><table><thead><tr><th>#</th><th>Protocol</th><th>Implied value, with its interval</th><th class="num">Launch p (Wilson 80%)</th><th>Verdict</th><th>Robust</th><th class="num">Flip point</th></tr></thead><tbody>' +
    top10.map(function (r) {
      return '<tr data-slug="' + esc(r.slug) + '"><td class="num">' + r.rank + '</td>' +
        '<td><span class="pname">' + esc(r.name) + '</span>' + (r.watchlist ? '<span class="wl">watchlist</span>' : '') + '</td>' +
        '<td class="barcell">' + barFor(r) + '<span class="range">' + fmtUsd(r.implied_low_usd) + ' – ' + fmtUsd(r.implied_high_usd) + '</span></td>' +
        '<td class="num">' + pct(r.launch.probability) + '<span class="range">' + pct(r.launch.p_low) + ' – ' + pct(r.launch.p_high) + '</span></td>' +
        '<td><span class="badge ' + r.farm.verdict + '">' + r.farm.verdict + '</span></td>' +
        '<td><span class="badge ' + r.robust.verdict + '">' + r.robust.verdict + '</span></td>' +
        '<td class="num">' + (flipOf(r) === null ? 'n/a' : flipOf(r) + 'x') + '</td></tr>';
    }).join('') + '</tbody></table></div>' +
    '<canvas id="fit" width="1120" height="420" class="fit" aria-label="Scatter: the 128 launched comps, the fitted curve with its q80 band, and the 200 candidates coloured by verdict"></canvas>' +
    '<p class="note">The fit, with its error drawn in: grey dots are the ' + mr.comps + ' launched protocols the curve was fitted on, the amber line is the fit and the band around it is the q80 interval every implied value carries; the coloured dots are the board\'s 200 candidates at their implied values, coloured by verdict. A candidate inside the band is a claim the model itself prices as uncertain — the interval is the honest part.</p>';
  Array.prototype.forEach.call($('verdict').querySelectorAll('tr[data-slug]'), function (tr) {
    tr.addEventListener('click', function () { openDetail(tr.getAttribute('data-slug')); });
  });
  (function drawFit() {
    var cv = $('fit'); if (!cv || !cv.getContext) return;
    var ctx = cv.getContext('2d'), W = cv.width, H = cv.height;
    var comps = R.snapshot.protocols.filter(function (p) { return p.mcap_usd > 0 && p.tvl_usd > 0; });
    var xs = [], ys = [];
    comps.forEach(function (p) { xs.push(Math.log10(p.tvl_usd)); ys.push(Math.log10(p.mcap_usd)); });
    R.rows.forEach(function (r) { xs.push(Math.log10(r.tvl_usd)); ys.push(Math.log10(r.implied_high_usd)); });
    var x0 = Math.floor(Math.min.apply(null, xs)), x1 = Math.ceil(Math.max.apply(null, xs));
    var y0 = Math.floor(Math.min.apply(null, ys)), y1 = Math.ceil(Math.max.apply(null, ys));
    var X = function (v) { return 50 + (v - x0) / (x1 - x0) * (W - 64); };
    var Y = function (v) { return H - 26 - (v - y0) / (y1 - y0) * (H - 38); };
    var lf = Math.log10(mr.final.interval_factor_q80), ic = mr.base.intercept, sl = mr.base.slope;
    ctx.fillStyle = 'rgba(240,180,41,.07)';
    ctx.beginPath();
    ctx.moveTo(X(x0), Y(ic + sl * x0 + lf)); ctx.lineTo(X(x1), Y(ic + sl * x1 + lf));
    ctx.lineTo(X(x1), Y(ic + sl * x1 - lf)); ctx.lineTo(X(x0), Y(ic + sl * x0 - lf)); ctx.fill();
    ctx.strokeStyle = '#f0b429'; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(X(x0), Y(ic + sl * x0)); ctx.lineTo(X(x1), Y(ic + sl * x1)); ctx.stroke();
    ctx.fillStyle = '#64748b';
    comps.forEach(function (p) { ctx.fillRect(X(Math.log10(p.tvl_usd)) - 1.5, Y(Math.log10(p.mcap_usd)) - 1.5, 3, 3); });
    var col = { FARM: '#34d399', THIN: '#fbbf24', SKIP: '#f87171' };
    R.rows.forEach(function (r) { ctx.fillStyle = col[r.farm.verdict]; ctx.beginPath(); ctx.arc(X(Math.log10(r.tvl_usd)), Y(Math.log10(r.implied_value_usd)), 3, 0, 7); ctx.fill(); });
    ctx.fillStyle = '#94a3b5'; ctx.font = '12px system-ui';
    ctx.fillText('log TVL →', 50, H - 8);
    ctx.fillText('log value ↑', 50, 22);
  })();

  /* ---- the board --------------------------------------------------------------- */
  var cats = {}, chains = {};
  R.rows.forEach(function (r) { if (r.category) cats[r.category] = 1; r.chains.forEach(function (c) { chains[c] = 1; }); });
  Object.keys(cats).sort().forEach(function (c) { var o = document.createElement('option'); o.textContent = c; $('fcat').appendChild(o); });
  Object.keys(chains).sort().forEach(function (c) { var o = document.createElement('option'); o.textContent = c; $('fchain').appendChild(o); });
  var sorters = {
    rank: function (a, b) { return a.rank - b.rank; },
    implied: function (a, b) { return b.implied_value_usd - a.implied_value_usd; },
    tvl: function (a, b) { return b.tvl_usd - a.tvl_usd; },
    prob: function (a, b) { return b.launch.probability - a.launch.probability; },
    ev: function (a, b) { return b.launch.expected_value_usd - a.launch.expected_value_usd; },
    robustev: function (a, b) { return b.robust.robust_expected_value_usd - a.robust.robust_expected_value_usd; },
    nethr: function (a, b) { return b.farm.net_usd_per_hour - a.farm.net_usd_per_hour; },
    age: function (a, b) { return (b.age_days === null ? -1 : b.age_days) - (a.age_days === null ? -1 : a.age_days); },
  };
  function state() {
    return { q: $('q').value.trim().toLowerCase(), cat: $('fcat').value, chain: $('fchain').value, verdict: $('fverdict').value, watch: $('fwatch').checked, sort: $('sort').value };
  }
  function saveHash() {
    var s = state(), p = new URLSearchParams();
    if (s.q) p.set('q', s.q);
    if (s.cat) p.set('cat', s.cat);
    if (s.chain) p.set('chain', s.chain);
    if (s.verdict) p.set('verdict', s.verdict);
    if (s.watch) p.set('watch', '1');
    if (s.sort !== 'rank') p.set('sort', s.sort);
    history.replaceState(null, '', p.toString() ? '#f=' + p.toString() : location.pathname + location.search);
  }
  function render() {
    var s = state();
    var rows = R.rows.filter(function (r) {
      if (s.q && r.name.toLowerCase().indexOf(s.q) < 0 && r.slug.indexOf(s.q) < 0) return false;
      if (s.cat && r.category !== s.cat) return false;
      if (s.chain && r.chains.indexOf(s.chain) < 0) return false;
      if (s.verdict && r.farm.verdict !== s.verdict) return false;
      if (s.watch && !r.watchlist) return false;
      return true;
    }).sort(sorters[s.sort] || sorters.rank);
    $('count').textContent = rows.length + ' of ' + R.rows.length + ' rows';
    $('rows').innerHTML = rows.map(function (r) {
      return '<tr data-slug="' + esc(r.slug) + '"><td class="num">' + r.rank + '</td>' +
        '<td><span class="pname">' + esc(r.name) + '</span>' + (r.watchlist ? '<span class="wl">watchlist</span>' : '') + '<span class="pslug" style="display:block">' + esc(r.slug) + '</span></td>' +
        '<td>' + esc(r.category || '—') + '</td>' +
        '<td class="num">' + fmtUsd(r.tvl_usd) + '</td>' +
        '<td class="num">' + fmtAge(r.age_days) + '</td>' +
        '<td class="num">' + fmtUsd(r.implied_value_usd) + '<span class="range">' + fmtUsd(r.implied_low_usd) + ' – ' + fmtUsd(r.implied_high_usd) + '</span></td>' +
        '<td class="num">' + pct(r.launch.probability) + '<span class="tier">' + esc(r.launch.tier) + ' sample, n=' + r.launch.basis_n + '</span></td>' +
        '<td class="num">' + fmtUsd(r.launch.expected_value_usd) + '</td>' +
        '<td><span class="badge ' + r.farm.verdict + '">' + r.farm.verdict + '</span></td>' +
        '<td><span class="badge ' + r.robust.verdict + '">' + r.robust.verdict + '</span></td>' +
        '<td class="num">$' + r.farm.net_usd_per_hour.toFixed(2) + '</td></tr>';
    }).join('');
    Array.prototype.forEach.call($('rows').querySelectorAll('tr'), function (tr) {
      tr.addEventListener('click', function () { openDetail(tr.getAttribute('data-slug')); });
    });
  }
  ['q', 'fcat', 'fchain', 'fverdict', 'fwatch', 'sort'].forEach(function (id) {
    $(id).addEventListener('input', function () { render(); saveHash(); });
    $(id).addEventListener('change', function () { render(); saveHash(); });
  });

  /* ---- detail view -------------------------------------------------------------- */
  function kv(label, value) { return '<tr><td>' + esc(label) + '</td><td class="num">' + esc(value) + '</td></tr>'; }
  function openDetail(slug) {
    var r = bySlug[slug];
    if (!r) return;
    var d = $('detail');
    var contrib = Object.keys(r.contributions).length
      ? Object.keys(r.contributions).map(function (k) { return kv('contribution: ' + k, (r.contributions[k] >= 0 ? '+' : '') + r.contributions[k] + ' log10'); }).join('')
      : '<tr><td>admitted factors</td><td class="num">none — the fitted value is the base curve</td></tr>';
    d.innerHTML =
      '<button class="close" id="dclose">Close</button>' +
      '<h2>' + esc(r.name) + (r.watchlist ? '<span class="wl">watchlist</span>' : '') + '</h2>' +
      '<div class="pslug">' + esc(r.slug) + ' · rank #' + r.rank + ' of ' + R.board_size + ' · ' + esc(r.category || 'uncategorised') + ' · chains: ' + esc(r.chains.join(', ') || 'none recorded') + '</div>' +
      '<div class="dgrid">' +
      '<div class="card"><h3>The record</h3><table>' +
      kv('TVL', fmtUsd(r.tvl_usd)) + kv('7-day TVL change', r.change_7d === null ? 'not recorded' : r.change_7d + '%') +
      kv('DefiLlama tracking since', r.listed_at || 'not recorded') + kv('Age', r.age_days === null ? 'unknown' : r.age_days + ' days (' + r.launch.band_label + ')') +
      kv('Token', 'none recorded in the snapshot') + '</table></div>' +
      '<div class="card"><h3>Implied value — model ' + esc(R.model_version) + '</h3><table>' +
      kv('base curve log10', r.base_log10) + kv('fitted log10', r.fitted_log10) + contrib +
      kv('implied value', fmtUsd(r.implied_value_usd)) +
      kv('interval (q80 x' + r.interval_factor + ')', fmtUsd(r.implied_low_usd) + ' – ' + fmtUsd(r.implied_high_usd)) + '</table>' +
      '<p class="reason">The interval is the model\'s own leave-one-out error, worn openly: half its blind predictions land within x' + mr.final.loo_median_error_factor + ' of the truth.</p></div>' +
      '<div class="card"><h3>Launch odds — ' + esc(r.launch.category) + ' x ' + esc(r.launch.band_label) + '</h3><table>' +
      kv('its own cell', r.launch.cell_launched + ' of ' + r.launch.cell_n + ' peers record a token (' + pct(r.launch.cell_rate) + ')') +
      kv('sample used', r.launch.tier + ' — ' + r.launch.basis_launched + ' of ' + r.launch.basis_n + ' (' + pct(r.launch.basis_rate) + ')') +
      kv('launch probability', pct(r.launch.probability)) +
      kv('Wilson 80% interval', pct(r.launch.p_low) + ' – ' + pct(r.launch.p_high)) +
      kv('expected value (p x implied)', fmtUsd(r.launch.expected_value_usd)) + '</table>' +
      '<p class="reason">' + (r.launch.tier === 'cell' ? 'The cell itself holds at least ' + lr.min_cell_n + ' protocols, so its own rate is used.' : 'The cell holds only ' + r.launch.cell_n + ' protocols — under the declared minimum of ' + lr.min_cell_n + ' — so the ' + r.launch.tier + ' rate stands in, and says so.') + '</p></div>' +
      '<div class="card"><h3>Farm verdict — <span class="badge ' + r.farm.verdict + '">' + r.farm.verdict + '</span></h3>' +
      '<p class="reason">' + esc(r.farm.reason) + '</p><table>' +
      kv('capital in the position', '$' + r.farm.capital_usd) + kv('hold', r.farm.hold_days + ' days (' + r.farm.weeks + ' weekly actions)') +
      kv('gas and fees', '$' + r.farm.cash_cost_usd.toFixed(2)) + kv('capital cost at 5%/yr', '$' + r.farm.capital_cost_usd.toFixed(2)) +
      kv('active time', r.farm.active_hours + ' hours') + kv('expected reward', '$' + r.farm.expected_reward_usd.toFixed(2)) +
      kv('net', '$' + r.farm.net_usd.toFixed(2) + ' — $' + r.farm.net_usd_per_hour.toFixed(2) + ' an hour') +
      kv('break-even share', r.farm.breakeven_share_pct === null ? 'n/a' : r.farm.breakeven_share_pct + '% of the launch value') + '</table></div>' +
      '<div class="card"><h3>Robust verdict — <span class="badge ' + r.robust.verdict + '">' + r.robust.verdict + '</span></h3>' +
      '<p class="reason">' + esc(r.robust.reason) + '</p><table>' +
      kv('robust expected value (Wilson-low p x interval-low value)', fmtUsd(r.robust.robust_expected_value_usd)) +
      kv('expected reward at the bounds', '$' + r.robust.expected_reward_usd.toFixed(2)) +
      kv('net at the bounds', '$' + r.robust.net_usd.toFixed(2) + ' — $' + r.robust.net_usd_per_hour.toFixed(2) + ' an hour') +
      kv('break-even share of the low value', r.robust.breakeven_share_pct === null ? 'n/a' : r.robust.breakeven_share_pct + '%') + '</table></div>' +
      '</div>' +
      '<div class="card" style="margin-top:14px"><h3>The farm plan</h3><ol class="steps">' +
      r.farm_steps.map(function (s) { return '<li>' + esc(s) + '</li>'; }).join('') + '</ol></div>';
    d.hidden = false;
    $('dclose').addEventListener('click', closeDetail);
    history.replaceState(null, '', '#detail=' + slug);
    d.scrollIntoView({ block: 'start' });
  }
  function closeDetail() {
    $('detail').hidden = true;
    history.replaceState(null, '', location.pathname + location.search);
    saveHash();
  }

  /* ---- the model section --------------------------------------------------------- */
  var f = mr.factors.map(function (v) {
    return '<tr><td>' + esc(v.factor) + '<span class="tier">' + esc(v.label) + '</span></td><td class="num">' + v.test_rows + '</td>' +
      '<td class="num">x' + v.base_loo_median_error_factor + ' → x' + v.factor_loo_median_error_factor + '</td><td class="num">' + v.loo_improvement_pct + '%</td>' +
      '<td class="num">x' + v.base_wf_median_error_factor + ' → x' + v.factor_wf_median_error_factor + '</td><td class="num">' + v.wf_improvement_pct + '%</td>' +
      '<td class="' + (v.admitted ? 'pass' : 'fail') + '">' + (v.admitted ? 'ADMITTED' : 'REJECTED') + '</td></tr>';
  }).join('');
  var bandRows = Object.keys(lr.bands).map(function (k) {
    var b = lr.bands[k];
    return '<tr><td>' + esc(b.label) + '</td><td class="num">' + b.n + '</td><td class="num">' + b.launched + '</td><td class="num">' + pct(b.rate) + '</td></tr>';
  }).join('');
  function vcounts(c) { return '<span class="vc FARM">' + c.FARM + ' FARM</span> · <span class="vc THIN">' + c.THIN + ' THIN</span> · <span class="vc SKIP">' + c.SKIP + ' SKIP</span>'; }
  var sensRows = R.farm_sensitivity.scenarios.map(function (s) {
    var skips = s.watchlist_skips.length ? s.watchlist_skips.map(function (sl) { return esc((bySlug[sl] || {}).name || sl); }).join(', ') : 'none — no watchlist row nets less than nothing';
    return '<tr><td>' + esc(s.label) + '</td><td>' + vcounts(s.watchlist) + '</td><td>' + vcounts(s.board) + '</td><td>' + skips + '</td></tr>';
  }).join('');
  $('model').innerHTML =
    '<h2>The model, and what it refused to use</h2>' +
    '<p>The base curve is fitted on the snapshot\'s own ' + mr.comps + ' token-bearing protocols: <b>log10(market cap) = ' + mr.base.intercept + ' + ' + mr.base.slope + ' x log10(TVL)</b>, R² ' + mr.base.r_squared + ' — a weak fit, stated plainly. Every candidate extra factor had to cut the median blind error by at least ' + mr.admission_bar_pct + '% under <b>both</b> leave-one-out and walk-forward tests. None did, so the shipped model is the base curve alone, and the ledger below is the evidence.</p>' +
    '<div class="tablescroll"><table><thead><tr><th>Factor</th><th class="num">Test rows</th><th class="num">LOO error, base → factor</th><th class="num">LOO gain</th><th class="num">Walk-forward, base → factor</th><th class="num">WF gain</th><th>Verdict</th></tr></thead><tbody>' + f + '</tbody></table></div>' +
    '<p>Final model scores: leave-one-out median error <b>x' + mr.final.loo_median_error_factor + '</b> (n=' + mr.final.loo.n + '), walk-forward <b>x' + mr.final.walk_forward.median_error_factor + '</b> (n=' + mr.final.walk_forward.n + '), conformal q80 interval <b>x' + mr.final.interval_factor_q80 + '</b>. Its weakest ground, named rather than hidden: <b>' + esc(mr.weakest) + '</b>.</p>' +
    '<h3 class="subhead">The yardstick — three naive rules, blind-tested on the same folds</h3>' +
    '<p>An error factor means nothing without something to beat. These rules use no fit at all; each was scored leave-one-out and walk-forward exactly as the model was. The model beats all three on both tests — narrowest against the rule that ignores TVL entirely, which is printed too, not hidden. A constant cannot rank anything, so the margin that matters for a board is the one over the two multiples.</p>' +
    '<div class="tablescroll"><table><thead><tr><th>Rule</th><th class="num">LOO median error</th><th class="num">Walk-forward median error</th></tr></thead><tbody>' +
    [['<b>This model</b> (log-log fit)', mr.final.loo_median_error_factor, mr.final.walk_forward.median_error_factor],
     ['Median market-cap-to-TVL multiple, all comps', mr.baselines.global_ratio.loo.median_error_factor, mr.baselines.global_ratio.walk_forward.median_error_factor],
     ['Each category at its own median multiple', mr.baselines.category_ratio.loo.median_error_factor, mr.baselines.category_ratio.walk_forward.median_error_factor],
     ['Median market cap for everything (TVL ignored)', mr.baselines.constant_mcap.loo.median_error_factor, mr.baselines.constant_mcap.walk_forward.median_error_factor]
    ].map(function (t) { return '<tr><td>' + t[0] + '</td><td class="num">x' + t[1] + '</td><td class="num">x' + t[2] + '</td></tr>'; }).join('') +
    '</tbody></table></div>' +
    '<p>The interval is calibrated, not just wide: carried at its printed x' + mr.calibration.interval_factor_q80 + ', it held the truth <b>' + mr.calibration.walk_forward_coverage_pct + '%</b> of the time on the walk-forward folds (n=' + mr.calibration.walk_forward_n + ') against its ' + mr.calibration.nominal_coverage_pct + '% nominal, and ' + mr.calibration.loo_coverage_pct + '% on the leave-one-out residuals it was derived from — slightly under-covering out of sample, stated rather than rounded up.</p>' +
    '<h2>Launch odds from peers</h2><p>' + esc(lr.method) + '</p>' +
    '<div class="tablescroll"><table><thead><tr><th>Age band (since DefiLlama tracking began)</th><th class="num">Protocols</th><th class="num">Record a token</th><th class="num">Rate</th></tr></thead><tbody>' + bandRows + '</tbody></table></div>' +
    '<ul class="caveats">' + lr.caveats.map(function (c) { return '<li>' + esc(c) + '</li>'; }).join('') + '</ul>' +
    '<h2>Farm economics</h2><p>One small wallet farms each row\'s own plan. If the protocol issues at the implied value, the wallet is assumed to receive the benchmark <b>' + esc(R.farm_assumptions.benchmark_share_label) + '</b>; against that stand the plan\'s gas, the locked capital charged at ' + (R.farm_assumptions.capital_apy * 100) + '% a year, and the plan\'s active minutes. <b>FARM</b> nets at least $' + R.farm_assumptions.farm_bar_usd_per_hour + ' an active hour, <b>THIN</b> nets something under it, <b>SKIP</b> nets less than nothing — and a verdict resting on the whole-snapshot rate is capped at THIN, because that sample is too broad to call FARM. On the watchlist: ' + wdist.FARM + ' FARM, ' + wdist.THIN + ' THIN, ' + wdist.SKIP + ' SKIP. Across all ' + R.board_size + ' rows: ' + adist.FARM + ' FARM, ' + adist.THIN + ' THIN, ' + adist.SKIP + ' SKIP. Every row also prints its break-even share, so a reader with a different benchmark can re-judge it in one division.</p>' +
    '<h3 class="subhead">Sensitivity — the same board under harsher benchmarks</h3><p>' + esc(R.farm_sensitivity.note) + '</p>' +
    '<div class="tablescroll"><table><thead><tr><th>Scenario</th><th>Watchlist (40)</th><th>All ' + R.board_size + ' rows</th><th>Watchlist rows under water</th></tr></thead><tbody>' + sensRows + '</tbody></table></div>' +
    '<h3 class="subhead">The robust verdict — the same calculation as a stress case</h3><p>' + esc(R.farm_sensitivity.robust.note) + '</p>' +
    '<p>Robust tallies — watchlist: ' + vcounts(R.farm_sensitivity.robust.watchlist) + '. All ' + R.board_size + ' rows: ' + vcounts(R.farm_sensitivity.robust.board) + '.</p>' +
    '<h3 class="subhead">Flip points — how far the reward share can fall</h3><p>' + esc(R.farm_sensitivity.flip_points.note) + '</p>' +
    '<p>By band (watchlist / all rows): ' + R.farm_sensitivity.flip_points.bands.map(function (b) { return esc(b.label) + ' — ' + b.watchlist + ' / ' + b.board; }).join('; ') + '.</p>';
  $('live').innerHTML = '<h2>Already trading — set aside, not ranked</h2><p class="liverow">' +
    R.live.map(function (p) { return esc(p.name) + ' (' + fmtUsd(p.mcap_usd) + ')'; }).join(' · ') +
    '</p><p class="note">The ' + R.live_size + ' largest token-bearing protocols by market cap. Their tokens exist, so the radar does not rank them; they are the ground truth the curve was fitted on, shown for scale.</p>';

  /* ---- deep links ---------------------------------------------------------------- */
  var h = location.hash;
  if (h.indexOf('#detail=') === 0) openDetail(decodeURIComponent(h.slice(8)));
  else if (h.indexOf('#f=') === 0) {
    var p = new URLSearchParams(h.slice(3));
    if (p.get('q')) $('q').value = p.get('q');
    if (p.get('cat')) $('fcat').value = p.get('cat');
    if (p.get('chain')) $('fchain').value = p.get('chain');
    if (p.get('verdict')) $('fverdict').value = p.get('verdict');
    if (p.get('watch')) $('fwatch').checked = true;
    if (p.get('sort')) $('sort').value = p.get('sort');
  }
  render();
})();
