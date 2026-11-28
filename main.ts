// Token radar entry (Node 22, standard library only), model radar-4.
//
// Reads the sealed snapshot from /input/snapshot.json (or --input <file|dir>), fits the
// valuation model in lib/model.ts on the snapshot's own token-bearing protocols (candidate
// factors are admitted only if they pass both held-out tests), writes the ranked board to
// /output/board.json, writes the dashboard's data to /output/data.js (including the model
// report and the 758-protocol integrity accounting), copies dashboard/ and screenshots/ to
// /output, and writes /output/dossier.json last with the vendored make.fun library.
//
// Outside the grader's container, MAKEFUN_OUTPUT_DIR stands in for /output:
//   mkdir -p out && MAKEFUN_OUTPUT_DIR=out node main.ts --input <path-to-kit>/input/snapshot.json

import { copyFileSync, existsSync, mkdirSync, readFileSync, readdirSync, statSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { boardIssue, buildRadar, dataScript, parseSnapshot } from './lib/model.ts';
import { buildDossier } from './vendor/makefun-board.ts';

const here = fileURLToPath(new URL('.', import.meta.url));

/** The scorer's own caps (reference/gate.json): the text cap shapes the bytes, the rest refuse. */
const TEXT_MAX_BYTES = 65_536;
const SCREENSHOT_CAPS = { max: 4, max_bytes: 524_288 };
const IMAGE_NAME = /^[A-Za-z0-9_][A-Za-z0-9._-]{0,127}$/;

/** --name <value> out of the arguments, or the fallback. */
function arg(name: string, fallback: string): string {
  const at = process.argv.indexOf(`--${name}`);
  if (at >= 0 && at + 1 < process.argv.length) return process.argv[at + 1]!;
  const withEquals = process.argv.find((a) => a.startsWith(`--${name}=`));
  return withEquals === undefined ? fallback : withEquals.slice(name.length + 3);
}

const inputArg = arg('input', '/input');
const inputFile = inputArg.endsWith('.json') ? inputArg : join(inputArg, 'snapshot.json');
if (!existsSync(inputFile)) {
  process.stderr.write(`token radar: no snapshot at ${inputFile}: pass --input <snapshot.json|directory> or mount the sealed /input\n`);
  process.exit(2);
}
const out = arg('output', process.env.MAKEFUN_OUTPUT_DIR ?? '/output');

const snapshot = parseSnapshot(readFileSync(inputFile, 'utf8'));
const { board, radar } = buildRadar(snapshot);
const issue = boardIssue(board, snapshot);
if (issue !== null) {
  process.stderr.write(`token radar: the model wrote a board the gate refuses: ${issue}\n`);
  process.exit(1);
}

mkdirSync(out, { recursive: true });
writeFileSync(join(out, 'board.json'), `${JSON.stringify({ rows: board })}\n`);
writeFileSync(join(out, 'data.js'), dataScript(radar));

/** Copy one directory's regular files into `to`, skipping names that start with a dot. */
function copyFiles(from: string, to: string): string[] {
  if (!existsSync(from)) return [];
  mkdirSync(to, { recursive: true });
  const copied: string[] = [];
  for (const name of readdirSync(from)) {
    if (name.startsWith('.')) continue;
    const path = join(from, name);
    if (!statSync(path).isFile()) continue;
    copyFileSync(path, join(to, name));
    copied.push(name);
  }
  return copied;
}

copyFiles(join(here, 'dashboard'), join(out, 'dashboard'));
const shots = copyFiles(join(here, 'screenshots'), join(out, 'screenshots'));
if (shots.length < 3) {
  process.stderr.write(`token radar: screenshots/ holds ${shots.length} image${shots.length === 1 ? '' : 's'}: hand in 3, the board, a detail view and a filtered view\n`);
  process.exit(1);
}
for (const name of shots) {
  if (!IMAGE_NAME.test(name)) {
    process.stderr.write(`token radar: screenshots/${name}: a name is letters, digits and . _ -, 1 to 128 characters\n`);
    process.exit(1);
  }
}

// The dossier is written last: the scorer rebuilds it from this /output and compares bytes.
writeFileSync(join(out, 'dossier.json'), buildDossier(out, { text_max_bytes: TEXT_MAX_BYTES, screenshots: SCREENSHOT_CAPS, dashboard: { max_files: 400, max_bytes: 4_194_304 } }));

const report = radar.model_report;
const lr = radar.launch_report;
const watchRows = board.filter((r) => snapshot.watchlist.includes(r.slug));
const verdicts = { FARM: 0, THIN: 0, SKIP: 0 };
for (const r of watchRows) verdicts[r.farm.verdict] += 1;
const robustVerdicts = { FARM: 0, THIN: 0, SKIP: 0 };
for (const r of watchRows) robustVerdicts[r.robust.verdict] += 1;
process.stdout.write(
  `token radar: ${snapshot.protocols.length} protocols, ${snapshot.watchlist.length} on the watchlist, ${board.length} rows scored (${radar.early_size} early, ${radar.live_size} live set aside)\n` +
    `token radar: model ${report.version} on ${report.comps} comps: log10(mcap) = ${report.base.intercept} + ${report.base.slope} * log10(TVL), R^2 ${report.base.r_squared}; admitted factors: ${report.final.factors.join(', ') || 'none'}; final LOO median error x${report.final.loo_median_error_factor}, interval x${report.final.interval_factor_q80}\n` +
    `token radar: launch layer: ${lr.launched_total} of ${lr.population} protocols record a token (global rate ${lr.global.rate}); watchlist verdicts: ${verdicts.FARM} FARM, ${verdicts.THIN} THIN, ${verdicts.SKIP} SKIP\n` +
    `token radar: farm sensitivity (watchlist FARM/THIN/SKIP): ${radar.farm_sensitivity.scenarios.map((s) => `${s.id} ${s.watchlist.FARM}/${s.watchlist.THIN}/${s.watchlist.SKIP}`).join('; ')}\n` +
    `token radar: robust verdicts (stress case, watchlist FARM/THIN/SKIP): ${robustVerdicts.FARM}/${robustVerdicts.THIN}/${robustVerdicts.SKIP}; board: ${radar.farm_sensitivity.robust.board.FARM}/${radar.farm_sensitivity.robust.board.THIN}/${radar.farm_sensitivity.robust.board.SKIP}\n` +
    `token radar: baselines (LOO median error): global ratio x${report.baselines.global_ratio.loo.median_error_factor}, category ratio x${report.baselines.category_ratio.loo.median_error_factor}, constant cap x${report.baselines.constant_mcap.loo.median_error_factor}; interval calibration: walk-forward coverage ${report.calibration.walk_forward_coverage_pct}% of ${report.calibration.walk_forward_n} (nominal ${report.calibration.nominal_coverage_pct}%)\n` +
    `token radar: integrity: ${radar.integrity.check}\n` +
    `token radar: wrote ${join(out, 'board.json')}, ${join(out, 'data.js')}, ${join(out, 'dashboard')} and ${join(out, 'dossier.json')}\n`,
);
