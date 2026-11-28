# Token Launch Radar

[![make.fun · token-radar-01](https://make.fun/badge/token-radar-01.svg)](https://make.fun/bounty/token-radar-01?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)
[![rank](https://make.fun/badge/token-radar-01/draco-malfoy-ovo/token-launch-radar/rank.svg)](https://make.fun/bounty/token-radar-01/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)
[![reward](https://make.fun/badge/token-radar-01/draco-malfoy-ovo/token-launch-radar/reward.svg)](https://make.fun/bounty/token-radar-01?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)

A radar for protocols that have not issued a token yet. From one sealed DefiLlama snapshot (758 protocols, frozen 2026-11-14) it answers three questions for each of 200 pre-token protocols — the official 40-name watchlist plus the 160 largest early names below the floor:

1. **What would the token be worth?** A log-log comps curve fitted on the snapshot's own 128 token-bearing protocols: `log10(market cap) = 3.024673 + 0.522266 × log10(TVL)`. Five candidate extra factors (7-day growth, chain count, age, curvature, per-category curves) were each required to cut the median blind error by at least 2% under **both** leave-one-out and walk-forward tests. All five failed, so the shipped model is the base curve alone — with its errors printed, not hidden: leave-one-out median error **×3.3987**, conformal q80 interval **×11.4325**, weakest comps category **Lending (×7.26)**. Against naive yardsticks blind-tested on the same folds, the model beats all three: a single median market-cap-to-TVL multiple (×5.07), per-category median multiples (×4.52), and a constant median market cap that ignores TVL (×3.94). The interval is calibrated, not just wide: it held the truth 75% of the time on the walk-forward folds against its 80% nominal.
2. **Will it launch at all?** Peer launch rates by category × age band over all 758 protocols. A row uses its own cell when the cell holds at least 10 protocols, otherwise the category rate, otherwise the global rate (416/758 = 54.9%) — the tier and sample size are printed on every row, with a Wilson 80% interval. Small cells are never smoothed into looking solid. Expected value = probability × implied value.
3. **Is farming it worth your hours?** Each row's farm plan is priced for one small wallet: gas, locked capital charged at 5%/yr, and active minutes, against a declared benchmark reward of 0.01% of the launch value. Verdicts: **FARM** (net ≥ $10 per active hour), **THIN** (positive but under the bar, or resting on the too-broad global rate), **SKIP** (net negative). Every row prints its full calculation and its break-even share, so a different benchmark re-judges it in one division. Watchlist result: 31 FARM / 9 THIN / 0 SKIP. A sensitivity annex on the dashboard re-judges every row under harsher benchmarks — reward share halved, capital charge doubled, both: no watchlist verdict moves under any of them (the nine THINs are sample-quality caps, not economics), and the only rows that go under water are the board's two smallest. Each row also carries a **robust verdict**: the identical calculation re-run as a stress case, with the value at its interval low and the launch probability at its Wilson lower bound. There the board does say no — watchlist 15 FARM / 12 THIN / 13 SKIP, all 200 rows 30 / 73 / 97 — and a flip-point table shows how far the reward share could fall before each row goes under water (the closest watchlist row, Gami Labs, still needs a 4.55× fall).

**The dashboard proves itself.** `dashboard/` renders fully offline, and on load it refits the entire model in the browser from the sealed snapshot (the snapshot travels inside `data.js`) using `dashboard/model.js` — the same arithmetic as `lib/model.ts` — then compares every row against `board.json`: implied values, intervals, launch probabilities, expected values, both verdicts with their reasons, and farm steps — plus the baseline scores, the interval calibration and the sensitivity annex. A badge at the top reports the match count; any mismatch would be named on the page. The first screen leads with the answer: the two verdict tallies, a Top 10 table with interval bars, and the fitted curve drawn with its q80 band around the 128 comps and the 200 candidates. The integrity strip accounts for all 758 protocols exactly once, including the 132 → 40 watchlist step (132 pre-token protocols sit above the $50M floor; the house rule excludes 92 of them, reason by reason).

## Run it

```sh
mkdir -p out
MAKEFUN_OUTPUT_DIR=out node main.ts --input <path-to-snapshot.json>
```

Node 22.18+ runs the TypeScript directly. The run is deterministic: two runs over the same snapshot produce byte-identical `board.json`, `data.js`, `dashboard/` and `dossier.json`. Open `out/dashboard/index.html` to read the board.

## Layout

- `main.ts` — entry point: fits, tests, prices, writes the board.
- `lib/model.ts` — the model: comps fit, factor admission tests, launch layer, farm economics, integrity accounting.
- `dashboard/` — the page (`index.html`, `styles.css`, `app.js`) plus `model.js`, the browser port of the model used for the on-page self-check.
- `screenshots/` — the board, a protocol detail view, and a filtered view.
- `vendor/makefun-board.ts` — the kit's board writer, unmodified.
