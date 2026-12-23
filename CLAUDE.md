# Catan-Bot: notes for Claude Code sessions

A Rust Catan engine (`crates/catan-core`) with Python bindings (`crates/catan-py` → `catanbot._engine`), strategy
bots, a PPO/league agent and look-ahead search (`python/catanbot`), and a static Next.js site (`web/`, deployed by
Vercel from `main`: https://catan-bot-lab.vercel.app). Public repo: https://github.com/HugoSimonet/catan-bot-lab.
How training works and every past result: `docs/TRAINING.md` (sections 1-12). Results summary: `README.md`.

## Working rules (from the owner)

- Commit or push only when asked. Push with
  `git -c credential.helper= -c 'credential.https://github.com.helper=!gh auth git-credential' push`.
  Repo-local git email is the GitHub no-reply address; never put the owner's personal email anywhere.
- The owner runs long jobs (`python -m catanbot.overnight ...`) in their own PowerShell with VS Code/Claude Code
  closed, then says "done" / "it finished". Give them one command per night; remind them to pause Windows Update.
- Don't run look-ahead evaluations while they use the PC (16 GB RAM). Smoke tests of ~64-128 games are fine.
- `web/data` and `web/public/data` are gitignored but tracked: stage them with `git add -u`.
- Never edit files with PowerShell Get-Content/Set-Content (mangles UTF-8). Ask before deleting `data/` folders.
- Commit messages end with the Co-Authored-By line the harness asks for.

## Toolchain (Windows; not on PATH in tool shells)

- Python: `.venv/Scripts/python.exe` (3.14, torch cu128, GTX 1660 Ti 6 GB; fp32 — AMP is slower on this GPU).
- Rust: `$USERPROFILE/.cargo/bin`. Tests: `cargo test -p catan-core`, `cargo clippy --all-targets`, `cargo fmt --all`.
- Rebuild the extension **from the repo root** (running it in `crates/catan-py` installs a stray `catan-py`
  package): put uv's folder (`%LOCALAPPDATA%\Microsoft\WinGet\Packages\astral-sh.uv_Microsoft.Winget.Source_8wekyb3d8bbwe`)
  on PATH, set `VIRTUAL_ENV=.venv`, run `.venv/Scripts/maturin.exe develop --release --uv`. It fails while any
  Python process holds `python/catanbot/_engine.pyd`.
- Python tests: `.venv/Scripts/python.exe -m pytest tests -q` (set `PYTHONIOENCODING=utf-8`).
- Notebooks: `.venv/Scripts/python.exe -m nbconvert --to notebook --execute --inplace notebooks/<nb>`.
- Web: `cd web && npx tsc --noEmit && npx eslint app lib && npm run build`.

## Pipeline map

- `catanbot.pipeline`: `improvements` (steps in `configs/improvements.yaml`, measured on 40k fresh-seed games,
  reused when checkpoint + settings match), `tune_lookahead` (variants on 16,384 tuning games, `TUNED` names →
  `results/lookahead_tuning_*.json`), `evaluate_checkpoint` (ten tables), `style`, `replays`, `export` (→ `web/data`).
- `catanbot.lookahead.LookaheadConfig`: every search setting; named settings via `--lookahead tuned_value` etc.
  New fields must default to the old behaviour (`same_settings` treats missing fields as defaults).
- `catanbot.overnight`: one subcommand per night (`retune`, `opening`, `value`, `final`, `phase3`, `search`,
  `expert`); logs in `logs/`; every step resumes after an interruption.
- Website: `web/lib/data.ts` `finalStep()` matches the final evaluation's look-ahead settings via `LA_SETTINGS`
  (+ `LA_DEFAULTS` for results that predate a setting); notebook 04 cell 3 has the same `KEYS`/`DEFAULTS`. Add
  every new deciding setting to both (`tree*` and `halving` are in).

## State (2026-12-23)

Published 2026-12-23 (commit "Learn from a deeper search", with plans #4 and #5): network `runs/expert_r2` +
look-ahead `tuned_search` (`tuned_value` + `halving: 1`): 56.7% at the top table, **57.8% over ten tables** (was
51.0%; Balanced in its seat 34.7%), every table +5.3..+9.4 with separated CIs, > 50% at all ten. The previous
commit 4a1775c published distill_r1 + `tuned_value` (49.4% top table, 51.0% ten tables).

Plan #4 done, not kept (TRAINING.md section 12; website section 9):
`overnight phase3` grew distill_r1 into a 768/6/96/3 network (8.9M weights; `big` alone 32.77%) and ran 2,000 PPO
updates. `phase3` alone 33.56% (best network alone), but `phase3_value` (+ tuned_value) 47.62% < 49.41%: its sharper
policy (entropy 0.40 -> 0.20) leaves the look-ahead two candidates above min_prior 0.005 on 45% of decisions instead
of 64%. Not tried: re-tuning min_prior for phase 3. Export: `pipeline._phase3()` -> `summary.phase3` (slim copies
`results/training/grow_big.json`, `phase3_metrics.jsonl`, `phase3_start.json` = update-0 eval, measured once).

Plan #5 (TRAINING.md section 12; website sections 10 "A deeper search" and 11), on distill_r1:

1. Done 2026-12-19 (`overnight search`, 7.8 h). Tuning games: base 49.40%, `halving: 1` 50.64% (changed 11.8% vs
   14.0%, 1.54x time), `tree: true` 49.33% (1.24x) → `tuned_search` = tuned_value + halving 1. Fresh seeds, step
   `search`: 50.93% [50.45-51.42] vs 49.41% (CIs separate), every seat up, 342 vs 217 ms/game. Export adds
   `summary.lookahead_search`. The ten-table `final --lookahead tuned_search` (~5 h) is deferred until the expert
   rounds pick the network, so the website's final step is still `distill_r1_value` (header mentions the gain).
2. Done 2026-12-21 (`overnight expert --round 1`, 10.0 h): 60k games with tuned_search from distill_r1 (seeds 850M,
   5.0 h, 2.24M rows, 7.1 GB `data/expert/r1`), 3 epochs. Fresh seeds: `expert_r1` alone 33.21% (+0.74),
   `expert_r1_search` **55.17%** [54.69-55.66] vs 50.93% (+4.24), every seat up (seat 4 51.0%), searched 74% vs
   64%, changed 14.4% vs 11.9%, 429 vs 342 ms/game. Cause (`distill shape` → `runs/expert_r1/policy_shape.json`):
   the network didn't learn to predict the search (favourite = search's choice 81.3% → 78.2%) but got wider
   (entropy 0.44 → 0.57, moves ≥ min_prior 2.71 → 3.17, prob of overridden-to moves 0.117 → 0.169), so the search
   compares more. `overnight expert` now runs `policy_shape` after training; rounds ≥ 2 use seeds 850M + 1M·(N−1)
   (round 2 would have hit distillation's 900M). Export `summary.expert`; website section 11.
3. Done 2026-12-22 (`overnight expert --round 2 --hours 5`, 10.9 h): from expert_r1, 46,478 games (time limit,
   9.3k/h, seeds 851M, 1.93M rows, 6.1 GB `data/expert/r2`). Fresh seeds: `expert_r2` alone **34.18%** (best network
   alone), `expert_r2_search` **56.73%** [56.25-57.22] vs 55.17% (+1.56, CIs separate), every seat up
   (57.5/58.8/57.6/53.0), searched 80% vs 74%, changed 15.9%, 517 vs 429 ms/game. Same widening (shape on r2 data:
   agree 80.3 → 77.3%, entropy 0.52 → 0.64, candidates 3.08 → 3.57). Decision: stop the rounds (gain +4.24 → +1.56,
   +20% time per round). Website section 11 shows every round (shape table "Round N: before → after", a paragraph
   per later round, note "round N's network will be evaluated there next" until it is the final step).
4. Done 2026-12-23 (`overnight final --checkpoint runs/expert_r2/checkpoints/latest.pt --lookahead tuned_search`,
   7.7 h; top table reused): ten tables 50.97 → 57.84% (table-by-table in TRAINING.md section 12), style: opening
   harbour 14 → 19%, Longest Road 12 → 15%, first city turn 30.5 → 31.5, dev cards 6.9 → 6.7. Updated: improving
   page ("published network" in sections 5/8/9/11 now says section 5's network; section 10 note; section 11 adds
   the rounds-stopped and ten-table paragraphs; the cost bullet uses the final checkpoint's network-alone step),
   home + how-it-works text, opengraph png (56.7%), README (headline paragraph, bullets, What it learned, training
   list, reproduce), TRAINING.md result, notebook 04 wording + re-run. `data/expert` deleted 2026-12-23 (the
   `runs/expert_r*` checkpoints and `results/training/expert_r*.json` remain; re-running `overnight expert` would
   regenerate the games). No plan item is open.

After each night: read the log, report, update `docs/TRAINING.md`, README, the `/improving/` page (new section),
notebook 04, then commit when asked. `data/value` (23 GB) is kept for possible value-net retraining.
