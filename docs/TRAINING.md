# Training the agent on a Windows PC

How the published agent was trained (`configs/main.yaml`: 8,000 PPO updates, about 16 hours on a GTX 1660 Ti)
and how to reproduce it. Set up the Python environment first (see "Reproduce" in the README). Run every
command from the repository folder in PowerShell.

## 1. Before you start

- **Close memory-heavy apps** (browsers with many tabs, games). Training uses the GPU and all CPU cores.
- **Sleep:** set the PC to never sleep while plugged in (Settings → System → Power).
- **Windows Update:** pause updates for a day so an automatic restart can't interrupt the run.

## 2. Start training

A fresh run:

```powershell
.\.venv\Scripts\python.exe -m catanbot.train --config configs/main.yaml
```

To continue an interrupted run, and restart automatically (up to 5 times) if it crashes:

```powershell
$tries = 0; do { .\.venv\Scripts\python.exe -m catanbot.train --config configs/main.yaml --resume; $tries++ } while ($LASTEXITCODE -ne 0 -and $tries -lt 5)
```

One line prints per update, and every 50 updates an evaluation line appears:

```
upd  1201 | strategies | win 0.154 vp 6.46 turns 81 | ent 0.472 kl 0.0268 ev 0.53 | 6522 sps (1.5s+3.5s)
   eval: 512 games vs balanced/ows/road_builder: win 14.6% [11.8-17.9], avg VP 6.77
```

Leave the window open. To stop early, close the window: a checkpoint is saved every 25 updates
(`runs/main/checkpoints/`), and each one is a complete, usable agent.

## 3. How long it takes

About 4–5 s per update during the curriculum stages and longer once the self-play league starts (around
update 1,800), when frozen copies of the agent also have to be run. The whole run took about 16 hours on a
GTX 1660 Ti.

## 4. What to watch

- The **evaluation win rate against balanced/ows/road_builder** is the headline number. 25% is break-even
  at a four-player table; the agent beats the strategies if it's above 25% and the bracketed range doesn't
  include 25%. Each evaluation is only 512 games, so expect it to move by a few points between lines.
- Live charts: in a second terminal run `.\.venv\Scripts\tensorboard.exe --logdir runs\main\tb` and open
  http://localhost:6006.

## 5. If something goes wrong

| Problem | Fix |
|---|---|
| Window closed or PC restarted | Run the resume command again. At most ~25 updates are lost. |
| It crashed 5 times in a row and stopped | Read the last error in the window, close other apps and resume again. |
| `CUDA out of memory` | Close other GPU apps (games, video editing) and resume. |
| An error loading `latest.pt` | Restore the newest numbered checkpoint with the command below, then resume. |

```powershell
$newest = Get-ChildItem runs\main\checkpoints\update_*.pt | Sort-Object Name | Select-Object -Last 1
Copy-Item $newest.FullName runs\main\checkpoints\latest.pt -Force
```

## 6. Produce the results

The last checkpoint isn't always the strongest. Compare the evaluation lines (or the TensorBoard chart),
and if an earlier checkpoint was clearly better, pass `runs/main/checkpoints/update_XXXXX.pt` instead of
`latest.pt` below.

```powershell
# ~76,000 evaluation games, play-style analysis, replays, and the website data (web/data/summary.json)
.\.venv\Scripts\python.exe -m catanbot.pipeline agent --checkpoint runs/main/checkpoints/latest.pt --games 40000

# Re-run the training and agent notebooks
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace notebooks\03_training.ipynb notebooks\04_what_the_ai_learned.ipynb --ExecutePreprocessor.timeout=900

# Preview the website at http://localhost:3000
cd web
npm run dev
```

Every checkpoint is kept (~20 MB each, ~7 GB for the full run). Once you've picked the final agent, you can
delete the numbered ones:

```powershell
Get-ChildItem runs\main\checkpoints\update_*.pt | Remove-Item
```

## 7. Phase 2: focus on the strongest strategies

`configs/phase2.yaml` starts from the phase-1 agent's weights (`runs/main/checkpoints/latest.pt`) and
trains it for 3,000 more updates, mostly against the strategy bots it beats least (see the comments in the
config). It writes to `runs/phase2/` and leaves `runs/main/` untouched.

```powershell
$tries = 0; do { .\.venv\Scripts\python.exe -m catanbot.train --config configs/phase2.yaml --resume; $tries++ } while ($LASTEXITCODE -ne 0 -and $tries -lt 5)
```

The same command starts the run and resumes it: while `runs/phase2` has no checkpoint yet, it starts from
the phase-1 weights. Each update takes about 10 s (512 games x 128 decisions),
so the run takes 8 to 9 hours (the reference run: 8.0 hours, 197 million decisions). Evaluations (2,048 games each) come every 100 updates. Only every 250th
numbered checkpoint is kept, plus `latest.pt`.

Phase 2b (`configs/phase2b.yaml`) is the same recipe continued for another 3,000 updates from phase 2's
weights, with a lower learning rate; run it the same way with `configs/phase2b.yaml`.

When a phase has finished, measure each improvement on 40,000 games with fresh seeds. The steps (which
network, with or without look-ahead) are listed in `configs/improvements.yaml`; steps already measured with
the same settings are reused, and steps whose checkpoint doesn't exist yet are skipped:

```powershell
.\.venv\Scripts\python.exe -m catanbot.pipeline improvements
```

Then run the full evaluation of a network with look-ahead and rebuild the website data (`--lookahead tuned`
uses the settings from `pipeline tune`; the published agent's run is `overnight final`, section 8):

```powershell
.\.venv\Scripts\python.exe -m catanbot.pipeline agent --checkpoint runs/phase2b/checkpoints/latest.pt --games 40000 --lookahead tuned --seed 50000000
```

Look-ahead makes evaluation games much slower (about 0.1 s per game on a GTX 1660 Ti), so these
commands take a few hours. The first look-ahead settings were chosen with
`pipeline lookahead --checkpoint runs/main/checkpoints/latest.pt --games 8192`, on different seeds.

## 8. Overnight rounds: re-tuning the look-ahead, then learning from it

Each round is one command that runs unattended, logs to `logs/`, and skips the steps it already
finished, so after an interruption you just run it again. Close VS Code and other heavy programs first.

```powershell
# Re-tune the look-ahead on the phase-2b network (about 5 hours): tries more imagined futures, a wider
# shortlist, opening placements played to the end of setup, mixed or self-played stand-in opponents,
# and two turns ahead; combines the changes that help; then measures the result on the fresh games.
.\.venv\Scripts\python.exe -m catanbot.overnight tune

# Learn from the look-ahead (about 6 hours): play up to 200,000 games with the tuned look-ahead, train the
# network to make the look-ahead's choices itself, then measure it with and without look-ahead.
.\.venv\Scripts\python.exe -m catanbot.overnight distill --round 1

# The same again, starting from round 1's network and learning from both rounds' games (about 8 hours
# with a 4-hour limit on playing: round 1's network makes the look-ahead search twice as many decisions).
.\.venv\Scripts\python.exe -m catanbot.overnight distill --round 2 --hours 4
```

The games for each round are stored in `data/distill/r<round>/` (about 14 GB for 200,000 games,
gitignored). Keep them until the last round is trained: later rounds learn from every earlier round's games.

Round 1 mostly improved the value head (its error on held-out positions fell from 0.345 to 0.330), not the
network's own choices. Its network also became less sure of itself where the look-ahead often disagreed, so
the look-ahead searched 64% of decisions instead of 30%. To tell the two effects apart, round 2 also retrains
round 1 with soft targets (`distill train --tau 0.1`: each candidate's probability moves by how much better
it scored, so small, noisy differences barely count). That network keeps phase 2b's choices and learns the
same value head; it is measured as an ablation step in `configs/improvements.yaml`.

The ablation answered it: with soft targets the look-ahead won 39.9% (phase 2b: 40.1%), so the better value
head alone gained nothing, and round 1's gain came from the network suggesting the moves the look-ahead tends
to prefer. Round 2 pushed this too far: its look-ahead searched 86% of decisions and won 41.7%, less than
round 1's 43.1%, so round 1's network is the published agent. Its full evaluation (all ten tables, play
style, replays and the website data, about 3 hours):

```powershell
.\.venv\Scripts\python.exe -m catanbot.overnight final
```

## 9. Re-tuning the look-ahead for the published network

The look-ahead settings were tuned on the phase-2b network, which offered fewer plausible moves. `overnight
retune` starts from the current settings (two turns ahead) on round 1's network and tries one change at a time:
three turns ahead, switching moves only for a clear gain (`margin` 0.02, then 0.01 and 0.04), and a shorter
shortlist (`min_prior` 0.02). It combines the ones that help, saves everything to `results/lookahead_tuning_r1.json`, then measures the
chosen settings on the fresh games (the `distill_r1_retuned` step). That last step costs nothing if the current
settings stay.

It also runs a ceiling test: each seat's stand-in in the imagined futures is the bot really sitting there
(`opponent: "actual"`). A player wouldn't know that, so it is never chosen. It only shows how much guessing each
opponent's style from its moves could gain. Plan about 6 hours, or 9 if a new setting wins and is measured.

```powershell
.\.venv\Scripts\python.exe -m catanbot.overnight retune
# If it chose new settings: the full evaluation and website data with them
.\.venv\Scripts\python.exe -m catanbot.overnight final --lookahead tuned_r1
```

Result: switching only for a clear gain (`margin` 0.02) won on the tuning games (44.5% against 43.3%; 0.01 and 0.04
were close) and, on the fresh games, took the published agent from 43.1% to 45.1% at the same cost per game. Three
turns ahead and the shorter shortlist did not help, and the ceiling test gained only 0.6 points. The full evaluation
now averages 46.4% over the ten tables (44.7% before), ahead of Balanced in its seat at all ten.

The full evaluation saves each finished table to `results/evaluation_partial.json`: if the PC restarts (Windows
Update did, once), run the same command again and it carries on from the next table. Pausing Windows Update
before a long run avoids the restart altogether.

## 10. Opening placements

The look-ahead disagrees with the network most at the two opening settlements: on 128 test games it overrode a
third of them (a fifth of other moves), with the widest value gaps of any move. Yet it compared only two or three
spots there, because spots the network gives less than 0.5% are never tried. Placements are two decisions a game,
so they can get a much bigger search for little extra time. `overnight opening` starts from the published settings
(two turns ahead, `margin` 0.02; its result on the tuning games is reused) and tries, for the settlement
placements only:

- `open_wide`: the network's top 12 spots, however unlikely (`setup_k` 12, `setup_min_prior` 0)
- `open_wide_sims`: the same with 64 imagined futures per spot (`setup_sims` 64)
- `open_deep`: four turns ahead instead of two (`setup_turns` 4)

It combines the ones that help, saves everything to `results/lookahead_tuning_opening.json`, then measures the
chosen settings on the fresh games (the `distill_r1_opening` step; free if the current settings stay). Plan 7 to
9 hours.

```powershell
.\.venv\Scripts\python.exe -m catanbot.overnight opening
```

Result (6.0 h): the wider shortlists lost (43.5% with 12 spots, 44.0% with 64 futures each, against 44.5%). The
spots the network dismisses are rightly dismissed, and the best of twelve noisy scores is often just a lucky one.
Looking four turns ahead won (45.9%) and, on the fresh games, scored 45.6% (45.1-46.1%) against 45.1% for 12% more
time per game.

The second night starts from four turns ahead (its result is reused) and tries six and eight turns, and 64
imagined futures per spot (`results/lookahead_tuning_opening2.json`, step `distill_r1_opening2`):

```powershell
.\.venv\Scripts\python.exe -m catanbot.overnight opening --round 2
```

Result (5.9 h): six and eight turns added nothing (46.1% and 45.8%, against 45.9%), and 64 futures per spot won
(46.9%). On the fresh games it scored 45.9% (45.5-46.4%), so the two nights together add 0.9 points (45.1% to
45.9%, about 2.5 standard errors), for 235 ms per game instead of 189. Probably two turns after the opening is too
early for the value network to judge it, which points at a better value network as the next step. The full
evaluation with these settings, then the website data (about 3.5 hours):

```powershell
.\.venv\Scripts\python.exe -m catanbot.overnight final --lookahead tuned_open2
```

Result (3.5 h): ahead of Balanced in its seat at all ten tables, averaging 47.8% against 34.7% (46.4% before the
opening work). Eight tables gained 0.9 to 2.9 points, and two moved by less than a point, within their noise.

## 11. A separate value network

The look-ahead plays each candidate move a few turns forward and asks the network's value head how good the
position it reached is. That head shares its layers with the policy and was trained by PPO alongside it. On
positions from games against the strategy bots it barely tells good from bad early in the game. At the
opening placements it ranks a position the agent went on to win above one it lost 54% of the time (50% = a coin
flip), and its squared error is worse than always guessing the average win rate. That is probably why looking
further ahead helped the openings so much.

`overnight value` (`catanbot/value.py`) trains a separate network that only judges positions:

1. It plays 3 million games with the published network and no look-ahead (about 1.6 ms a game) against all ten
   tables of three strategy bots, playing a move sampled from its policy at a quarter of its decisions so the data
   also covers second-choice moves. From each game it keeps a quarter of the positions the look-ahead scores: the
   agent's first decision after the opponents have moved, and its opening settlements. That is about 15 million
   positions, stored one byte per feature in `data/value` (23 GB; delete it once you're done). Each position gets
   who won and every player's final points.
2. It trains three candidates, holding out 2% of the games:
   - `value_ft`: the policy's own encoder size, starting from its weights, with a larger head that predicts who
     wins (me, any of the three opponents, nobody) and, as a side task, every player's final points;
   - `value_td`: the same, but half of each target is what `value_ft` predicts for the same game's first recorded
     position at least 20 turns later (TD-style). The dice of those turns are known by then, so the target is less
     noisy, which matters most early in the game;
   - `value_big`: twice as wide and deep (9.5M weights instead of 2.1M), from scratch, with the targets that worked
     better at the smaller size.
3. It keeps the candidate with the lowest error on the held-out games (`results/value_net.json`), if it beats the
   old value head there, and plays it with the published settings on the fresh games (step `distill_r1_value`,
   `lookahead: tuned_value`). If no candidate beats the old head, the published result is reused.

On a test with 100,000 games, a separate network already did slightly better than the old head on held-out games
(squared error 0.320 against 0.328; at the opening placements it ranked winners above losers 57% of the time
against 54%), and the TD-style targets helped a little. Thirty times the data should help more. Plan about 6.5 hours:
1.3 h of games, 2.5 h of training, then 2.7 h on the fresh games.

```powershell
.\.venv\Scripts\python.exe -m catanbot.overnight value
```

Result (5.9 h: 1.3 h of games, 2.2 h of training, 2.4 h on the fresh games). With 150 times the data of the
test, every candidate beat the old head clearly, at every stage of the game. The stage columns give how often a
position from a game the agent won is rated above one from a game it lost (295,256 held-out positions):

| Scores the futures | Weights | Squared error | Openings | Turns 1-19 | Turns 20-59 | Turns 60+ |
|---|---|---|---|---|---|---|
| The network's own value head | shared | 0.3223 | 53% | 65% | 80% | 86% |
| `value_ft` | 2.1M | 0.2902 | 61% | 72% | 83% | 88% |
| **`value_td` (chosen)** | 2.1M | **0.2899** | 61% | 72% | 83% | 88% |
| `value_big` (TD targets) | 9.5M | 0.2948 | 62% | 72% | 82% | 88% |

The TD-style targets helped only a little, and the big network judged openings slightly better but the rest of
the game worse after the same four passes (it was still improving slowly). On the fresh games, scoring the futures
with `value_td` lifts the agent from 45.9% to 49.4% (48.9-49.9%), its largest gain since the second training
phase. Every seat improved, and a game takes 217 ms instead of 235 because the value network is cheaper to run
than the policy network. The full evaluation with these settings, then the website data (about 3.3 hours):

```powershell
.\.venv\Scripts\python.exe -m catanbot.overnight final --lookahead tuned_value
```

Result (3.3 h): ahead of Balanced in its seat at all ten tables, averaging 51.0% against 34.7% (47.8% before).
Every table gained, by 1.4 to 4.3 points (six of them with non-overlapping confidence intervals), and the agent
now wins more than half its games at five of the ten tables.
