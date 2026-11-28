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
