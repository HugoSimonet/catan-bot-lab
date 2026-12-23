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

## 12. A bigger network (plan #4) and a tree search (plan #5)

Built after the value network was published. Phase 3 ran on two nights, the search on one and learning from
the search (`overnight expert`) on two (results below).

**A bigger network, then phase 3.** The network is small (384 wide, 3 blocks, 1.8M weights), and each phase
gained less than the last. `catanbot.grow` trains a network five times bigger (768 wide, 6 blocks, 96-wide
intersection embeddings, 3 message-passing rounds: 8.9M weights) to play like the published one. The published
network plays, and from halfway on the student plays while the teacher labels its positions. The student learns
from a replay buffer on the GPU (25,000 steps of 4,096 positions, about 2.3 h). Then PPO continues with the
phase-2b recipe (`configs/phase3.yaml`: 2,000 updates of about 16-20 s, three epochs per batch).

    python -m catanbot.overnight phase3          # night 1: grow + measure + PPO until --hours (default 8)
    python -m catanbot.overnight phase3          # night 2: carries on, then measures phase 3 alone and with look-ahead

Night 1 (8.0 h). Growing took 2.3 h. The bigger network agrees with the published one on 89.0% of held-out
positions (KL 0.125). Alone on the fresh games it wins 32.77% [32.31-33.23], against the published network's
32.47%: it plays the same, as intended. Phase 3 then ran 1,542 of its 2,000 updates in 5.7 h (13.3 s each, faster
than estimated). Saved updates were measured alone on the same fresh games the next day. These checks are not in
results/improvements.json:

| update | 0 (grown) | 250 | 750 | 1,000 | 1,250 | 1,500 |
|---|---|---|---|---|---|---|
| win rate | 32.77% | 30.15% | 30.47% | 30.30% | 32.36% | 32.40% |

PPO first cost about 2.5 points, then won them nearly all back. The policy's entropy fell from 0.41 to 0.21. A
sharper policy leaves the look-ahead fewer decisions to search. In a 128-game smoke test of the published
look-ahead, update 1,500 cost 1.12x the published network's time per game; the grown network cost 1.74x.

Night 2 (4.6 h): the last 458 updates (1.8 h), then the measurements on the 40,448 fresh games:

| network | alone | + published look-ahead (`tuned_value`) | decisions searched | moves changed | ms per game |
|---|---|---|---|---|---|
| distill_r1 (published) | 32.47% [32.02-32.93] | **49.41%** [48.92-49.90] | 64.0% | 14.0% | 217 |
| grown, before PPO (`big`) | 32.77% [32.31-33.23] | not measured | | | |
| phase 3, update 2,000 | **33.56%** [33.10-34.02] | 47.62% [47.14-48.11] | 45.1% | 9.9% | 248 |

Alone, phase 3 is the strongest network so far (+1.1 points over the published one; the confidence intervals
just separate). With the look-ahead it is 1.8 points worse, at every seat (49.4/50.1/46.9/44.1% against
51.7/50.8/50.1/45.0%). The look-ahead adds 14.1 points to it, against 16.9 to the published network.

Why: PPO made the policy sharper (entropy 0.41 to 0.19). The look-ahead only searches a decision when at least two
moves have probability 0.005 or more, so it searched 45% of the decisions instead of 64%, and changed 9.9% of the
moves instead of 14.0%. Where the sharper policy is confidently wrong, the look-ahead no longer gets a say. Each
game still costs more (248 against 217 ms), because every network call is five times bigger. The look-ahead's
settings and the value network were also tuned on distill_r1's games. This is the same lesson as section 8,
from the other side: the look-ahead gains most from a policy whose shortlist contains the moves it prefers, not
from a network that is stronger on its own.

Decision: distill_r1 stays the published network, and the tree search (`overnight search`) runs on it. Not tried:
re-tuning `min_prior` for phase 3 (e.g. 0.002 or 0.001, so it searches as often as distill_r1), on the tuning
games; each variant would take about 1.2 h, then about 3 h to confirm a winner on the fresh games.

**A tree search over the agent's own moves.** The look-ahead plays each candidate's imagined futures with the
network's favourite move at every later decision of the agent. `crates/catan-core/src/tree.rs` turns those
decisions into a search tree per decision. A node is what the agent can see: its observation and legal moves.
Moves are picked by PUCT from the network's probabilities and the scores found so far. Futures run in waves of 8
per candidate, with scores backed up between waves. A new node costs one network call, shared by every future
that reaches it. With no exploration it plays exactly the look-ahead's futures; that is tested in Rust and Python.
`halving: 1` adds sequential halving at the root: after the first 16 futures per candidate, the policy's
favourite and the better half of the others get 16 more. On 64-game smoke tests it cost 1.9x the published
look-ahead, and the tree search 3.6x (with waves of 4).

    python -m catanbot.overnight search          # published vs halving vs tree search (16,384 tuning games each), then fresh seeds
    python -m catanbot.overnight expert --round 1   # learn from the chosen search (60k games, at most 6 h, then training)
    python -m catanbot.overnight expert --round 2 --hours 5   # again, from round 1's network, on its own games only

Search night (7.8 h, distill_r1, 2026-12-19). On the tuning games (16,384 per variant, seed 10M), on top of the
published settings (`tuned_value`):

| variant | win rate | decisions searched | moves changed | ms per game | cost |
|---|---|---|---|---|---|
| published settings | 49.40% [48.63-50.16] | 63.8% | 14.0% | 233 | 1.00x |
| sequential halving (`halving: 1`) | **50.64%** [49.88-51.41] | 63.9% | 11.8% | 359 | 1.54x |
| tree search over its later moves (`tree: true`) | 49.33% [48.56-50.09] | 63.8% | 14.7% | 288 | 1.24x |

Halving was chosen (`tuned_search` = `tuned_value` + `halving: 1`); the tree search didn't help, so nothing was
combined. On the 40,448 fresh evaluation games (step `search`), halving wins **50.93%** [50.45-51.42] against the
published 49.41% [48.92-49.90] (+1.52 points, the confidence intervals separate; same seeds, so the difference
is even surer than that). Every seat gains (52.2/52.9/51.9/46.8% against 51.7/50.8/50.1/45.0%), avg VP 8.44
against 8.39, and each opponent wins a little less (Balanced 17.9% against 18.6%). It costs 342 ms per game
against 217 (1.58x), close to the 1.54x of the tuning games (the 64-game smoke test said 1.9x).

Why halving helps: it changes fewer moves (11.8% against 14.0%) and wins more. With 16 futures per candidate,
some overrides come from a candidate that drew lucky futures. Giving the policy's favourite and the better half
of the others 16 more futures removes many of those, while the real gains survive the second look.

Why the tree search doesn't: it plays the agent's later moves in the imagined futures by PUCT instead of the
network's favourite. It changed slightly more moves (14.7%) and won the same, with 174 tree nodes per search.
Probably two turns ahead the agent makes few later decisions and the network's favourite is usually right
there, so with 16 futures per candidate, exploring other later moves mostly adds noise to the comparison. The
tree might matter with a longer horizon or many more futures, but each costs time the halving spends better.

The ten-table evaluation (`overnight final --lookahead tuned_search`) is left until learning from the search
has run, so the final network is evaluated once.

**Learning from the search, round 1** (`overnight expert --round 1`, 10.0 h, 2026-12-20). The published network
played 60,000 games with `tuned_search` against the ten tables (seeds from 850M; 5.0 h, about 12,000 games per
hour). They gave 2,241,027 recorded decisions: every searched one (2,122,475) and 10% of the others. The search
looked at 64.1% of the decisions and changed 12.1% of the moves. Training is the distillation of section 8 (the
search's choice as the target where it searched, KL to the starting network elsewhere, three epochs, 6.8 min) on
this round's games only. The policy network's own value head improved on the held-out games (value MSE 0.338 to
0.329), but the search scores its futures with `runs/value_td`, so that head plays no part.

On the 40,448 fresh evaluation games:

| network | alone | + `tuned_search` | decisions searched | moves changed | ms per game |
|---|---|---|---|---|---|
| distill_r1 (published) | 32.47% [32.02-32.93] | 50.93% [50.45-51.42] | 64.0% | 11.9% | 342 |
| expert_r1 | 33.21% [32.75-33.67] | **55.17%** [54.69-55.66] | 74.2% | 14.4% | 429 |

With the search, +4.24 points: more than any change since the look-ahead itself (the value network gave +3.47,
section 8's round 1 +2.99), and far outside both intervals. Every seat gains (56.5/57.4/55.8/51.0% against 52.2/52.9/51.9/46.8%; seat 4, which places its first settlement
last, wins more than half its games for the first time), avg VP 8.60 against 8.44, and every opponent wins less:
Balanced 16.2% (17.9%), OWS 17.1% (18.2%), Road Builder 11.6% (13.0%). Alone the network gains 0.74 points (the
intervals overlap a little, but it's the same games). A game costs 1.25x as much, because more decisions are
searched.

What it learned, on the 44,378 held-out decisions of the round's games (`python -m catanbot.distill shape`, saved
in `runs/expert_r1/policy_shape.json`; `overnight expert` now runs it after training):

| on held-out decisions | distill_r1 (before) | expert_r1 (after) |
|---|---|---|
| favourite = the search's choice | 81.3% | 78.2% |
| ... where the search kept the old favourite | 100% | 94.9% |
| ... where the search changed it | 0% | 5.6% |
| probability of the search's choice | 0.694 | 0.660 |
| ... where the search changed the move | 0.117 | 0.169 |
| entropy | 0.44 | 0.57 |
| moves with probability ≥ 0.005 (`min_prior`) | 2.71 | 3.17 |

It did not learn to predict the search: its favourite matches the search's choice less often than before. Where
the search overrode the old favourite (18.7% of these decisions), the network can rarely tell in advance (5.6%),
so the training target spreads probability: the moves the search preferred go from 0.117 to 0.169 on average,
and the network keeps more moves above `min_prior`. The search then looks at more decisions (74% against 64%)
with more candidates, and finds more moves worth changing. This is the mechanism of section 8's round 1 (search
30% to 64%) and the reverse of phase 3 (sharper policy, 45%, weaker with the search). The extra probability goes
mostly to the moves the search likes (+45% on overridden moves, against +30% entropy). Whether that matters, or
any widening would do, is open: lowering `min_prior` on distill_r1 would tell (not tried).

**Round 2** (`overnight expert --round 2 --hours 5`, 10.9 h, 2026-12-21). It starts from expert_r1, plays with
the same search and trains on its own games only (distillation round 2 also trained on round 1's games and
overshot: searched 86%, worse with the look-ahead). The 5-hour limit stopped generation at 46,478 games (about
9,300 per hour; seeds from 851M): 1,925,819 recorded decisions, 1,860,531 of them searched. The search looked at
74.0% of the decisions and changed 14.6% of the moves. Training took 6.0 min (three epochs); held-out agreement
with the search 80.3% to 77.3%, value MSE 0.322 to 0.317.

On the 40,448 fresh evaluation games:

| network | alone | + `tuned_search` | decisions searched | moves changed | ms per game |
|---|---|---|---|---|---|
| distill_r1 (published) | 32.47% [32.02-32.93] | 50.93% [50.45-51.42] | 64.0% | 11.9% | 342 |
| expert_r1 | 33.21% [32.75-33.67] | 55.17% [54.69-55.66] | 74.2% | 14.4% | 429 |
| expert_r2 | **34.18%** [33.72-34.65] | **56.73%** [56.25-57.22] | 79.9% | 15.9% | 517 |

With the search, +1.56 points over round 1 (the intervals separate, narrowly; same seeds). Every seat gains
(57.5/58.8/57.6/53.0% against 56.5/57.4/55.8/51.0%), avg VP 8.66 against 8.60, and every opponent wins less:
Balanced 15.4% (16.2%), OWS 17.0% (17.1%), Road Builder 10.9% (11.6%). Alone it is now the strongest network
(+0.97 over round 1, +0.6 over phase 3's 33.56%). A game costs 1.21x round 1's.

The held-out decisions of round 2's games (37,948; the search examined 36,635 and overrode the network on 19.7%
of those) show the same mechanism as round 1:

| on held-out decisions | expert_r1 (before) | expert_r2 (after) |
|---|---|---|
| favourite = the search's choice | 80.3% | 77.3% |
| ... where the search kept the old favourite | 100% | 95.0% |
| ... where the search changed it | 0% | 5.2% |
| probability of the search's choice | 0.672 | 0.641 |
| ... where the search changed the move | 0.123 | 0.163 |
| entropy | 0.52 | 0.64 |
| moves with probability ≥ 0.005 (`min_prior`) | 3.08 | 3.57 |

The network widens again, and the search looks at more decisions (80% against 74%) and changes more moves. Unlike
distillation round 2 (86% searched, worse), wider still helps here. Probably the margin of 0.02 and the halving
keep a longer shortlist from turning into more lucky overrides; section 8's round 2 had neither.

Decision: stop the rounds at 2. The gain shrank from +4.24 to +1.56 points, and each round makes every game
about 20% slower (342, 429, 517 ms). A third round would take about 12 h and probably gain under a point, close
to the width of the interval. expert_r2 is the network for the final evaluation:

    python -m catanbot.overnight final --checkpoint runs/expert_r2/checkpoints/latest.pt --lookahead tuned_search

The checkpoint path must be written exactly like this (forward slashes), so the top table is reused from step
`expert_r2_search` (checked with `same_settings`). Nine tables of 4,096 games at about 2.4 times the time of
`tuned_value`'s final (2.7 h of tables, 35 min of play-style games), so expect about 8 h. `data/expert` (r1 7.1
GB, r2 6.1 GB) can go once the final network is published; ask first.

**Final evaluation** (`overnight final --checkpoint runs/expert_r2/checkpoints/latest.pt --lookahead tuned_search`,
7.7 h, 2026-12-22/23). The top table was reused from step `expert_r2_search`; the nine others took 6.3 h (4,096
games each, seed 50M), the play-style games 1.35 h. Against the published agent's ten tables (distill_r1 +
`tuned_value`, section 11):

| table | distill_r1 + `tuned_value` | expert_r2 + `tuned_search` | gain | Balanced in its seat |
|---|---|---|---|---|
| Balanced, OWS, Road Builder (40,448 games) | 49.41% | **56.73%** [56.25-57.22] | +7.32 | 28.91% |
| Balanced, OWS, Dev-Card Rush | 46.92% | **52.88%** [51.35-54.41] | +5.96 | 35.77% |
| Balanced, OWS, Port Master | 50.49% | **55.79%** [54.26-57.30] | +5.30 | 32.67% |
| Balanced, Road Builder, Dev-Card Rush | 48.46% | **55.76%** [54.24-57.28] | +7.30 | 30.35% |
| Balanced, Road Builder, Port Master | 56.08% | **65.50%** [64.03-66.94] | +9.42 | 33.98% |
| Balanced, Dev-Card Rush, Port Master | 49.85% | **56.81%** [55.29-58.32] | +6.96 | 34.73% |
| OWS, Road Builder, Dev-Card Rush | 46.36% | **54.37%** [52.84-55.89] | +8.01 | 33.62% |
| OWS, Road Builder, Port Master | 54.08% | **60.84%** [59.34-62.32] | +6.76 | 35.33% |
| OWS, Dev-Card Rush, Port Master | 54.61% | **60.01%** [58.50-61.50] | +5.40 | 44.47% |
| Road Builder, Dev-Card Rush, Port Master | 53.39% | **59.72%** [58.21-61.21] | +6.32 | 37.48% |
| **average** | 50.97% | **57.84%** | **+6.87** | 34.73% |

Every table gains 5.3 to 9.4 points, with the confidence intervals separated from the old result at all ten. It
wins more than half its games at every table (before: five), and beats Balanced in its seat everywhere, by 15.5
to 31.5 points. The nine tables measured here gain +6.8 on average, like the +7.3 of the top table that the
search settings were tuned against, so the gain is not specific to the top three. The search looked at 79-80%
of the decisions at every table and changed 15.9-16.6% of the moves (distill_r1: 64% and 14%).

Play style (8,192 games vs the top three; the same metrics as before): it opens on a harbour more often (19%
against 14%), takes Longest Road more (15% against 12%), ends with a few more settlements (1.64 against
1.46), builds its first city a turn later (31.5 against 30.5) and buys slightly fewer dev cards (6.7 against
6.9); ore and wheat in the opening 47% (49%), Largest Army 58% (57%). In its wins the 10 points come from
cities 5.0, VP cards 1.6, Largest Army 1.5, settlements 1.5 and Longest Road 0.5.

Published as the final agent: `finalStep()` picks step `expert_r2_search`; the website's header says eight
changes, and section 11 says the rounds stopped and gives the ten-table average.
