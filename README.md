# Catan Bot Lab

**Can a self-taught AI beat the best Settlers of Catan strategies?**

**Live site: [catan-bot-lab.vercel.app](https://catan-bot-lab.vercel.app)**: results, charts and an
interactive replay viewer.

I turned the Catan community's best-known strategies into bots, simulated millions of games to measure
them, tuned them with parameter sweeps, and trained a neural network with reinforcement learning, a
curriculum and a self-play league. The network was never shown a strategy: it was rewarded for victory points
early on, and after that only for winning.

![Replay viewer: the learned agent (red) winning against the three strongest strategy bots](docs/replay.png)

| | |
|---|---|
| **Engine** | Rust, full 4-player base game (bank and harbour trades), **~43,000 random games/s** and **~9,700 strategy-bot games/s** on a 6-core desktop |
| **Strategies** | Ore-Wheat-Sheep, Road Builder, Dev-Card Rush, Port Master and Balanced, as one parameterised heuristic bot |
| **Simulation** | Seat rotation + common random numbers + Wilson confidence intervals; **2,000,000-game** headline tournament |
| **Learning** | PPO with action masking and a graph network over the board, per-seat GAE, curriculum then league with prioritised fictitious self-play, then focused second phases, fine-tuning on its own look-ahead's games (expert iteration, three rounds), and a separate value network trained on 3 million of its games (PyTorch, one GTX 1660 Ti) |
| **Look-ahead** | Decision-time search: each plausible move is played two turns ahead in imagined futures (hidden cards re-dealt, dice re-seeded) and scored by the value network, with a second batch of futures for close calls and a bigger search for the opening settlements; simulated in Rust |
| **Website** | Static Next.js site with an interactive replay viewer, deployed on Vercel ([live](https://catan-bot-lab.vercel.app), source in `web/`) |

## Results

<!-- RESULTS:START -->
### Which strategy wins? (2,000,000 games, tuned bots, random 4-of-5 tables, all seats rotated)

| Strategy | Win rate | 95% CI | Avg VP | How it wins |
|---|---|---|---|---|
| Balanced | **37.6%** | 37.6–37.7% | 7.95 | Longest Road in 53% of its wins |
| Ore-Wheat-Sheep | 28.7% | 28.6–28.7% | 7.50 | 2.5 cities per game, Largest Army in 68% of its wins |
| Road Builder | 22.9% | 22.9–23.0% | 7.38 | Longest Road in 96% of its wins |
| Dev-Card Rush | 20.3% | 20.2–20.3% | 6.99 | 7.8 dev cards per game, Largest Army in 94% of its wins |
| Port Master | 15.5% | 15.5–15.6% | 6.57 | most bank trades (9.1 per game) |

25% is break-even at a four-player table. Seat matters too: the first player wins 27.5% of games and the
fourth 22.2%, which is why every comparison here rotates seats.

### Small changes, big swings

Coordinate-ascent tuning (about 8 million games) with each strategy's resource preferences held fixed:

| Strategy | Hand-written | Tuned | What mattered |
|---|---|---|---|
| Balanced | 46.1% | 53.4% | stronger diversity and harbour bonuses, never discard |
| Ore-Wheat-Sheep | 21.7% | 37.7% | **expand**: settlement priority 0.75 → 1.41, fewer dev cards |
| Road Builder | 23.4% | 33.8% | more diversity, *less* Longest-Road obsession |
| Dev-Card Rush | 7.3% | 26.8% | buy fewer cards (priority 1.8 → 1.5), build cities and settlements |
| Port Master | 26.2% | 27.5% | its defining idea, specialisation, is a net loss (see sweep) |

(Win rates against a field of the four other hand-written strategies.)

### The learning agent

Three training phases on one GTX 1660 Ti, then fine-tuning on its own look-ahead's games, a separate value
network, and two more rounds of fine-tuning:
- 8,000 PPO updates: 262 million decisions over 2.6 million games, 16 hours;
- 3,000 updates focused on the strategy bots it was losing to (phase 2): 197 million decisions over 2.1 million
  games, 8 hours;
- 3,000 more of the same at a lower learning rate (phase 2b): 197 million decisions over 2.0 million games, 8 hours;
- fine-tuning on 200,000 games played with the look-ahead (4.3 hours to play them, 13 minutes to train);
- a separate value network for the look-ahead, trained on 14.8 million positions from 3 million games the agent
  played on its own (1.3 hours to play them, under an hour to train);
- two more rounds of fine-tuning on games played with a deeper look-ahead: 60,000 games, then 46,478 (5 hours
  each to play them, 7 and 6 minutes to train).

At play time it also looks ahead before uncertain moves. Each step below plays the same 40,448 games against
the three strongest tuned strategies, all seats rotated, on seeds no setting was ever tuned on:

| Agent (same 40,448 games) | Win rate | 95% CI |
|---|---|---|
| First run (8,000 updates) | 24.0% | 23.6–24.4% |
| First run + look-ahead | 31.4% | 30.9–31.8% |
| After phase 2 | 29.8% | 29.4–30.2% |
| Phase 2 + look-ahead | 36.1% | 35.6–36.6% |
| After phase 2b | 31.9% | 31.5–32.4% |
| Phase 2b + look-ahead | 37.9% | 37.5–38.4% |
| Phase 2b + re-tuned look-ahead (two turns ahead) | 40.1% | 39.6–40.5% |
| Learned from its look-ahead | 32.5% | 32.0–32.9% |
| Learned from its look-ahead + look-ahead | 43.1% | 42.6–43.5% |
| A second round of learning + look-ahead | 41.7% | 41.2–42.1% |
| Learned from its look-ahead + look-ahead re-tuned for it | 45.1% | 44.6–45.6% |
| + opening settlements scored four turns ahead | 45.6% | 45.1–46.1% |
| + 64 imagined futures per opening spot | 45.9% | 45.5–46.4% |
| **+ a separate value network** | **49.4%** | 48.9–49.9% |
| A 5x bigger copy of the network, then 2,000 more PPO updates | 33.6% | 33.1–34.0% |
| The bigger network + look-ahead | 47.6% | 47.1–48.1% |
| Back to the smaller network + more futures for close calls | 50.9% | 50.4–51.4% |
| Learned from that deeper search | 33.2% | 32.8–33.7% |
| Learned from that deeper search + the deeper search | 55.2% | 54.7–55.7% |
| A second round of learning from it | 34.2% | 33.7–34.6% |
| **A second round + the deeper search** | **56.7%** | 56.3–57.2% |
| *Balanced in the agent's seat* | *28.9%* | *28.5–29.4%* |

**It beats the best strategy at every table.** In the final agent's games against the top three, the bots win
15.4% (Balanced), 17.0% (Ore-Wheat-Sheep) and 10.9% (Road Builder). The tuned Balanced bot, put in the agent's
seat against the same opponents, wins 28.9%. Across all ten tables of three strategies, the final agent averages
57.8% against 34.7% for Balanced in its seat (the first agent averaged 26.0%). It is ahead at all ten tables
with non-overlapping confidence intervals, and wins more than half its games at every one of them (52.9% at the
hardest, 65.5% at the easiest).

**What made the difference** ([full story](https://catan-bot-lab.vercel.app/improving/)):

- **Who it practised against.** In the first run's league, half of the opponent seats went to copies of the
  agent, which it already beat about half the time. It finished ahead of Balanced in only 38% of its
  games, and of Road Builder in 42%. Phase 2 gave 75% of the seats to strategy bots, picked by prioritised
  fictitious self-play. Over its last 100 updates it finished ahead of Balanced in 46% of its training games and
  of Road Builder in 55%. Phase 2b, the same recipe at a lower learning rate, added another 2.1 points.
- **Look-ahead.** Before a decision with two or more plausible moves, each candidate is played forward in 16
  imagined futures and scored by the agent's own value network. It adds 6–8 points to every network. The first
  version scored moves at the agent's very next decision and gained almost nothing.
- **Re-tuning the look-ahead.** Six changes were tried on the phase-2b network, on separate tuning games. Only
  one helped clearly: imagining two rounds of opponents' turns instead of one (+2.7 points). More imagined
  futures, a wider shortlist, and the agent's own network or a mix of strategies as stand-in opponents did not.
- **Learning from the look-ahead.** The network was fine-tuned on 200,000 games played with the look-ahead, to
  pick its choices and predict each game's result. That added 3.0 points with look-ahead, but almost nothing on
  its own. It didn't learn the look-ahead's picks (it agreed with them on 57.6% of held-out decisions before and
  after). Instead it began to give weight to the moves the look-ahead tends to prefer, so the look-ahead
  searched 64% of decisions instead of 30%. A side test with soft targets learned the same value head but kept
  the old choices, and gained nothing (39.8%). A second round pushed the search to 86% of decisions and lost 1.4
  points, so round 1 was kept.
- **Re-tuning it again.** Round 1's network made the look-ahead override it on 28% of all decisions, mostly close
  calls that 16 imagined futures can't separate. Switching only when another move scores clearly better (by 0.02,
  about 1.5 points of winning chance) halves the overrides and adds 2.0 points (43.1% to 45.1%). Three turns ahead
  and a shorter shortlist did not help. A ceiling test that gave the look-ahead the real opponents as stand-ins,
  which a player can't know, gained only 0.6 points, so guessing opponents' styles isn't worth building.
- **The opening.** The look-ahead disagreed with the network most on the two opening settlements: two decisions a
  game, so they can afford a bigger search. Scoring each spot four turns after placing it instead of two, then
  with 64 imagined futures instead of 16, adds 0.9 points (45.1% to 45.9%) for 24% more time per game. Six or
  eight turns did no better, and a wider shortlist of spots lost: the best of twelve noisy scores is often just
  the luckiest.
- **A separate value network.** Every imagined future ends with a score from the value head the network learned
  alongside its moves. On held-out games that head could barely tell a winning start from a losing one: it rated
  an opening from a game the agent went on to win above one from a lost game only 53% of the time (50% is
  guessing). A separate network of the same size, started from the agent's weights and trained on 14.8 million
  positions, with half of each target taken from a first version's prediction 20 turns later, gets 61% and is
  better at every stage of the game. Scoring the futures with it adds 3.5 points (45.9% to 49.4%), and games are
  7% faster. A network with four times the weights, trained from scratch, did no better.
- **A bigger network (not kept).** Each training phase gained less than the last, so the network was copied into
  one five times bigger (8.9M weights), which then trained for 2,000 more PPO updates (7.5 hours). On its own it
  is the strongest network so far (33.6%, +1.1 points), but with the look-ahead it wins 47.6%, 1.8 points less.
  Training made its policy more certain, so the look-ahead found two plausible moves, and searched, on 45% of
  decisions instead of 64%: where it is confidently wrong, the look-ahead no longer gets a say. The smaller
  network was kept.
- **A deeper search.** Two ways to make the look-ahead search harder were tried on the tuning games. With
  sequential halving, after 16 imagined futures per candidate, the network's favourite and the better half of
  the others get 16 more. It changes fewer moves (11.8% of decisions instead of 14.0%), since many overrides
  came from a candidate that drew lucky futures, and adds 1.5 points on the evaluation games (49.4% to 50.9%)
  for 1.6 times the time per game. Searching the agent's own later moves inside the imagined futures (a tree
  search), instead of playing its network's favourite, did no better (49.3% against 49.4%). The published
  agent uses halving.
- **Learning from the deeper search.** The network played 60,000 games with that search and learned
  to pick the moves it picked, as in the first round of learning from the look-ahead. With the search it wins
  55.2% (+4.2 points over 50.9%, the biggest step since the look-ahead itself), and even its last seat wins more
  than half its games. Again it did not learn to predict the search (its favourite matches the search's choice
  78% of the time, against 81% before): it spread its probability over more moves, so the search examines 74% of
  decisions instead of 64% and finds more to change. A second round, from that network and on new games of its
  own, added 1.6 points (56.7%). It widened the network again, so the search examines 80% of decisions, and a
  game takes 517 ms instead of 429. The gains shrink and each round makes games about 20% slower, so the rounds
  stop there. With the deeper search, that network is the published agent: across the ten tables it averages
  57.8% against 51.0% before, 5.3 to 9.4 points more at every table.

**What it learned.** Nobody showed it a strategy. It settled on a hybrid of Ore-Wheat-Sheep and Dev-Card Rush:

- it opens heavier on ore and wheat than Balanced (47% of opening production vs 40%);
- it buys 6.7 dev cards a game (Dev-Card Rush 7.8, Balanced 1.7);
- it holds Largest Army at the end of 58% of its games;
- it builds its first city around turn 31, eleven turns before Balanced;
- it mostly ignores Longest Road (15% of games vs 29% for Balanced).

In the games it wins, its 10 points come on average from cities (5.0 VP), hidden VP cards (1.6), Largest Army
(1.5) and settlements (1.5).
<!-- RESULTS:END -->

Full charts: the [website](https://catan-bot-lab.vercel.app/results/) and the notebooks in [`notebooks/`](notebooks/).

## How it works

```
crates/catan-core   Rust: board topology, rules, bots, tournaments, observation encoding, vectorised RL env
crates/catan-cli    `catan-sim`: benchmarks, tournaments, replay export
crates/catan-py     PyO3 bindings -> python module catanbot._engine
python/catanbot     training (PPO + league), evaluation, sweeps, analysis pipeline
notebooks/          01 tournament · 02 tuning & sweeps · 03 training · 04 what the AI learned
web/                static Next.js site (replay viewer, results, write-up), deployable to Vercel
```

**Engine.** A game state is a fixed-size `Copy` struct with no heap allocation. Board, dice, dev deck and steals
each draw from their own seeded RNG stream, so a game is fully determined by its seed and its moves. That makes
replays exact and lets every variant in a comparison play the same boards and dice (common random numbers).
25 Rust tests cover the tricky rules (Longest Road breaking, discards, dev-card timing, the bank-shortage rule,
harbours) and re-check invariants after every action of 420 full games.

**Strategy bots.** One goal-driven heuristic: pick the most valuable build (city, settlement, road, dev card),
discounted by how far away it is; build it, trade toward it, spend spare cards, and stay safe from the robber.
Presets set about 15 weights. Bots only use public information plus their own hand.

**Learning agent.** It observes 1,652 features from its own seat's point of view (no hidden cards) and chooses
from 252 actions with a legality mask. The policy is a graph network: tiles, intersections and roads are
embedded by networks shared across the board, with message passing between neighbouring intersections, and
settlement/city/road/robber actions are scored per entity. On identical settings it learned about 3× faster
than a flat MLP. Forced moves are auto-played inside Rust. The Rust `VecEnv` advances bot
seats and dice in parallel and only returns to Python when a network has to decide. PPO links each seat's own
decisions into a trajectory for GAE. Training runs as a curriculum (random → weaker strategies → all tuned
strategies), then a league in which each opponent is a strategy bot, a frozen past copy of the agent, or the
agent itself. Opponents are drawn with prioritised fictitious self-play. A second phase (`configs/phase2.yaml`)
continues from the league's weights with most opponent seats given to the strategy bots it loses to, and phase 2b
(`configs/phase2b.yaml`) continues it at a lower learning rate. Then `python/catanbot/distill.py` fine-tunes
the network on games played with the look-ahead (expert iteration), and `python/catanbot/value.py` trains a
separate value network for the look-ahead on positions from millions of the agent's own games. It predicts who
wins and, as a side task, every player's final points. Two more rounds of `distill.py` (`overnight expert`)
then fine-tune the network on games played with the deeper look-ahead below.

**Look-ahead.** At decision time, each plausible move (up to six) is played forward in 16 imagined futures
(`crates/catan-core/src/search.rs`, `python/catanbot/lookahead.py`). Each future re-deals what the agent can't
see, so the search never peeks at real hidden cards or future dice, and every candidate gets the same futures.
The agent finishes its turn with its own policy, the opponents are played by the Balanced bot as a stand-in,
and the separate value network scores the position after two rounds of opponents' turns (re-tuned for the
phase-2b network; the first version stopped at the agent's next turn). The network's favourite and the better
half of the other candidates then get 16 more futures (sequential halving), and the look-ahead replaces the
network's move only when another one scores clearly better. The opening settlements get a bigger
search: four turns ahead, in 64 imagined futures. A first version that scored moves at the agent's very next
decision gained almost nothing; playing every candidate to the same point is what made it work.

## Reproduce

Requirements: Rust (stable), [uv](https://docs.astral.sh/uv/), Node 22; a CUDA GPU is optional.

```bash
# Python environment + engine bindings
uv venv --python 3.12
uv pip install torch --index-url https://download.pytorch.org/whl/cu128   # or /whl/cpu
uv pip install -e ".[dev]"          # builds the Rust extension with maturin
# (after editing Rust: maturin develop --release --uv)

# Tests
cargo test -p catan-core --release
pytest -q

# Simulate
cargo run --release -p catan-cli -- bench --bots ows,road_builder,dev_rush,balanced
cargo run --release -p catan-cli -- tournament --bots ows,road_builder,dev_rush,balanced --seeds 25000
python -m catanbot.sweep tune                      # tune the strategies (~15 min)
python -m catanbot.pipeline tournament --seeds 500000
python -m catanbot.pipeline sweeps

# Train (16 + 8 + 8 hours on a GTX 1660 Ti, resumable; step-by-step guide: docs/TRAINING.md)
python -m catanbot.train --config configs/main.yaml
python -m catanbot.train --config configs/phase2.yaml
python -m catanbot.train --config configs/phase2b.yaml
# Re-tune the look-ahead (~4 h), learn from it (~7 h), re-tune it for the new network (~6 h), then tune its
# opening placements (two rounds, ~6 h each), then train a separate value network (~6 h, 23 GB of positions),
# measuring each step on fresh seeds; logs in logs/
python -m catanbot.overnight tune
python -m catanbot.overnight distill --round 1
python -m catanbot.overnight retune
python -m catanbot.overnight opening
python -m catanbot.overnight opening --round 2
python -m catanbot.overnight value
python -m catanbot.pipeline improvements        # every step in configs/improvements.yaml (reuses results)
# A bigger network + phase 3 (two nights; it resumes; not kept: docs/TRAINING.md section 12)
python -m catanbot.overnight phase3
# A deeper search (halving kept, tree search not: docs/TRAINING.md section 12), then learning from it
python -m catanbot.overnight search
python -m catanbot.overnight expert --round 1
python -m catanbot.overnight expert --round 2 --hours 5
# Final agent: ten tables, play style, replays and the website data (~8 h)
python -m catanbot.overnight final --checkpoint runs/expert_r2/checkpoints/latest.pt --lookahead tuned_search

# Website data + site
python -m catanbot.pipeline export
cd web && npm install && npm run dev
```

Custom bots are JSON specs: `python -c "import catanbot; print(dict(catanbot.presets())['ows'])"`, then edit and pass
the JSON (or a `.json` file path) anywhere a bot name is accepted.

## Limitations

- No player-to-player trading, which is a large part of human Catan.
- The strategy bots are my implementations of community strategies, tuned in simulation; strong human players
  would play each strategy better.
- Four-player Catan isn't two-sided zero-sum, so results are reported against specific, named lineups.

Not affiliated with or endorsed by the publishers of CATAN®. No official artwork is used.
