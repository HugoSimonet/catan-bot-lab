"""Unattended runs for the next improvement rounds.

Start one in PowerShell, close everything else, and read the log in ``logs/``
afterwards. Finished steps are skipped, so running the same command again after
an interruption resumes where it stopped.

    python -m catanbot.overnight tune                # re-tune the look-ahead on the newest network (~5 h)
    python -m catanbot.overnight distill --round 1   # learn from the look-ahead (~6 h)
    python -m catanbot.overnight distill --round 2   # again, from round 1's network, on both rounds' games
    python -m catanbot.overnight final               # full evaluation of the final agent + website data (~3 h)
    python -m catanbot.overnight retune              # re-tune the look-ahead for the published network (~6-9 h)
    python -m catanbot.overnight opening             # tune the look-ahead's opening placements (~7-9 h)
    python -m catanbot.overnight opening --round 2   # again, from four turns ahead (~7 h)
    python -m catanbot.overnight value               # a separate value network for the look-ahead (~6.5 h)
    python -m catanbot.overnight phase3              # a bigger network, then PPO (two nights; run it twice)
    python -m catanbot.overnight search              # tree search + sequential halving vs the look-ahead (~7 h)
    python -m catanbot.overnight expert --round 1    # learn from the chosen search (~10 h); --round 2 repeats

Every run ends by measuring the new steps of ``configs/improvements.yaml`` on
the fresh evaluation games (``pipeline improvements``).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

from catanbot import pipeline
from catanbot import value as value_net
from catanbot.distill import generate, policy_shape, train

#: The network the next rounds start from.
BEST = "runs/phase2b/checkpoints/latest.pt"
#: The published agent: round 1 of learning from the look-ahead, played with the tuned look-ahead.
#: (Round 2 made the look-ahead search 86% of decisions and won less: 41.7% vs 43.1%.)
FINAL = "runs/distill_r1/checkpoints/latest.pt"
#: The fresh evaluation seeds of configs/improvements.yaml (look-ahead settings were tuned on others).
FINAL_SEED = 50_000_000
LOGS = Path("logs")


class _Tee:
    def __init__(self, *streams) -> None:
        self.streams = streams

    def write(self, s: str) -> int:
        for st in self.streams:
            st.write(s)
            st.flush()
        return len(s)

    def flush(self) -> None:
        for st in self.streams:
            st.flush()


def _log_to(name: str) -> None:
    LOGS.mkdir(exist_ok=True)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    f = open(LOGS / f"{name}.log", "a", encoding="utf-8")
    sys.stdout = _Tee(sys.__stdout__, f)
    sys.stderr = _Tee(sys.__stderr__, f)


def _stage(title: str) -> None:
    print(f"\n=== {datetime.now():%Y-%m-%d %H:%M} | {title}", flush=True)


def tune(games: int) -> None:
    _stage(f"tune the look-ahead on {BEST} ({games:,} games per variant)")
    pipeline.tune_lookahead(BEST, games)
    _stage("measure on the fresh evaluation games")
    pipeline.improvements()


#: Round 1's games again, but with soft targets (``distill.soft_target``): the value head learns the same,
#: the network stays about as decisive as phase 2b, so the look-ahead searches as often as before. Measured
#: next to round 1 (configs/improvements.yaml), it shows where round 1's gain with look-ahead came from.
SOFT_ABLATION = ("runs/distill_r1_soft", 0.1)


def distill(round_: int, games: int, hours: float) -> None:
    init = BEST if round_ == 1 else f"runs/distill_r{round_ - 1}/checkpoints/latest.pt"
    data, out = Path(f"data/distill/r{round_}"), Path(f"runs/distill_r{round_}")
    # Later rounds also learn from the earlier rounds' games (more game results for the value head).
    earlier = [d for i in range(1, round_) if (d := Path(f"data/distill/r{i}")).exists()]
    la = pipeline.lookahead_from_arg("tuned")
    _stage(f"round {round_}: play {games:,} games with look-ahead from {init} (at most {hours:g} h)")
    generate(init, data, games, la, hours=hours)
    if (out / "checkpoints" / "latest.pt").exists():
        _stage(f"round {round_}: {out} already trained")
    else:
        _stage(f"round {round_}: train {out} on {', '.join(str(d) for d in [*earlier, data])}")
        train(init, [*earlier, data], out)
    soft, tau = SOFT_ABLATION
    if round_ >= 2 and not (Path(soft) / "checkpoints" / "latest.pt").exists():
        _stage(f"ablation: retrain round 1 with soft targets (tau {tau}) -> {soft}")
        train(BEST, "data/distill/r1", soft, tau=tau)
    _stage("measure on the fresh evaluation games")
    pipeline.improvements()


def retune(games: int) -> None:
    _stage(f"re-tune the look-ahead for {FINAL} ({games:,} games per variant)")
    pipeline.tune_lookahead(FINAL, games, variants=pipeline.RETUNE_VARIANTS, base=pipeline.RETUNE_BASE,
                            path=pipeline.RETUNING)
    _stage("measure on the fresh evaluation games")
    pipeline.improvements()


def opening(games: int, round_: int = 1) -> None:
    _stage(f"tune the look-ahead's opening placements for {FINAL}, round {round_} ({games:,} games per variant)")
    variants, base, path = {1: (pipeline.OPENING_VARIANTS, pipeline.OPENING_BASE, pipeline.OPENING),
                            2: (pipeline.OPENING2_VARIANTS, pipeline.OPENING2_BASE, pipeline.OPENING2)}[round_]
    pipeline.tune_lookahead(FINAL, games, variants=variants, base=base, path=path)
    _stage("measure on the fresh evaluation games")
    pipeline.improvements()


#: Plan #2: a separate value network scores the look-ahead's imagined futures (``catanbot.value``). The
#: candidates learn from the same positions, recorded in games without look-ahead (about 25 GB for 3M games).
VALUE_DATA = Path("data/value")
VALUE_LABELS = {
    "value_ft": "Same size as the network's own, from its weights",
    "value_td": "Same, half the target from 20 turns later",
    "value_big": "Twice as wide and deep, from scratch",
}


def value(games: int, hours: float) -> None:
    _stage(f"play {games:,} games without look-ahead and record positions (at most {hours:g} h)")
    value_net.generate(FINAL, VALUE_DATA, games, hours=hours)
    runs = Path("runs")

    def trained(key: str) -> dict:
        return json.loads((runs / key / "value.json").read_text())

    def best(key: str) -> str:
        return (runs / key / "checkpoints" / "best.pt").as_posix()

    def run(key: str, label: str, **kw) -> None:
        if (runs / key / "value.json").exists():
            _stage(f"{runs / key} already trained")
            return
        _stage(f"train {runs / key}: {label}")
        value_net.train(VALUE_DATA, runs / key, compare=FINAL, **kw)

    run("value_ft", VALUE_LABELS["value_ft"], size="base", init=FINAL, lr=1e-4)
    # Targets partly from what value_ft predicts 20 turns later in the same game (TD-style).
    run("value_td", VALUE_LABELS["value_td"], size="base", init=FINAL, lr=1e-4, bootstrap=best("value_ft"))
    td_helped = trained("value_td")["best"]["value_mse"] < trained("value_ft")["best"]["value_mse"]
    labels = dict(VALUE_LABELS)
    if td_helped:
        labels["value_big"] += ", targets from 20 turns later"
    # The larger network gets the targets that worked best at the smaller size.
    run("value_big", labels["value_big"], size="big", lr=3e-4, bootstrap=best("value_td") if td_helped else None)
    _stage("choose the value network with the lowest error on the held-out games")
    pipeline.choose_value_net([(key, labels[key], runs / key) for key in labels])
    _stage("measure on the fresh evaluation games")
    pipeline.improvements()


#: Plan #4: the published network copied into a bigger one (``catanbot.grow``), then PPO (configs/phase3.yaml).
BIG = Path("runs/big")
PHASE3_CONFIG = "configs/phase3.yaml"


def phase3(hours: float, grow_steps: int) -> None:
    """Grow (once), then train phase 3 until ``hours`` have passed since the start of this run; a rerun
    carries on. Only a finished phase 3 is measured (configs/improvements.yaml points at its last update)."""
    from catanbot.grow import grow
    from catanbot.train import Trainer, load_config

    t0 = time.time()
    if not (BIG / "checkpoints" / "latest.pt").exists():
        _stage(f"copy {FINAL} into a bigger network ({grow_steps:,} steps) -> {BIG}")
        done = grow(FINAL, BIG, steps=grow_steps, hours=hours)
        if not done.get("finished"):
            _stage("time is up before the bigger network was finished; run again to continue")
            return
        _stage("measure the bigger network alone on the fresh evaluation games")
        pipeline.improvements()
    left = hours - (time.time() - t0) / 3600
    if left <= 0.1:
        _stage("no time left for phase 3 tonight; run again to continue")
        return
    cfg = load_config(PHASE3_CONFIG)
    _stage(f"phase 3: PPO from {cfg.init_from} for at most {left:.1f} h (to update {cfg.total_updates})")
    if not Trainer(cfg, resume=True).run(hours=left):
        _stage("phase 3 isn't finished; run the same command again to continue")
        return
    _stage("measure the finished phase 3 network on the fresh evaluation games (alone and with look-ahead)")
    pipeline.improvements()


def search(games: int, checkpoint: str = FINAL) -> None:
    """Plan #5: the tree search and sequential halving, each on top of the published settings, on the tuning
    games; the best (or a combination of the helpful ones) becomes `lookahead: tuned_search`."""
    base = pipeline.tuned_lookahead("tuned_value")
    if base is None:
        raise SystemExit("run `overnight value` first: the search starts from its settings")
    overrides = pipeline._load(pipeline.VALUE_NET)["chosen"]["overrides"]
    _stage(f"tune the search for {checkpoint} on top of {overrides} ({games:,} games per variant)")
    pipeline.tune_lookahead(checkpoint, games, variants=pipeline.SEARCH_VARIANTS, base=overrides,
                            path=pipeline.SEARCH)
    _stage("measure on the fresh evaluation games")
    pipeline.improvements()


#: Seeds of the games played to learn from the search (far from every other seed range).
EXPERT_SEED = 800_000_000


def expert(round_: int, games: int, hours: float) -> None:
    """Plan #5, repeated learning: the network plays with the chosen search (`tuned_search`) and learns to
    pick what the search picked (``catanbot.distill``); each round starts from the previous round's network.
    Unlike distillation round 2, a round learns from its own games only."""
    init = FINAL if round_ == 1 else f"runs/expert_r{round_ - 1}/checkpoints/latest.pt"
    if not Path(init).exists():
        raise SystemExit(f"{init} doesn't exist: run round {round_ - 1} first")
    data, out = Path(f"data/expert/r{round_}"), Path(f"runs/expert_r{round_}")
    la = pipeline.lookahead_from_arg("tuned_search")
    _stage(f"round {round_}: play {games:,} games with the search from {init} (at most {hours:g} h)")
    # Round 1 played from 850M; later rounds 1M apart (a round's games use far fewer seeds than that, and a
    # restarted generation jumps 10M), clear of the distillation games (900M and up).
    generate(init, data, games, la, hours=hours, seed=EXPERT_SEED + 50_000_000 + 1_000_000 * (round_ - 1))
    if (out / "checkpoints" / "latest.pt").exists():
        _stage(f"round {round_}: {out} already trained")
    else:
        _stage(f"round {round_}: train {out} on {data}")
        train(init, data, out)
    shape_path = out / "policy_shape.json"
    if not shape_path.exists():
        _stage(f"round {round_}: compare the networks' move probabilities with the search's held-out choices")
        shape = policy_shape({"before": init, "after": str(out / "checkpoints" / "latest.pt")}, data)
        for n in shape["nets"]:
            print({k: round(v, 4) if isinstance(v, float) else v for k, v in n.items()}, flush=True)
        shape_path.write_text(json.dumps(shape, indent=1))
    _stage("measure on the fresh evaluation games")
    pipeline.improvements()


def final(checkpoint: str, games: int, lookahead: str = "tuned") -> None:
    la = pipeline.lookahead_from_arg(lookahead)
    _stage(f"evaluate {checkpoint} with the {lookahead} look-ahead {la} on all ten tables")
    pipeline.evaluate_checkpoint(checkpoint, games, la, FINAL_SEED)
    _stage("play-style games")
    pipeline.style(checkpoint, max(2000, games // 5), la)
    _stage("replays and website data")
    pipeline.replays(checkpoint, la)
    pipeline.export()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tune")
    t.add_argument("--games", type=int, default=16_384)
    d = sub.add_parser("distill")
    d.add_argument("--round", type=int, default=1)
    d.add_argument("--games", type=int, default=200_000)
    d.add_argument("--hours", type=float, default=5.0, help="time limit for playing the games")
    f = sub.add_parser("final")
    f.add_argument("--checkpoint", default=FINAL)
    f.add_argument("--games", type=int, default=40_000)
    f.add_argument("--lookahead", default="tuned",
                   help="look-ahead settings: tuned, tuned_r1, tuned_open, tuned_open2, tuned_value or JSON")
    v = sub.add_parser("value")
    v.add_argument("--games", type=int, default=3_000_000)
    v.add_argument("--hours", type=float, default=2.0, help="time limit for playing the games")
    se = sub.add_parser("search")
    se.add_argument("--games", type=int, default=16_384)
    se.add_argument("--checkpoint", default=FINAL)
    ex = sub.add_parser("expert")
    ex.add_argument("--round", type=int, default=1)
    ex.add_argument("--games", type=int, default=60_000)
    ex.add_argument("--hours", type=float, default=6.0, help="time limit for playing the games")
    p3 = sub.add_parser("phase3")
    p3.add_argument("--hours", type=float, default=8.0,
                    help="time limit for growing + training tonight (measuring comes after)")
    p3.add_argument("--grow-steps", type=int, default=25_000)
    for name in ("retune", "opening"):
        sub.add_parser(name).add_argument("--games", type=int, default=16_384)
    sub.choices["opening"].add_argument("--round", type=int, default=1, choices=(1, 2))
    args = ap.parse_args()
    _log_to(f"overnight_{args.cmd}" + (f"_r{args.round}" if args.cmd in ("distill", "expert") or getattr(args, "round", 1) > 1
                                       else ""))
    t0 = time.time()
    try:
        if args.cmd == "tune":
            tune(args.games)
        elif args.cmd == "retune":
            retune(args.games)
        elif args.cmd == "opening":
            opening(args.games, args.round)
        elif args.cmd == "final":
            final(args.checkpoint, args.games, args.lookahead)
        elif args.cmd == "value":
            value(args.games, args.hours)
        elif args.cmd == "search":
            search(args.games, args.checkpoint)
        elif args.cmd == "expert":
            expert(args.round, args.games, args.hours)
        elif args.cmd == "phase3":
            phase3(args.hours, args.grow_steps)
        else:
            distill(args.round, args.games, args.hours)
    except BaseException:
        import traceback
        traceback.print_exc()
        _stage("FAILED")
        raise
    _stage(f"done in {(time.time() - t0) / 3600:.1f} h")


if __name__ == "__main__":
    main()
