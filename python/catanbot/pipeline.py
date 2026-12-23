"""Analysis pipeline: produces everything the notebooks and the website show.

    python -m catanbot.pipeline bench
    python -m catanbot.pipeline tournament --seeds 250000
    python -m catanbot.pipeline sweeps
    python -m catanbot.pipeline evaluate --checkpoint runs/main/checkpoints/latest.pt --games 40000
    python -m catanbot.pipeline style --checkpoint runs/main/checkpoints/latest.pt
    python -m catanbot.pipeline replays [--checkpoint ...]
    python -m catanbot.pipeline improvements [--spec configs/improvements.yaml]
    python -m catanbot.pipeline lookahead --checkpoint runs/main/checkpoints/latest.pt --games 8192
    python -m catanbot.pipeline tune --checkpoint runs/phase2b/checkpoints/latest.pt --games 16384
    python -m catanbot.pipeline export

Add ``--lookahead`` (optionally ``tuned`` or JSON overrides, e.g. ``--lookahead '{"sims": 32}'``)
to evaluate/style/replays/agent to play the agent with decision-time look-ahead.

Outputs go to ``results/`` (small JSON summaries; raw per-game data in
``results/raw/``, gitignored) and to ``web/`` (``web/data/summary.json`` and
``web/public/data/replays/``).
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl
import torch
import yaml

from catanbot import play_replay
from catanbot.env import CatanVecEnv, policy_code
from catanbot.evaluate import evaluate, wilson
from catanbot.lookahead import Lookahead, LookaheadConfig
from catanbot.model import load_policy
from catanbot.sweep import get_param, sweep_one
from catanbot.tournament import (
    STRATEGIES,
    openskill_ratings,
    pool,
    preset_spec,
    resource_mix,
    rotated,
    seat_advantage,
    summarize,
)

RESULTS = Path("results")
RAW = RESULTS / "raw"
WEB_DATA = Path("web/data")
WEB_REPLAYS = Path("web/public/data/replays")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NAMES = {"balanced": "Balanced", "ows": "Ore-Wheat-Sheep", "road_builder": "Road Builder",
         "dev_rush": "Dev-Card Rush", "port_master": "Port Master", "greedy": "Greedy",
         "random": "Random", "learned": "Learned agent"}


def _dump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=float)
    print(f"wrote {path}")


def _load(path: Path, default=None):
    if not path.exists():
        return default
    with open(path) as f:
        return json.load(f)


# ----------------------------------------------------------------------
def bench() -> dict:
    t = time.time()
    rotated(["random"] * 4, 25_000)
    random_gps = 100_000 / (time.time() - t)
    t = time.time()
    rotated(["balanced", "ows", "road_builder", "dev_rush"], 10_000)
    bot_gps = 40_000 / (time.time() - t)
    out = {"random_games_per_sec": random_gps, "bot_games_per_sec": bot_gps, "threads": os.cpu_count(),
           "games": 140_000}
    print(f"random: {random_gps:,.0f} games/s   strategy bots: {bot_gps:,.0f} games/s")
    _dump(RESULTS / "bench.json", out)
    return out


def tournament(seeds: int, base_seed: int = 2024) -> dict:
    """Random 4-of-5 tables of the strategy bots, every table in all 4 rotations."""
    t = time.time()
    df = pool(STRATEGIES, seeds, base_seed=base_seed, distinct=True)
    secs = time.time() - t
    games = df["game_id"].n_unique()
    print(f"{games:,} games in {secs:.0f}s")
    RAW.mkdir(parents=True, exist_ok=True)
    df.write_parquet(RAW / "tournament.parquet")
    summ = summarize(df)
    print(summ.select(["bot", "win_rate", "ci_low", "ci_high", "avg_vp", "cities", "dev_bought"]))
    ratings = openskill_ratings(df, max_games=40_000)
    out = {
        "games": games,
        "seconds": secs,
        "bots": summ.to_dicts(),
        "seat_win_rate": seat_advantage(df)["win_rate"].to_list(),
        "ratings": ratings.to_dicts(),
        "resource_mix": resource_mix(df).sort("bot").to_dicts(),
    }
    _dump(RESULTS / "tournament.json", out)
    return out


SWEEPS = [
    ("ows", "priority_city", "Ore-Wheat-Sheep: how hard to rush cities"),
    ("ows", "resource_weights.4", "Ore-Wheat-Sheep: how much to value ore"),
    ("road_builder", "longest_road_weight", "Road Builder: chasing Longest Road"),
    ("road_builder", "priority_settlement", "Road Builder: settlement priority"),
    ("dev_rush", "priority_dev", "Dev-Card Rush: how many dev cards to buy"),
    ("dev_rush", "knight_aggression", "Dev-Card Rush: when to play knights"),
    ("port_master", "port_specific_weight", "Port Master: value of 2:1 harbours"),
    ("port_master", "specialization_weight", "Port Master: concentrating on one resource"),
    ("balanced", "diversity_weight", "Balanced: resource diversity bonus"),
    ("balanced", "robber_leader_weight", "Balanced: aiming the robber at the leader"),
    ("balanced", "trade_aggression", "Balanced: bank-trade aggression"),
    ("balanced", "discard_avoidance", "Balanced: avoiding 7-card discards"),
]
UNIT_PARAMS = {"trade_aggression": [0.0, 0.34, 0.67, 1.0],
               "discard_avoidance": [0.0, 0.25, 0.5, 0.75, 1.0]}


def sweeps(seeds: int = 4000) -> list[dict]:
    out = []
    for preset, param, label in SWEEPS:
        spec = preset_spec(preset)
        default = float(get_param(spec, param))
        if param in UNIT_PARAMS:
            values = UNIT_PARAMS[param]
        elif default == 0:
            values = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0]
        else:
            values = sorted({round(default * m, 3) for m in (0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 2)})
        print(f"{label} (default {default})")
        field = [s for s in STRATEGIES if s != preset]
        df = sweep_one(spec, param, values, field, seeds)
        out.append({"preset": preset, "param": param, "label": label, "default": default,
                    "games": int(df["games"].sum()),
                    "points": df.select(["value", "win_rate", "ci_low", "ci_high"]).to_dicts()})
    _dump(RESULTS / "sweeps.json", out)
    return out


def _top3() -> list[str]:
    t = _load(RESULTS / "tournament.json")
    if not t:
        return ["balanced", "ows", "road_builder"]
    return [b["bot"] for b in t["bots"]][:3]


#: Seeds of the evaluation games. The look-ahead settings were chosen on games from
#: EVAL_SEED (`pipeline lookahead`); the improvement results use FRESH_SEED, games
#: those settings were never tuned on.
EVAL_SEED = 10_000_000
FRESH_SEED = 50_000_000


def _baseline(bot: str, table: list[str], games: int, seed: int = EVAL_SEED) -> dict:
    """``bot`` in the agent's seat against ``table``: the same opponents and seed count."""
    df = rotated([bot] + table, games // 4, base_seed=seed)
    # The baseline is lineup position 0. Game k is played in rotation k % 4,
    # which puts lineup position 0 in seat (4 - rotation) % 4. (Matching by
    # name would be ambiguous: the baseline bot can also sit at the table.)
    rot = df["game_id"] % 4
    base_rows = df.filter(df["seat"] == (4 - rot) % 4)
    bw, bn = int(base_rows["won"].sum()), base_rows.height
    lo, hi = wilson(bw, bn)
    return {"bot": bot, "win_rate": bw / bn, "ci_low": lo, "ci_high": hi, "games": bn}


def same_settings(stored: dict, checkpoint: str, games: int, seed: int, la: LookaheadConfig | None) -> bool:
    """Whether a stored result was produced with these settings.

    Look-ahead options added after a result was stored count as matching when
    they still have their default value, which reproduces the old behaviour.
    """
    if (stored.get("checkpoint"), stored.get("requested_games"), stored.get("seed")) != (checkpoint, games, seed):
        return False
    old = stored.get("config")
    if la is None or old is None:
        return la is None and old is None
    default = asdict(LookaheadConfig())
    return all(old.get(k, default[k]) == v for k, v in asdict(la).items())


def improvements(spec_path: str = "configs/improvements.yaml") -> dict:
    """Each improvement step in ``spec_path`` on the same top-3 table and the same seeds."""
    spec = yaml.safe_load(Path(spec_path).read_text())
    games, seed = spec["games"], spec["seed"]
    top = _top3()
    prev = {st["key"]: st for st in (_load(RESULTS / "improvements.json") or {}).get("steps", [])}
    steps = []
    for st in spec["steps"]:
        key, label, ckpt = st["key"], st["label"], st["checkpoint"]
        if not Path(ckpt).exists():
            print(f"{label:34s} skipped: {ckpt} doesn't exist yet")
            continue
        if isinstance(st.get("lookahead"), str):
            la = tuned_lookahead(st["lookahead"])
            if la is None:
                print(f"{label:34s} skipped: no {st['lookahead']} look-ahead settings yet")
                continue
        else:
            la = LookaheadConfig(**st["lookahead"]) if "lookahead" in st else None
        old = prev.get(key)
        if not (old and same_settings(old, ckpt, games, seed, la)):
            # Another step may have measured exactly this (e.g. tuning kept the defaults).
            old = next((s for s in [*steps, *prev.values()] if same_settings(s, ckpt, games, seed, la)), None)
        if old:
            print(f"{label:34s} reused: {100 * old['win_rate']:.2f}%")
            steps.append({**old, "key": key, "label": label, "ablation": bool(st.get("ablation"))})
            continue
        net = load_policy(ckpt, DEVICE)
        r = evaluate(net, top, games=games, num_envs=512, device=DEVICE, lookahead=la, seed=seed)
        print(f"{label:34s} {r.line()} ({r.seconds:.0f}s)")
        steps.append({"key": key, "label": label, "ablation": bool(st.get("ablation")), "checkpoint": ckpt,
                      "requested_games": games, "seed": seed,
                      "config": asdict(la) if la else None, "games": r.games,
                      "win_rate": r.win_rate, "ci_low": r.ci_low, "ci_high": r.ci_high, "avg_vp": r.avg_vp,
                      "opponent_win_rate": r.opponent_win_rate, "seat_win_rate": r.seat_win_rate,
                      "seconds": r.seconds, "lookahead": r.lookahead})
        # Save after every step, so an interrupted run keeps what it measured.
        _dump(RESULTS / "improvements.json", {**(_load(RESULTS / "improvements.json") or {}), "table": top,
                                              "steps": steps + [s for k, s in prev.items()
                                                                if k not in {x["key"] for x in steps}],
                                              "seed": seed})
    out = {"table": top, "steps": steps, "baseline": _baseline(top[0], top, games, seed), "seed": seed}
    _dump(RESULTS / "improvements.json", out)
    return out


#: Look-ahead variants compared by `pipeline lookahead` (label, LookaheadConfig overrides; None = no look-ahead).
LOOKAHEAD_VARIANTS: list[tuple[str, str, dict | None]] = [
    ("none", "Policy alone", None),
    ("decision", "Score at the next decision",
     {"horizon": "decision", "k": 4, "sims": 16, "threshold": 0.9, "min_prior": 0.02}),
    ("decision_48", "Next decision, 48 futures per move",
     {"horizon": "decision", "k": 4, "sims": 48, "threshold": 0.9, "min_prior": 0.02}),
    ("decision_margin", "Next decision, clear gains only",
     {"horizon": "decision", "k": 4, "sims": 16, "threshold": 0.9, "min_prior": 0.02, "margin": 0.02}),
    ("turn", "Score at the next turn (unsure moves only)",
     {"horizon": "turn", "k": 4, "sims": 16, "threshold": 0.9, "min_prior": 0.02}),
    ("turn_all", "Next turn, every plausible decision",
     {"horizon": "turn", "k": 4, "sims": 16, "min_prior": 0.02}),
    ("final", "Next turn, wider shortlist (final)", {}),
]


#: Round two of look-ahead tuning (`pipeline tune`): one change at a time from the defaults,
#: then the helpful ones combined. (key, label, LookaheadConfig overrides)
TUNE_VARIANTS: list[tuple[str, str, dict]] = [
    ("base", "Settings from round one", {}),
    ("sims32", "32 imagined futures per move", {"sims": 32}),
    ("wide", "Wider shortlist (10 moves, down to 0.2%)", {"k": 10, "min_prior": 0.002}),
    ("setup", "Opening placements played to the end of setup", {"setup_k": 12, "past_setup": True}),
    ("mixed", "Stand-in opponents: a mix of all five strategies",
     {"opponent": "balanced,ows,road_builder,dev_rush,port_master"}),
    ("turns2", "Two turns ahead", {"turns": 2}),
    ("policy", "Its own network plays the opponents", {"opponent": "policy"}),
]
TUNING = RESULTS / "lookahead_tuning.json"
#: Round three (`overnight retune`): the published network (round 1 of learning from the look-ahead)
#: offers more plausible moves than phase 2b, so the look-ahead searches twice as many decisions
#: (64% instead of 30%) and overrides it more often. Its settings are re-tuned from the current ones.
RETUNE_BASE = {"turns": 2}
RETUNE_VARIANTS: list[tuple[str, str, dict]] = [
    ("base", "Current settings (two turns ahead)", {}),
    ("turns3", "Three turns ahead", {"turns": 3}),
    ("margin", "Switch moves only for a clear gain (0.02)", {"margin": 0.02}),
    ("prior2", "Shorter shortlist (moves of at least 2%)", {"min_prior": 0.02}),
    ("actual", "Ceiling test: the real opponents as stand-ins", {"opponent": "actual"}),
    # Added after the first night: the margin was the one change that helped, at a guessed size.
    ("margin1", "Switch moves only for a clear gain (0.01)", {"margin": 0.01}),
    ("margin4", "Switch moves only for a clear gain (0.04)", {"margin": 0.04}),
]
RETUNING = RESULTS / "lookahead_tuning_r1.json"
#: Round four (`overnight opening`): the opening placements. The look-ahead overrides the network's
#: first settlements far more often, and by wider margins, than any other move, yet compares only
#: two or three spots there (moves below 0.5% are never tried). Placements are two decisions a game,
#: so they can get a much wider shortlist and more, longer imagined futures at little cost.
OPENING_BASE = {"turns": 2, "margin": 0.02}
OPENING_VARIANTS: list[tuple[str, str, dict]] = [
    ("base", "Current settings", {}),
    ("open_wide", "Openings: compare the network's top 12 spots", {"setup_k": 12, "setup_min_prior": 0.0}),
    ("open_wide_sims", "Openings: top 12 spots, 64 futures each",
     {"setup_k": 12, "setup_min_prior": 0.0, "setup_sims": 64}),
    ("open_deep", "Openings: four turns ahead", {"setup_turns": 4}),
]
OPENING = RESULTS / "lookahead_tuning_opening.json"
#: Second opening night (`overnight opening --round 2`): of the first night's changes only looking four turns
#: ahead helped. The wider shortlists lost: the spots the network dismisses are rightly dismissed, and the best
#: of twelve noisy scores is often just a lucky one. It starts from four turns and looks further still, or
#: imagines more futures per spot.
OPENING2_BASE = {**OPENING_BASE, "setup_turns": 4}
OPENING2_VARIANTS: list[tuple[str, str, dict]] = [
    ("base", "Openings four turns ahead", {}),
    ("open_deep6", "Openings: six turns ahead", {"setup_turns": 6}),
    ("open_deep8", "Openings: eight turns ahead", {"setup_turns": 8}),
    ("open_sims", "Openings: 64 imagined futures per spot", {"setup_sims": 64}),
]
OPENING2 = RESULTS / "lookahead_tuning_opening2.json"
#: Plan #2 (`overnight value`): a separate value network scores the imagined futures (``catanbot.value``).
#: Of the networks trained, the one with the lowest value error on the held-out games is played with the
#: current settings (`choose_value_net`).
VALUE_NET = RESULTS / "value_net.json"
#: Plan #5 (`overnight search`): on top of those settings, a tree search over the agent's later moves in the
#: imagined futures (``catan_core::tree``) and sequential halving at the root (``lookahead.halve``).
SEARCH_VARIANTS: list[tuple[str, str, dict]] = [
    ("base", "Published settings (separate value network)", {}),
    ("halving", "Close calls get twice the futures (sequential halving)", {"halving": 1}),
    ("tree", "Tree search over its later moves", {"tree": True}),
]
#: Cost per game on 64-game smoke tests, relative to the base: halving 1.9x, tree search 3.6x (waves of 4).
SEARCH = RESULTS / "lookahead_tuning_search.json"
#: Variants that use knowledge a player wouldn't have: measured, never chosen or combined.
DIAGNOSTIC = {"actual"}
#: Names for chosen settings (`--lookahead tuned`, `lookahead: tuned_r1` in configs/improvements.yaml).
TUNED = {"tuned": TUNING, "tuned_r1": RETUNING, "tuned_open": OPENING, "tuned_open2": OPENING2,
         "tuned_value": VALUE_NET, "tuned_search": SEARCH}
#: A change is kept if it beats the base settings by at least this much on the tuning games.
TUNE_MIN_GAIN = 0.005


def tuned_lookahead(name: str = "tuned") -> LookaheadConfig | None:
    """The look-ahead settings chosen by a tuning run (None before it has run)."""
    t = _load(TUNED[name])
    return LookaheadConfig(**t["chosen"]["overrides"]) if t and t.get("chosen") else None


def lookahead_from_arg(arg: str) -> LookaheadConfig:
    """'tuned' (`pipeline tune`), 'tuned_r1' (`overnight retune`), 'tuned_open' / 'tuned_open2'
    (`overnight opening --round 1/2`), 'tuned_value' (`overnight value`), 'tuned_search' (`overnight search`),
    'default', or JSON overrides."""
    if arg in TUNED:
        la = tuned_lookahead(arg)
        if la is None:
            raise SystemExit(f"{TUNED[arg]} has no chosen settings yet: run the tuning first")
        return la
    return LookaheadConfig() if arg == "default" else LookaheadConfig(**json.loads(arg))


def choose_value_net(runs: list[tuple[str, str, Path]], base: str = "tuned_open2") -> dict:
    """Of the value networks trained in ``runs`` ((key, label, run folder)), pick the one with the lowest
    value error on the held-out games; its look-ahead settings are ``base``'s with it scoring the futures.
    If none beats the policy's own value head on those games, ``base``'s settings are kept as they are.
    Written to VALUE_NET (`lookahead: tuned_value`)."""
    t = _load(TUNED[base])
    if not (t and t.get("chosen")):
        raise SystemExit(f"{TUNED[base]} has no chosen settings")
    settings = t["chosen"]["overrides"]
    nets = []
    for key, label, run in runs:
        meta = json.loads((Path(run) / "value.json").read_text())
        nets.append({"key": key, "label": label, "path": (Path(run) / "checkpoints" / "best.pt").as_posix(),
                     **{k: meta.get(k) for k in ("size", "config", "weights", "init", "train_rows",
                                                 "validation_rows", "epochs", "lr", "best_epoch", "best",
                                                 "baseline", "history", "bootstrap", "horizon", "lam")},
                     "generation": (meta.get("generation") or [None])[0]})
    best = min(nets, key=lambda r: r["best"]["value_mse"])
    old = nets[0]["baseline"]
    own = "The network's own value head"
    if old and best["best"]["value_mse"] >= old["value_mse"]:
        chosen = {"key": "own", "label": own, "overrides": settings}
    else:
        chosen = {"key": best["key"], "label": best["label"], "overrides": {**settings, "value_net": best["path"]}}
    out = {"base": base, "settings": settings, "nets": nets, "chosen": chosen}
    _dump(VALUE_NET, out)
    for r in nets:
        b = r["best"]
        print(f"{r['label']:66s} value error {b['value_mse']:.4f}, win AUC {b['win_auc']:.3f} (epoch {r['best_epoch']})")
    if old:
        print(f"{own:66s} value error {old['value_mse']:.4f}, win AUC {old['win_auc']:.3f}")
    print(f"chosen: {chosen['label']} {chosen['overrides']}")
    return out


def tune_lookahead(checkpoint: str, games: int = 16_384, seed: int = EVAL_SEED,
                   variants: list[tuple[str, str, dict]] = TUNE_VARIANTS, base: dict | None = None,
                   path: Path = TUNING) -> dict:
    """Try each change in ``variants`` on the tuning games, combine the helpful ones, keep the best.

    Each change is applied on top of ``base`` (LookaheadConfig overrides); the first
    variant is the base itself. A row's ``overrides`` are the full settings played,
    ``change`` only what it changed. Variants in DIAGNOSTIC are measured but never
    chosen. Results are saved to ``path`` after every variant and reused on a rerun
    with the same checkpoint, games and seed, so an interrupted run resumes where it stopped;
    settings already measured on the same games by another tuning run are reused too.
    """
    base = base or {}
    top = _top3()
    prev = _load(path) or {}
    run_id = (checkpoint, games, seed)
    same = (prev.get("checkpoint"), prev.get("requested_games"), prev.get("seed")) == run_id
    done = {v["key"]: v for v in prev.get("variants", [])} if same else {}
    measured: dict[str, dict] = {}
    for f in [path, *TUNED.values()]:
        t = _load(f) or {}
        if (t.get("checkpoint"), t.get("requested_games"), t.get("seed")) == run_id:
            for v in t.get("variants", []):
                measured.setdefault(json.dumps(v["overrides"], sort_keys=True), v)
    out = {"checkpoint": checkpoint, "requested_games": games, "seed": seed, "table": top, "base": base,
           "variants": [], "chosen": None}
    net = None

    def run(key: str, label: str, change: dict) -> dict:
        nonlocal net
        overrides = {**base, **change}
        old = done.get(key)
        if not (old and old["overrides"] == overrides):
            old = next((r for r in out["variants"] if r["overrides"] == overrides), None) \
                or measured.get(json.dumps(overrides, sort_keys=True))
        if old:
            print(f"{label:52s} reused: {100 * old['win_rate']:.2f}%")
            old = {**old, "key": key, "label": label, "change": change, "diagnostic": key in DIAGNOSTIC}
            out["variants"].append(old)
            return old
        net = net or load_policy(checkpoint, DEVICE)
        r = evaluate(net, top, games=games, num_envs=512, device=DEVICE, lookahead=LookaheadConfig(**overrides),
                     seed=seed)
        print(f"{label:52s} {r.line()} ({r.seconds / 60:.0f} min)", flush=True)
        row = {"key": key, "label": label, "overrides": overrides, "change": change, "games": r.games,
               "win_rate": r.win_rate, "ci_low": r.ci_low, "ci_high": r.ci_high, "seconds": r.seconds,
               "lookahead": r.lookahead, "diagnostic": key in DIAGNOSTIC}
        out["variants"].append(row)
        _dump(path, out)
        return row

    rows = [run(*v) for v in variants]
    first = rows[0]
    eligible = [r for r in rows if not r.get("diagnostic")]
    helpful = sorted((r for r in eligible[1:] if r["win_rate"] - first["win_rate"] >= TUNE_MIN_GAIN),
                     key=lambda r: -r["win_rate"])
    # Combine changes to different settings; of several sizes of the same setting, the best one.
    picked: list[dict] = []
    for r in helpful:
        if all(set(r.get("change", r["overrides"])).isdisjoint(p.get("change", p["overrides"])) for p in picked):
            picked.append(r)
    if len(picked) >= 2:
        merged: dict = {}
        for r in picked:
            merged.update(r.get("change", r["overrides"]))
        rows.append(run("combined", "Combined: " + ", ".join(r["key"] for r in picked), merged))
        eligible.append(rows[-1])
    best = max(eligible, key=lambda r: r["win_rate"])
    out["chosen"] = {"key": best["key"], "label": best["label"], "overrides": best["overrides"],
                     "win_rate": best["win_rate"]}
    out["variants"] = rows
    _dump(path, out)
    print(f"chosen: {best['label']} {best['overrides']} ({100 * best['win_rate']:.2f}%)")
    return out


def lookahead_sweep(checkpoint: str, games: int) -> dict:
    """Compare look-ahead variants for one checkpoint on the top-3 table (same seeds for all)."""
    top = _top3()
    net = load_policy(checkpoint, DEVICE)
    rows = []
    for key, label, overrides in LOOKAHEAD_VARIANTS:
        la = LookaheadConfig(**overrides) if overrides is not None else None
        r = evaluate(net, top, games=games, num_envs=512, device=DEVICE, lookahead=la)
        print(f"{label:40s} {r.line()} ({r.seconds:.0f}s)")
        rows.append({"key": key, "label": label, "games": r.games, "win_rate": r.win_rate, "ci_low": r.ci_low,
                     "ci_high": r.ci_high, "seconds": r.seconds, "lookahead": r.lookahead})
    out = {"checkpoint": checkpoint, "table": top, "variants": rows}
    _dump(RESULTS / "lookahead.json", out)
    return out


def evaluate_checkpoint(checkpoint: str, games: int, lookahead: LookaheadConfig | None = None,
                        seed: int = EVAL_SEED) -> list[dict]:
    """The agent at the top-3 table and every other table of three strategies -> results/evaluation.json.

    Finished tables are kept in results/evaluation_partial.json, so a rerun with the
    same settings after an interruption carries on from the next table.
    """
    net = load_policy(checkpoint, DEVICE)
    top = _top3()
    rows = []
    tables = [top] + [list(c) for c in itertools.combinations(STRATEGIES, 3) if list(c) != top]
    # The improvements step may already have played the top-3 table with these exact settings.
    done = next((st for st in (_load(RESULTS / "improvements.json") or {}).get("steps", [])
                 if same_settings(st, checkpoint, games, seed, lookahead) and "seat_win_rate" in st), None)
    partial = RESULTS / "evaluation_partial.json"
    run_key = json.loads(json.dumps({"checkpoint": checkpoint, "games": games, "seed": seed,
                                     "config": asdict(lookahead) if lookahead else None}))
    saved = _load(partial) or {}
    finished = {tuple(r["table"]): r for r in saved.get("rows", [])} if saved.get("key") == run_key else {}
    for i, table in enumerate(tables):
        if tuple(table) in finished:
            rows.append(finished[tuple(table)])
            print(f"{table}: reused from an interrupted run: {100 * rows[-1]['win_rate']:.2f}%")
            continue
        n = games if i == 0 else max(500, games // 10)
        base = _baseline(top[0], table, n, seed)
        if i == 0 and done:
            r = {k: done[k] for k in ("games", "win_rate", "ci_low", "ci_high", "avg_vp", "opponent_win_rate",
                                      "seat_win_rate", "lookahead")}
            print(f"{table}: reused from improvements.json: {100 * r['win_rate']:.2f}%")
        else:
            res = evaluate(net, table, games=n, num_envs=512, device=DEVICE, lookahead=lookahead, seed=seed)
            print(f"{res.line()}   | baseline {base['bot']}: {100 * base['win_rate']:.2f}%")
            r = {k: getattr(res, k) for k in ("games", "win_rate", "ci_low", "ci_high", "avg_vp",
                                                "opponent_win_rate", "seat_win_rate", "lookahead")}
        rows.append({"table": table, **r, "baseline": base, "checkpoint": checkpoint, "seed": seed})
        _dump(partial, {"key": run_key, "rows": rows})
    _dump(RESULTS / "evaluation.json", rows)
    partial.unlink(missing_ok=True)
    return rows


def _agent_games(checkpoint: str, opponents: list[str], games: int, record: int = 0,
                 seed: int = 20_000_000, lookahead: LookaheadConfig | None = None,
                 ) -> tuple[pl.DataFrame, list[dict]]:
    """Play the agent vs ``opponents``; return per-seat stats and (optionally) replays."""
    net = load_policy(checkpoint, DEVICE)
    la = Lookahead(net, lookahead, DEVICE, seed=seed) if lookahead else None
    specs = sorted(set(opponents))
    idx = {n: i for i, n in enumerate(specs)}
    base = [policy_code(0)] + [idx[o] for o in opponents]
    n_env = min(256, games)
    lineups = [base[-(i % 4):] + base[:-(i % 4)] if i % 4 else list(base) for i in range(n_env)]
    env = CatanVecEnv(specs, lineups, seed=seed, record=record > 0)
    all_envs = np.arange(n_env)
    rows: list[dict] = []
    replays: list[dict] = []
    step = env.reset()
    # A fixed quota of games per env: stopping after the first N games to
    # *finish* would over-represent short games.
    quota = -(-games // n_env)
    per_env = np.zeros(n_env, dtype=np.int64)
    done = 0
    while (per_env < quota).any():
        obs = torch.from_numpy(step.obs).to(DEVICE)
        mask = torch.from_numpy(step.mask).to(DEVICE)
        if la is None:
            a, _, _ = net.act(obs, mask, deterministic=True)
            a = a.cpu().numpy()
        else:
            with torch.no_grad():
                logits, _ = net(obs, mask)
            a = la.choose(env._env, all_envs, logits, step.obs)
        step = env.step(a)
        for e in np.nonzero(step.done)[0]:
            if per_env[e] >= quota:
                continue
            per_env[e] += 1
            res = env.last_result(int(e))
            names = ["learned" if c < 0 else specs[c] for c in res["bot"]]
            for s in range(4):
                rows.append({k: v[s] for k, v in res.items()} | {"bot": names[s], "game_id": done})
            if record and len(replays) < record:
                replays.append({"names": names, "winner": int(step.winner[e]), "turns": int(step.turns[e]),
                                "json": env.last_replay(int(e), names)})
            done += 1
    return pl.DataFrame(rows), replays


STYLE_METRICS = [
    ("win_rate", "Win rate", "pct"),
    ("opening_ore_wheat", "Opening ore+wheat", "pct"),
    ("opening_wood_brick", "Opening wood+brick", "pct"),
    ("opening_port", "Opens on a harbour", "pct"),
    ("settlements", "Settlements", "num"),
    ("cities", "Cities", "num"),
    ("roads", "Roads", "num"),
    ("dev_bought", "Dev cards", "num"),
    ("trades", "Bank trades", "num"),
    ("longest_road", "Holds Longest Road", "pct"),
    ("largest_army", "Holds Largest Army", "pct"),
    ("first_city_turn", "First city (turn)", "num"),
]


def _style_rows(df: pl.DataFrame) -> pl.DataFrame:
    total = sum(pl.col(f"opening_{r}") for r in ["wood", "brick", "sheep", "wheat", "ore"])
    return (
        df.with_columns(
            ((pl.col("opening_ore") + pl.col("opening_wheat")) / total).alias("opening_ore_wheat"),
            ((pl.col("opening_wood") + pl.col("opening_brick")) / total).alias("opening_wood_brick"),
            pl.when(pl.col("first_city_turn") > 0).then(pl.col("first_city_turn")).otherwise(None).alias("fct"),
        )
        .group_by("bot")
        .agg(
            pl.col("won").mean().alias("win_rate"),
            pl.col("opening_ore_wheat").mean(),
            pl.col("opening_wood_brick").mean(),
            pl.col("opening_port").mean(),
            pl.col("settlements").mean(),
            pl.col("cities").mean(),
            pl.col("roads").mean(),
            pl.col("dev_bought").mean(),
            pl.col("trades").mean(),
            pl.col("longest_road").mean(),
            pl.col("largest_army").mean(),
            pl.col("fct").mean().alias("first_city_turn"),
        )
    )


def style(checkpoint: str, games: int, lookahead: LookaheadConfig | None = None) -> dict:
    top = _top3()
    agent, _ = _agent_games(checkpoint, top, games, lookahead=lookahead)
    RAW.mkdir(parents=True, exist_ok=True)
    agent.write_parquet(RAW / "agent_games.parquet")
    return style_summary(agent, checkpoint, games, lookahead)


def style_summary(agent: pl.DataFrame, checkpoint: str, games: int,
                  lookahead: LookaheadConfig | None = None) -> dict:
    """results/style.json from the agent's games (``results/raw/agent_games.parquet``)."""
    agent_style = _style_rows(agent.filter(pl.col("bot") == "learned"))
    bots_df = pl.read_parquet(RAW / "tournament.parquet")
    bot_style = _style_rows(bots_df)
    table = pl.concat([agent_style, bot_style.sort("win_rate", descending=True)], how="vertical_relaxed")
    print(table)
    out = {"metrics": [{"key": k, "label": l, "format": f} for k, l, f in STYLE_METRICS],
           "rows": table.to_dicts(), "games": agent["game_id"].n_unique(), "opponents": _top3(),
           "checkpoint": checkpoint, "lookahead": asdict(lookahead) if lookahead else None,
           "note": "Learned agent measured against the top-3 table; strategies measured in the main tournament."}
    _dump(RESULTS / "style.json", out)
    return out


def replays(checkpoint: str | None, lookahead: LookaheadConfig | None = None) -> list[dict]:
    WEB_REPLAYS.mkdir(parents=True, exist_ok=True)
    for f in WEB_REPLAYS.glob("*.json"):
        f.unlink()
    index: list[dict] = []

    if checkpoint:
        top = _top3()
        _, recs = _agent_games(checkpoint, top, games=96, record=96, seed=30_000_000, lookahead=lookahead)
        wins = [r for r in recs if r["winner"] >= 0 and r["names"][r["winner"]] == "learned"]
        losses = [r for r in recs if r["winner"] >= 0 and r["names"][r["winner"]] != "learned"]
        # Prefer typical games: closest to the median length.
        for group in (wins, losses):
            if group:
                med = float(np.median([r["turns"] for r in group]))
                group.sort(key=lambda r: abs(r["turns"] - med))
        picks = [(r, "win") for r in wins[:3]] + [(r, "loss") for r in losses[:1]]
        for k, (r, kind) in enumerate(picks):
            rid = f"ai-{kind}-{k + 1}"
            (WEB_REPLAYS / f"{rid}.json").write_text(r["json"])
            winner = r["winner"]
            title = ("Learned agent wins" if kind == "win" else
                     f"{NAMES[r['names'][winner]]} beats the learned agent")
            index.append({"id": rid, "title": f"{title} ({r['turns']} turns)",
                          "description": "Reinforcement-learning agent vs the three strongest strategy bots.",
                          "players": r["names"], "winner": winner, "turns": r["turns"],
                          "featured": k == 0 and kind == "win"})

    df = pl.read_parquet(RAW / "tournament.parquet")
    for strat in STRATEGIES:
        wins = df.filter((pl.col("bot") == strat) & (pl.col("won") == 1))
        med = wins["turns"].median()
        g = wins.with_columns((pl.col("turns") - med).abs().alias("d")).sort(["d", "game_id"]).row(0, named=True)
        game = df.filter(pl.col("game_id") == g["game_id"]).sort("seat")
        names = game["bot"].to_list()
        js = play_replay(names, int(g["seed"]))
        rid = f"{strat}-win"
        (WEB_REPLAYS / f"{rid}.json").write_text(js)
        winner = names.index(strat)
        index.append({"id": rid, "title": f"A typical {NAMES[strat]} win",
                      "description": "Strategy bots only.", "players": names, "winner": winner,
                      "turns": int(g["turns"]), "featured": False})
    if not any(r["featured"] for r in index):
        next(r for r in index if r["id"] == f"{STRATEGIES[0]}-win")["featured"] = True
    _dump(WEB_REPLAYS / "index.json", index)
    return index


def _slim_metrics(text: str) -> str:
    """Training log for the repo: last record per update, no per-snapshot beat rates, 5 significant digits."""
    by_update = {}
    for line in text.splitlines():
        if line.strip():
            m = json.loads(line)
            by_update[m["update"]] = m
    out = []
    for k in sorted(by_update):
        rec = by_update[k]
        snaps = [v for key, v in rec.items() if key.startswith("beat/snap_")]
        m = {key: (float(f"{v:.5g}") if isinstance(v, float) else v)
             for key, v in rec.items() if not key.startswith("beat/snap")}
        if snaps:
            m["beat/snapshots_mean"] = float(f"{sum(snaps) / len(snaps):.5g}")
        out.append(json.dumps(m, separators=(",", ":")))
    return "\n".join(out) + "\n"


def export() -> dict:
    bench_d = _load(RESULTS / "bench.json", {"random_games_per_sec": 0, "bot_games_per_sec": 0, "threads": 0, "games": 0})
    tour = _load(RESULTS / "tournament.json")
    if tour is None:
        raise SystemExit("run `pipeline tournament` first")
    tuning = _load(RESULTS / "tuning.json")
    sw = _load(RESULTS / "sweeps.json", [])
    ev = _load(RESULTS / "evaluation.json")
    st = _load(RESULTS / "style.json")

    # Game counts below are all per game (not per seat).
    games = tour["games"] + bench_d.get("games", 0) + sum(s.get("games", 0) for s in sw)
    summary: dict = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "engine": {k: bench_d[k] for k in ("random_games_per_sec", "bot_games_per_sec", "threads")},
        "tournament": {k: tour[k] for k in ("games", "bots", "seat_win_rate", "ratings", "resource_mix")},
    }

    if tuning:
        games += sum(e["games"] for e in tuning["log"])
        first_from: dict[tuple, float] = {}
        for e in tuning["log"]:
            first_from.setdefault((e["preset"], e["param"]), e["from"])
        rows = []
        for r in tuning["results"]:
            changes = []
            for (preset, param), orig in first_from.items():
                if preset != r["name"]:
                    continue
                final = get_param(r["spec"], param)
                if abs(final - orig) > 1e-9:
                    changes.append({"param": param, "from": orig, "to": final})
            rows.append({"preset": r["name"], "start_win_rate": r["start_win_rate"],
                         "end_win_rate": r["win_rate"], "changes": changes})
        summary["tuning"] = rows
    if sw:
        summary["sweeps"] = [{k: s[k] for k in ("preset", "param", "label", "default", "points")} for s in sw]

    # Training metrics: refresh the committed copies from the run folders when present.
    # Phase 2 continues from phase 1's final weights (and phase 2b from phase 2's), so their updates are appended.
    recs = []
    phases = []
    for run in ("main", "phase2", "phase2b"):
        metrics_path = RESULTS / "training" / f"{run}_metrics.jsonl"
        run_metrics = Path(f"runs/{run}/metrics.jsonl")
        if run_metrics.exists():
            metrics_path.parent.mkdir(parents=True, exist_ok=True)
            metrics_path.write_text(_slim_metrics(run_metrics.read_text()))
        if not metrics_path.exists():
            continue
        lines = [json.loads(x) for x in metrics_path.read_text().splitlines() if x.strip()]
        # Keep the last record per update (a resumed run may repeat updates).
        by_update = {m["update"]: m for m in lines}
        offset = {k: recs[-1][k] if recs else 0 for k in ("update", "decisions", "games", "elapsed_s")}
        for k in sorted(by_update):
            m = dict(by_update[k])
            for key, off in offset.items():
                m[key] = m.get(key, 0) + off
            recs.append(m)
        last = by_update[max(by_update)]
        # Pairwise beat rates are measured on each update's finished games, so a single
        # update is noisy: average the phase's last 100 updates.
        tail = [by_update[k] for k in sorted(by_update)[-100:]]
        beat_keys = sorted({k for m in tail for k in m if k.startswith("beat/")})
        beat = {k.split("/", 1)[1]: sum(m[k] for m in tail if k in m) / sum(1 for m in tail if k in m)
                for k in beat_keys}
        cfg_path = Path("configs") / f"{run}.yaml"
        cfg = yaml.safe_load(cfg_path.read_text()) if cfg_path.exists() else {}
        final_stage = (cfg.get("stages") or [{}])[-1]
        snap_p, self_p = final_stage.get("snapshot_prob", 0.0), final_stage.get("self_prob", 0.0)
        phases.append({"run": run, "start_update": offset["update"], "updates": max(by_update),
                       "config": {"batch": cfg.get("num_envs", 0) * cfg.get("rollout_steps", 0),
                                  "lr": cfg.get("lr"), "lr_final": cfg.get("lr_final"),
                                  "final_stage": final_stage.get("name"),
                                  "opponent_mix": {"bots": 1 - snap_p - self_p, "snapshots": snap_p,
                                                   "self": self_p}},
                       "decisions": last["decisions"], "games": last["games"],
                       "hours": last.get("elapsed_s", 0) / 3600,
                       "beat": beat})
    if recs:
        tables = sorted({k.split("/")[1] for m in recs for k in m if k.startswith("eval/")})
        curve = []
        for m in recs:
            point = {"update": m["update"], "decisions": m["decisions"], "games": m["games"],
                     "stage": m["stage"], "win_rate": m["win_rate"]}
            evals = {t: {"win_rate": m[f"eval/{t}/win_rate"], "ci_low": m[f"eval/{t}/ci_low"],
                         "ci_high": m[f"eval/{t}/ci_high"]} for t in tables if f"eval/{t}/win_rate" in m}
            if evals:
                point["eval"] = evals
            if evals or m["update"] % 10 == 0:
                curve.append(point)
        last = recs[-1]
        games += last["games"]
        summary["training"] = {"curve": curve, "decisions": last["decisions"], "games": last["games"],
                               "hours": last.get("elapsed_s", 0) / 3600,
                               "eval_tables": [_split_table(t) for t in tables], "phases": phases}
    las = _load(RESULTS / "lookahead.json")
    if las:
        games += sum(v["games"] for v in las["variants"])
        summary["lookahead_variants"] = las
    # Look-ahead tuning on the phase-2b network, then again on round 1's (`overnight retune`), then its
    # opening placements (`overnight opening`, two rounds), then the deeper search (`overnight search`). A row
    # reused from an earlier file was played once.
    counted: set[tuple] = set()
    for name, path in (("lookahead_tuning", TUNING), ("lookahead_retuning", RETUNING),
                       ("lookahead_opening", OPENING), ("lookahead_opening2", OPENING2),
                       ("lookahead_search", SEARCH)):
        tun = _load(path)
        if not tun:
            continue
        for v in tun["variants"]:
            row = (tun["checkpoint"], tun["seed"], v["games"], json.dumps(v["overrides"], sort_keys=True))
            games += 0 if row in counted else v["games"]
            counted.add(row)
        summary[name] = {
            "checkpoint": tun["checkpoint"], "table": tun["table"], "seed": tun["seed"], "chosen": tun["chosen"],
            "base": tun.get("base", {}),
            "variants": [{k: v[k] for k in ("key", "label", "overrides", "games", "win_rate", "ci_low", "ci_high",
                                            "seconds")}
                         | {"change": v.get("change"), "diagnostic": bool(v.get("diagnostic")),
                            "searched_frac": v["lookahead"].get("searched_frac"),
                            "changed_frac": v["lookahead"].get("changed_frac")} for v in tun["variants"]]}
    vn = _load(VALUE_NET)
    if vn and vn["nets"]:
        gen = vn["nets"][0]["generation"] or {}
        games += gen.get("games", 0)
        summary["value_net"] = {
            "chosen": vn["chosen"]["key"],
            "generation": {"checkpoint": gen.get("checkpoint"), "games": gen.get("games", 0),
                           "rows": gen.get("rows", 0), "win_rate": gen.get("wins", 0) / max(1, gen.get("games", 0)),
                           "hours": gen.get("seconds", 0) / 3600, "explore": gen.get("explore"),
                           "keep": gen.get("keep")},
            "baseline": _value_metrics(vn["nets"][0]["baseline"]),
            "nets": [{k: n.get(k) for k in ("key", "label", "size", "weights", "train_rows", "validation_rows",
                                             "epochs", "best_epoch", "horizon", "lam")}
                     | {"from_policy": bool(n.get("init")), "bootstrap": bool(n.get("bootstrap")),
                        "hours": sum(h["minutes"] for h in n["history"][-1:]) / 60,
                        "best": _value_metrics(n["best"])} for n in vn["nets"]],
        }
    rounds = _distill_rounds()
    if rounds:
        # Count each round's generated games once (later rounds also train on earlier rounds' games).
        games += sum(g["games"] for g in {g["checkpoint"]: g for r in rounds for g in r["generation"]}.values())
        summary["distill"] = rounds
    p3 = _phase3()
    if p3:
        games += p3["grow"]["games"] + p3.get("ppo", {}).get("games", 0)
        summary["phase3"] = p3
    expert = _expert_rounds()
    if expert:
        games += sum(g["games"] for r in expert for g in r["generation"])
        summary["expert"] = expert
    imp = _load(RESULTS / "improvements.json")
    if imp:
        games += sum(st["games"] for st in imp["steps"]) + imp["baseline"]["games"]
        summary["improvements"] = imp
    if ev:
        # A table reused from improvements.json was only played once.
        played = {(st["checkpoint"], st.get("seed"), st["games"], st["win_rate"]) for st in (imp or {}).get("steps", [])}
        games += sum(e["baseline"]["games"] + (0 if (e.get("checkpoint"), e.get("seed"), e["games"], e["win_rate"])
                                                  in played else e["games"]) for e in ev)
        summary["evaluation"] = []
        for e in ev:
            row = {k: e[k] for k in ("table", "games", "win_rate", "ci_low", "ci_high", "avg_vp", "baseline")}
            row |= {k: e[k] for k in ("checkpoint", "lookahead") if e.get(k)}
            # Each opponent sits at every game, so its win rate has the same sample size.
            row["opponents"] = [{"bot": b, "win_rate": w, "ci_low": wilson(w * e["games"], e["games"])[0],
                                 "ci_high": wilson(w * e["games"], e["games"])[1]}
                                for b, w in e.get("opponent_win_rate", {}).items()]
            summary["evaluation"].append(row)
    if st:
        games += st.get("games", 0)
        summary["style"] = {"metrics": st["metrics"], "rows": st["rows"]}
    summary["totals"] = {"games_simulated": int(games)}
    _dump(WEB_DATA / "summary.json", summary)
    return summary


def _value_metrics(m: dict) -> dict:
    """Held-out value error and win AUC, overall and per game stage ("value_mse[turns 1-19]", ...)."""
    stages = [k[len("value_mse["):-1] for k in m if k.startswith("value_mse[")]
    return {"value_mse": m["value_mse"], "win_auc": m["win_auc"],
            "stages": [{"stage": s, "value_mse": m[f"value_mse[{s}]"], "win_auc": m[f"win_auc[{s}]"]} for s in stages]}


def _distill_rounds(prefix: str = "distill") -> list[dict]:
    """Learning-from-look-ahead runs (``runs/<prefix>_*/distill.json``, plus ``policy_shape.json`` when
    measured), slimmed into results/training/."""
    out_dir = RESULTS / "training"
    for src in sorted(Path("runs").glob(f"{prefix}_*/distill.json")):
        d = json.loads(src.read_text())
        gens = d["generation"] if isinstance(d["generation"], list) else [d["generation"]]
        slim = {"key": src.parent.name, "init": d["init"], "train_rows": d["train_rows"],
                "tau": d.get("tau"), "epochs": d.get("epochs", len(d["history"]) - 1),
                "history": d["history"],
                "generation": [{"checkpoint": g["checkpoint"], "games": g["games"], "rows": g["rows"],
                                "searched_rows": g["searched_rows"], "hours": g["seconds"] / 3600,
                                "turns": g["lookahead"].get("turns", 1),
                                "searched_frac": g["lookahead_stats"]["searched_frac"],
                                "changed_frac": g["lookahead_stats"]["changed_frac"]} for g in gens if g]}
        shape = src.parent / "policy_shape.json"
        if shape.exists():
            slim["policy_shape"] = json.loads(shape.read_text())
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{src.parent.name}.json").write_text(json.dumps(slim, indent=1))
    return [json.loads(f.read_text()) for f in sorted(out_dir.glob(f"{prefix}_*.json"))]


def _expert_rounds() -> list[dict]:
    """Learning from the chosen search (``overnight expert``): ``runs/expert_r*``, each on its own games."""
    return _distill_rounds("expert")


def _phase3() -> dict | None:
    """Plan #4: the grown network (``runs/big/grow.json``) and its PPO run (``runs/phase3``), slimmed into
    results/training/. Phase 3 starts from the grown copy of distill_r1, not from phase 2b, so its updates are
    kept apart from the main training curve."""
    out_dir = RESULTS / "training"
    grow_src, grow_dst = Path("runs/big/grow.json"), out_dir / "grow_big.json"
    if grow_src.exists():
        g = json.loads(grow_src.read_text())
        slim = {k: g.get(k) for k in ("teacher", "size", "config", "weights", "steps", "batch", "games", "hours",
                                      "explore", "student_from")}
        slim["final"] = {k: g["final"][k] for k in ("agree", "kl", "value_mse")}
        if Path(g["teacher"]).exists():
            slim["teacher_weights"] = sum(p.numel() for p in load_policy(g["teacher"]).parameters())
        out_dir.mkdir(parents=True, exist_ok=True)
        grow_dst.write_text(json.dumps(slim, indent=1))
    metrics_src, metrics_dst = Path("runs/phase3/metrics.jsonl"), out_dir / "phase3_metrics.jsonl"
    if metrics_src.exists():
        out_dir.mkdir(parents=True, exist_ok=True)
        metrics_dst.write_text(_slim_metrics(metrics_src.read_text()))
    if not grow_dst.exists():
        return None
    out: dict = {"grow": json.loads(grow_dst.read_text())}
    if metrics_dst.exists():
        recs = [json.loads(x) for x in metrics_dst.read_text().splitlines() if x.strip()]
        cfg_path = Path("configs/phase3.yaml")
        cfg = yaml.safe_load(cfg_path.read_text()) if cfg_path.exists() else {}
        tables = sorted({k.split("/")[1] for m in recs for k in m if k.startswith("eval/")})
        curve = [{"update": m["update"], "entropy": m["entropy"],
                  "eval": {t: {k: m[f"eval/{t}/{k}"] for k in ("win_rate", "ci_low", "ci_high")} for t in tables
                           if f"eval/{t}/win_rate" in m}}
                 for m in recs if any(f"eval/{t}/win_rate" in m for t in tables)]
        # Update 0: the grown network on the trainer's evaluation games (the same call as `Trainer`), measured
        # once and kept in results/training/, so the curve shows where PPO started.
        start_path = out_dir / "phase3_start.json"
        init = cfg.get("init_from")
        if not start_path.exists() and init and Path(init).exists():
            device = "cuda" if torch.cuda.is_available() else "cpu"
            net = load_policy(init, device)
            start = {}
            for t in tables:
                r = evaluate(net, _split_table(t), games=cfg["eval_games"], num_envs=min(256, cfg["eval_games"]),
                             device=device)
                start[t] = {"win_rate": r.win_rate, "ci_low": r.ci_low, "ci_high": r.ci_high}
            start_path.write_text(json.dumps({"checkpoint": init, "eval": start}, indent=1))
        if start_path.exists():
            curve.insert(0, {"update": 0, "entropy": None, "eval": json.loads(start_path.read_text())["eval"]})
        last = recs[-1]
        out["ppo"] = {"updates": last["update"], "total_updates": cfg.get("total_updates"),
                      "games": last["games"], "decisions": last["decisions"],
                      "hours": last.get("elapsed_s", 0) / 3600, "lr": cfg.get("lr"), "lr_final": cfg.get("lr_final"),
                      "epochs": cfg.get("epochs"), "eval_games": cfg.get("eval_games"),
                      "eval_tables": [_split_table(t) for t in tables],
                      # The grown network's entropy (first 10 updates), and phase 3's last 100 updates.
                      "entropy_start": sum(m["entropy"] for m in recs[:10]) / len(recs[:10]),
                      "entropy_end": sum(m["entropy"] for m in recs[-100:]) / len(recs[-100:]),
                      "curve": curve}
    return out


def _split_table(key: str) -> list[str]:
    """'balanced_ows_road_builder' -> ['balanced', 'ows', 'road_builder']."""
    names = ["road_builder", "dev_rush", "port_master", "balanced", "ows", "greedy", "random"]
    out, rest = [], key
    while rest:
        for n in names:
            if rest.startswith(n):
                out.append(n)
                rest = rest[len(n):].lstrip("_")
                break
        else:
            out.append(rest)
            break
    return out


def main() -> None:
    # Tables printed by polars use box-drawing characters, which the Windows code page
    # can't encode when output is redirected to a file.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["bench", "tournament", "sweeps", "evaluate", "style", "replays", "export",
                                     "agent", "improvements", "lookahead", "tune"],
                    help="'agent' = evaluate + style + replays + export for --checkpoint")
    ap.add_argument("--seeds", type=int, default=250_000)
    ap.add_argument("--games", type=int, default=40_000)
    ap.add_argument("--checkpoint")
    ap.add_argument("--spec", default="configs/improvements.yaml", help="improvements: the steps to measure")
    ap.add_argument("--seed", type=int, help="evaluation seed (default: 10,000,000)")
    ap.add_argument("--lookahead", nargs="?", const="{}", default=None, metavar="JSON",
                    help="play the agent with look-ahead ('tuned', 'tuned_r1', 'tuned_open', 'tuned_open2', or JSON overrides of "
                         "LookaheadConfig)")
    args = ap.parse_args()
    la = lookahead_from_arg(args.lookahead) if args.lookahead is not None else None
    if args.step == "bench":
        bench()
    elif args.step == "tournament":
        tournament(args.seeds)
    elif args.step == "sweeps":
        sweeps()
    elif args.step == "evaluate":
        evaluate_checkpoint(args.checkpoint, args.games, la, args.seed or EVAL_SEED)
    elif args.step == "style":
        style(args.checkpoint, args.games, la)
    elif args.step == "replays":
        replays(args.checkpoint, la)
    elif args.step == "export":
        export()
    elif args.step == "lookahead":
        lookahead_sweep(args.checkpoint, args.games)
    elif args.step == "improvements":
        improvements(args.spec)
    elif args.step == "tune":
        if not args.checkpoint:
            raise SystemExit("--checkpoint is required")
        tune_lookahead(args.checkpoint, args.games, args.seed or EVAL_SEED)
    elif args.step == "agent":
        if not args.checkpoint:
            raise SystemExit("--checkpoint is required")
        evaluate_checkpoint(args.checkpoint, args.games, la, args.seed or EVAL_SEED)
        style(args.checkpoint, max(2000, args.games // 5), la)
        replays(args.checkpoint, la)
        export()


if __name__ == "__main__":
    main()
