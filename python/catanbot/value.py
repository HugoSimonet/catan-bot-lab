"""A separate value network for the look-ahead.

    python -m catanbot.value generate --checkpoint runs/distill_r1/checkpoints/latest.pt \\
        --out data/value --games 3000000
    python -m catanbot.value train --data data/value --out runs/value_ft \\
        --init runs/distill_r1/checkpoints/latest.pt
    python -m catanbot.value train --data data/value --out runs/value_big --size big

The look-ahead plays each candidate move forward a few turns and asks the
network's value head how good the position it reached is. That head shares
its layers with the policy and was trained by PPO alongside it.

``generate``: the network plays without look-ahead (about 1.4 ms a game)
against tables of three strategy bots (all ten combinations, seats rotated).
At each of its decisions it sometimes plays a move sampled from its policy
instead of its favourite (``explore``), so the data also covers positions
after second-choice moves, which the look-ahead compares. It records a sample
(``keep``) of the positions the look-ahead scores: its first decision after
the opponents have moved, and its opening settlements. Observations are stored
exactly in one byte per feature (``obs_scale``). When a game ends, each of
its rows gets who won (``OUTCOMES``, relative to the agent) and every player's
final victory points.

``train``: a ``GraphValueNet`` learns to predict who wins and, as a side task,
the final victory points. It starts from scratch, or from the encoder of a
policy checkpoint (``--init``). 2% of games are held out. After every epoch it
reports the value error on them next to the old value head's, by stage of the
game, and keeps the best epoch as ``checkpoints/best.pt``.

With ``--bootstrap`` another value network supplies part of the target (as in
TD learning): a position's target is half the game's actual result and half
what that network predicts for the same game's first recorded position at
least ``--horizon`` turns later. The dice of those turns are then already
known, so the target is far less noisy, which matters most early in the game,
when the end is far off. The network is still judged on the actual results.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from catanbot import NUM_ACTIONS, OBS_SIZE, layout
from catanbot.distill import _lineups
from catanbot.env import CatanVecEnv, policy_code
from catanbot.lookahead import _PHASE_OFFSET, PHASES
from catanbot.model import OUTCOMES, GraphValueNet, load_policy

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
#: Seeds far from the evaluation (10M, 20M, 50M), training and distillation (900M) seeds.
GEN_SEED = 700_000_000
SHARD_ROWS = 200_000
#: Index of the turn counter (turn / 200, capped at 1) in the observation.
TURN_INDEX = layout()["global"][0] + 6 + len(PHASES) + 4
SETUP_SETTLEMENT = PHASES.index("SetupSettlement")
#: Network sizes: "base" is the policy's encoder (so it can start from the policy's weights).
SIZES = {"base": {"hidden": 384, "blocks": 3, "ent": 64, "rounds": 2, "head": 512},
         "big": {"hidden": 768, "blocks": 6, "ent": 128, "rounds": 3, "head": 512}}
#: Result on the value head's scale for each outcome (win 1, loss -1/3, nobody 0).
PAYOFF = np.array([1.0, -1 / 3, -1 / 3, -1 / 3, 0.0], dtype=np.float32)
#: Stages of the game for the validation report (the turn counter counts every player's turns).
STAGES = (("opening placements", None), ("turns 1-19", (0, 20)), ("turns 20-59", (20, 60)),
          ("turns 60+", (60, 10_000)))


def obs_scale() -> np.ndarray:
    """Per-feature denominators of the observation (``catan-core/src/obs.rs``): every feature
    times its denominator is a whole number from 0 to 255, so it is stored exactly in a byte."""
    lay = layout()
    per_block = {
        "tiles": [1] * 6 + [5, 1],                                     # resource, pips / 5, robber
        "nodes": [1] * 8 + [1] * 6 + [1] + [5] * 5,                    # owner, port, buildable, pips / 5
        "edges": [1] * 4,
        "players": [10, 10, 5, 5, 15, 1, 1, 5, 4, 15, 1] + [1] * 6 + [20] * 5,
        "self": [10] * 5 + [3] * 10 + [10] + [2] * 5,
        "global": [19] * 5 + [25] + [1] * len(PHASES) + [1, 1, 2, 10, 200] + [1] * 3,
    }
    scale = np.zeros(OBS_SIZE, dtype=np.float32)
    for name, per in per_block.items():
        off, n, f = lay[name]
        assert len(per) == f, f"{name}: {len(per)} scales for {f} features"
        scale[off:off + n * f] = np.tile(np.asarray(per, dtype=np.float32), n)
    assert (scale > 0).all()
    return scale


def quantize(obs: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Observations as whole numbers in one byte each (exact; see ``obs_scale``)."""
    x = obs * scale
    q = np.rint(x)
    err = np.abs(x - q).max(axis=0)
    if err.max() > 1e-3 or q.max() > 255 or q.min() < 0:
        bad = int(err.argmax()) if err.max() > 1e-3 else int(q.max(0).argmax())
        raise ValueError(f"observation feature {bad} doesn't fit one byte with denominator {scale[bad]:g}: "
                         "update obs_scale() to match obs.rs")
    return q.astype(np.uint8)


def _write_shard(out: Path, index: int, rows: dict[str, list]) -> int:
    dtypes = {"outcome": np.int8, "turn": np.int16, "phase": np.int8, "game": np.int32}
    arrays = {k: (np.stack(v) if k in ("obs", "vp") else np.asarray(v, dtype=dtypes[k])) for k, v in rows.items()}
    np.savez(out / f"shard_{index:04d}.npz", **arrays)
    return len(arrays["outcome"])


FIELDS = ("obs", "turn", "phase", "outcome", "vp", "game")


def generate(checkpoint: str, out: str | Path, games: int, explore: float = 0.25, keep: float = 0.25,
             hours: float = 1e9, num_envs: int = 512, seed: int = GEN_SEED, shard_rows: int = SHARD_ROWS,
             device: str = DEVICE) -> dict:
    """Play ``games`` games and record positions (see the module docstring). A rerun continues."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    meta_path = out / "meta.json"
    settings = {"checkpoint": checkpoint, "explore": explore, "keep": keep}
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {
        **settings, "games": 0, "rows": 0, "shards": 0, "seconds": 0.0, "runs": 0, "wins": 0}
    if {k: meta[k] for k in settings} != settings:
        raise SystemExit(f"{out} holds data from other settings ({ {k: meta[k] for k in settings} }); "
                         "use a new --out")
    if meta["games"] >= games:
        print(f"{out}: already {meta['games']:,} games, {meta['rows']:,} positions")
        return meta
    run = meta["runs"]
    meta["runs"] += 1
    net = load_policy(checkpoint, device)
    specs, lineups = _lineups(num_envs)
    env = CatanVecEnv(specs, lineups, seed=seed + 10_000_000 * run)  # each (re)start plays new games
    rng = np.random.default_rng(seed + run)
    scale = obs_scale()
    last_turn = np.full(num_envs, -1.0, dtype=np.float32)
    pending: list[list[tuple]] = [[] for _ in range(num_envs)]
    shard: dict[str, list] = {k: [] for k in FIELDS}
    t0, last_print, before, games0 = time.time(), time.time(), meta["seconds"], meta["games"]

    def flush() -> None:
        meta["rows"] += _write_shard(out, meta["shards"], shard)
        meta["shards"] += 1
        meta["seconds"] = before + time.time() - t0
        meta_path.write_text(json.dumps(meta, indent=1))
        for v in shard.values():
            v.clear()

    step = env.reset()
    while meta["games"] < games and time.time() - t0 < hours * 3600:
        obs = step.obs
        turn = obs[:, TURN_INDEX]
        phase = obs[:, _PHASE_OFFSET:_PHASE_OFFSET + len(PHASES)].argmax(1)
        # The look-ahead scores its first decision after the opponents have moved (the turn
        # counter has changed since its previous decision) and its opening settlements.
        leaf = (turn != last_turn) | (phase == SETUP_SETTLEMENT)
        last_turn = turn.copy()
        rec = np.nonzero(leaf & (rng.random(num_envs) < keep))[0]
        if len(rec):
            q = quantize(obs[rec], scale)
            for j, e in enumerate(rec):
                pending[e].append((q[j], int(round(float(turn[e]) * 200)), int(phase[e])))
        with torch.no_grad():
            logits, _ = net(torch.from_numpy(obs).to(device), torch.from_numpy(step.mask).to(device))
            actions = logits.argmax(-1)
            sampled = torch.distributions.Categorical(logits=logits).sample()
            explore_rows = torch.from_numpy(rng.random(num_envs) < explore).to(device)
            actions = torch.where(explore_rows, sampled, actions).cpu().numpy()
        step = env.step(actions)
        for e in np.nonzero(step.done)[0]:
            last_turn[e] = -1.0
            seat = int(np.nonzero(step.lineup[e] == policy_code(0))[0][0])
            w = int(step.winner[e])
            outcome = 4 if w < 0 else (w - seat) % 4
            vp = np.array([step.final_vp[e, (seat + k) % 4] for k in range(4)], dtype=np.int8)
            for o, t, ph in pending[e]:
                for k, v in zip(FIELDS, (o, t, ph, outcome, vp, meta["games"])):
                    shard[k].append(v)
            pending[e] = []
            meta["wins"] += int(outcome == 0)
            meta["games"] += 1
            if len(shard["outcome"]) >= shard_rows:
                flush()
            if meta["games"] >= games:
                break
        if time.time() - last_print > 600:
            last_print = time.time()
            rate = (meta["games"] - games0) / (time.time() - t0)
            print(f"  {meta['games']:,} games, {meta['rows'] + len(shard['outcome']):,} positions "
                  f"({3600 * rate:,.0f} games/h)", flush=True)
    if shard["outcome"]:
        flush()
    meta["seconds"] = before + time.time() - t0
    meta_path.write_text(json.dumps(meta, indent=1))
    print(f"{out}: {meta['games']:,} games ({100 * meta['wins'] / max(meta['games'], 1):.1f}% won), "
          f"{meta['rows']:,} positions in {meta['shards']} shards, {meta['seconds'] / 3600:.1f} h")
    return meta


# ----------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------

def _load_shard(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as d:
        return {k: d[k] for k in d.files}


class _Batches:
    """Turns stored rows into tensors on the device."""

    def __init__(self, device) -> None:
        self.device = device
        self.inv_scale = torch.from_numpy(1.0 / obs_scale()).to(device)

    def __call__(self, d: dict[str, np.ndarray], idx: np.ndarray) -> dict[str, torch.Tensor]:
        dev = self.device
        obs = torch.from_numpy(d["obs"][idx]).to(dev).float() * self.inv_scale
        return {"obs": obs,
                "outcome": torch.from_numpy(d["outcome"][idx].astype(np.int64)).to(dev),
                "vp": torch.from_numpy(d["vp"][idx].astype(np.float32)).to(dev) / 10.0,
                "payoff": torch.from_numpy(PAYOFF[d["outcome"][idx]]).to(dev)}


@torch.no_grad()
def _outcome_probs(net: GraphValueNet, d: dict[str, np.ndarray], rows: np.ndarray, batches: _Batches,
                   batch: int = 8192) -> np.ndarray:
    net.eval()
    out = np.empty((len(rows), len(OUTCOMES)), dtype=np.float32)
    for i in range(0, len(rows), batch):
        logits, _ = net(batches(d, rows[i:i + batch])["obs"])
        out[i:i + batch] = torch.softmax(logits, -1).cpu().numpy()
    return out


def bootstrap_targets(d: dict[str, np.ndarray], boot: GraphValueNet, batches: _Batches, horizon: int,
                      lam: float) -> np.ndarray:
    """Outcome targets for every row of a shard: ``lam`` x the actual result + (1 - ``lam``) x what ``boot``
    predicts for the same game's first recorded position at least ``horizon`` turns later (just the actual
    result if there is none)."""
    n = len(d["outcome"])
    target = np.eye(len(OUTCOMES), dtype=np.float32)[d["outcome"]]
    key = d["game"].astype(np.int64) * 4096 + d["turn"]
    order = np.argsort(key, kind="stable")
    j = np.minimum(np.searchsorted(key[order], key + horizon), n - 1)
    later = order[j]
    ok = (key[later] >= key + horizon) & (d["game"][later] == d["game"])
    if ok.any():
        target[ok] = lam * target[ok] + (1 - lam) * _outcome_probs(boot, d, later[ok], batches)
    return target


def init_from_policy(net: GraphValueNet, checkpoint: str) -> list[str]:
    """Copy the policy's encoder weights into ``net`` (same sizes); returns the copied names."""
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    own = net.state_dict()
    copied = {k: v for k, v in ckpt["model"].items() if k in own and own[k].shape == v.shape}
    net.load_state_dict(copied, strict=False)
    return sorted(copied)


def _stage_masks(val: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    masks = {}
    for name, rng_ in STAGES:
        if rng_ is None:
            masks[name] = val["phase"] == SETUP_SETTLEMENT
        else:
            masks[name] = (val["phase"] != SETUP_SETTLEMENT) & (val["turn"] >= rng_[0]) & (val["turn"] < rng_[1])
    return masks


@torch.no_grad()
def predict(net, val: dict[str, np.ndarray], batches: _Batches, batch: int = 8192) -> np.ndarray:
    """Values (win 1, loss -1/3) of the rows of ``val``, from a value network or a policy's value head."""
    was = net.training
    net.eval()
    out = np.empty(len(val["outcome"]), dtype=np.float32)
    for i in range(0, len(out), batch):
        b = batches(val, np.arange(i, min(i + batch, len(out))))
        if hasattr(net, "value"):
            v = net.value(b["obs"])
        else:
            mask = torch.ones(len(b["obs"]), NUM_ACTIONS, dtype=torch.bool, device=b["obs"].device)
            v = net(b["obs"], mask)[1]
        out[i:i + len(v)] = v.float().cpu().numpy()
    net.train(was)
    return out


def win_auc(v: np.ndarray, won: np.ndarray) -> float:
    """Chance that a position the agent went on to win is valued above one it lost (0.5: no better
    than a coin flip). It ignores the scale of the values, as the look-ahead does when it compares moves."""
    pos, neg = int(won.sum()), int((~won).sum())
    if pos == 0 or neg == 0:
        return float("nan")
    ranks = np.empty(len(v), dtype=np.float64)
    ranks[np.argsort(v, kind="stable")] = np.arange(1, len(v) + 1)
    return float((ranks[won].sum() - pos * (pos + 1) / 2) / (pos * neg))


def value_report(v: np.ndarray, val: dict[str, np.ndarray]) -> dict:
    """Mean squared error of values ``v`` against the game results, and ``win_auc``, overall and by stage."""
    target = PAYOFF[val["outcome"]]
    se = (v - target) ** 2
    won = val["outcome"] == 0
    rep = {"value_mse": float(se.mean()), "win_auc": win_auc(v, won)}
    for name, m in _stage_masks(val).items():
        rep[f"value_mse[{name}]"] = float(se[m].mean()) if m.any() else float("nan")
        rep[f"win_auc[{name}]"] = win_auc(v[m], won[m])
    return rep


@torch.no_grad()
def _validate(net, val, batches: _Batches, batch: int = 8192) -> dict:
    net.eval()
    ce = vp_se = 0.0
    n = len(val["outcome"])
    for i in range(0, n, batch):
        b = batches(val, np.arange(i, min(i + batch, n)))
        logits, vp = net(b["obs"])
        ce += float(F.cross_entropy(logits, b["outcome"], reduction="sum"))
        vp_se += float(((vp - b["vp"]) ** 2).mean(1).sum())
    net.train()
    return {**value_report(predict(net, val, batches), val), "outcome_loss": ce / n, "vp_mse": vp_se / n}


def train(data: str | Path | list, out: str | Path, size: str = "base", init: str | None = None,
          compare: str | None = None, epochs: int = 4, lr: float = 3e-4, batch: int = 1024,
          vp_coef: float = 1.0, weight_decay: float = 1e-4, val_every: int = 50, seed: int = 0,
          bootstrap: str | None = None, horizon: int = 20, lam: float = 0.5,
          max_rows: int | None = None, device: str = DEVICE) -> dict:
    """Train a ``GraphValueNet`` of ``size`` on the shards in ``data`` (see the module docstring).

    ``compare`` (default: ``init``) is a policy checkpoint whose value head is reported on the
    same held-out positions. ``bootstrap`` is a value network for TD-style targets (``bootstrap_targets``
    with ``horizon`` and ``lam``). ``max_rows`` limits the training rows per epoch (for quick tests).
    """
    dirs = [Path(x) for x in data] if isinstance(data, (list, tuple)) else [Path(data)]
    out = Path(out)
    shards = sorted(p for d in dirs for p in d.glob("shard_*.npz"))
    if not shards:
        raise SystemExit(f"no shards in {[str(d) for d in dirs]}")
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = GraphValueNet(**SIZES[size]).to(device)
    copied = init_from_policy(net, init) if init else []
    net.train()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    batches = _Batches(device)

    # Hold out every `val_every`-th game.
    val_parts, n_train = [], 0
    for path in shards:
        d = _load_shard(path)
        is_val = d["game"] % val_every == 0
        val_parts.append({k: v[is_val] for k, v in d.items()})
        n_train += int((~is_val).sum())
        del d
    val = {k: np.concatenate([p[k] for p in val_parts]) for k in val_parts[0]}
    del val_parts
    per_epoch = min(n_train, max_rows) if max_rows else n_train
    total_steps = max(1, epochs * math.ceil(per_epoch / batch))
    warmup = min(500, total_steps // 10 + 1)

    def lr_at(s: int) -> float:
        if s < warmup:
            return (s + 1) / warmup
        p = min((s - warmup) / max(total_steps - warmup, 1), 1.0)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    soft: dict[str, np.ndarray] = {}
    if bootstrap:
        boot = load_policy(bootstrap, device)
        t_boot, n_rows, n_boot = time.time(), 0, 0
        for path in shards:
            d = _load_shard(path)
            target = bootstrap_targets(d, boot, batches, horizon, lam)
            n_rows += len(target)
            n_boot += int((target.max(1) < 1 - 1e-6).sum())
            soft[str(path)] = target.astype(np.float16)
            del d
        print(f"  {100 * n_boot / max(n_rows, 1):.0f}% of targets partly from {bootstrap}, {horizon} turns later "
              f"(weight {1 - lam:g}; {(time.time() - t_boot) / 60:.1f} min)", flush=True)
        del boot
    compare = compare or init
    baseline = None
    if compare:
        old = load_policy(compare, device)
        baseline = {"checkpoint": compare, **value_report(predict(old, val, batches), val)}
        del old
        torch.cuda.empty_cache() if device == "cuda" else None
    print(f"{out}: {size} network ({sum(p.numel() for p in net.parameters()) / 1e6:.1f}M weights"
          f"{', encoder from ' + init if init else ', from scratch'}), {n_train:,} training rows, "
          f"{len(val['outcome']):,} held out", flush=True)
    if baseline:
        print(f"  old value head on the held-out positions: { {k: round(v, 4) for k, v in baseline.items() if k != 'checkpoint'} }",
              flush=True)
    history: list[dict] = []
    best = math.inf
    step, t0 = 0, time.time()
    for epoch in range(1, epochs + 1):
        sums = {"loss": 0.0, "outcome_loss": 0.0, "vp_mse": 0.0}
        count = seen = 0
        for path in rng.permutation(shards):
            if seen >= per_epoch:
                break
            d = _load_shard(Path(path))
            target = soft.get(str(path))
            idx = np.nonzero(d["game"] % val_every != 0)[0]
            rng.shuffle(idx)
            idx = idx[:per_epoch - seen]
            seen += len(idx)
            for i in range(0, len(idx), batch):
                rows = np.sort(idx[i:i + batch])
                b = batches(d, rows)
                logits, vp = net(b["obs"])
                if target is None:
                    ce = F.cross_entropy(logits, b["outcome"])
                else:
                    t = torch.from_numpy(target[rows].astype(np.float32)).to(device)
                    ce = -(t * F.log_softmax(logits, -1)).sum(-1).mean()
                vp_mse = ((vp - b["vp"]) ** 2).mean()
                loss = ce + vp_coef * vp_mse
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                sched.step()
                step += 1
                for k, v in (("loss", loss), ("outcome_loss", ce), ("vp_mse", vp_mse)):
                    sums[k] += v.detach().item()
                count += 1
            del d
        rec = {"epoch": epoch, **{f"train_{k}": v / max(count, 1) for k, v in sums.items()},
               **_validate(net, val, batches), "minutes": (time.time() - t0) / 60}
        history.append(rec)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}, flush=True)
        ckpt = {"model": net.state_dict(), "model_config": net.config(),
                "value": {"data": [str(d) for d in dirs], "epoch": epoch, "history": history, "size": size,
                          "init": init, "lr": lr, "batch": batch, "vp_coef": vp_coef, "baseline": baseline,
                          "bootstrap": bootstrap, "horizon": horizon if bootstrap else None,
                          "lam": lam if bootstrap else None}}
        torch.save(ckpt, out / "checkpoints" / f"epoch_{epoch}.pt")
        if rec["value_mse"] < best:
            best = rec["value_mse"]
            tmp = out / "checkpoints" / "best.tmp"
            torch.save(ckpt, tmp)
            tmp.replace(out / "checkpoints" / "best.pt")
    best_rec = min(history, key=lambda r: r["value_mse"])
    meta = {"data": [str(d) for d in dirs], "size": size, "config": net.config(), "init": init,
            "weights": sum(p.numel() for p in net.parameters()),
            "encoder_weights_copied": len(copied), "train_rows": n_train, "validation_rows": len(val["outcome"]),
            "epochs": epochs, "lr": lr, "batch": batch, "vp_coef": vp_coef, "best_epoch": best_rec["epoch"],
            "bootstrap": bootstrap, "horizon": horizon if bootstrap else None, "lam": lam if bootstrap else None,
            "best": best_rec, "baseline": baseline, "history": history,
            "generation": [json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else None
                           for d in dirs]}
    (out / "value.json").write_text(json.dumps(meta, indent=1))
    if baseline:
        print(f"best epoch {best_rec['epoch']}: value error {best_rec['value_mse']:.4f} "
              f"vs the old value head's {baseline['value_mse']:.4f}")
    return meta


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--checkpoint", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--games", type=int, default=3_000_000)
    g.add_argument("--hours", type=float, default=1e9)
    g.add_argument("--explore", type=float, default=0.25)
    g.add_argument("--keep", type=float, default=0.25)
    t = sub.add_parser("train")
    t.add_argument("--data", required=True, nargs="+")
    t.add_argument("--out", required=True)
    t.add_argument("--size", default="base", choices=sorted(SIZES))
    t.add_argument("--init", help="policy checkpoint to copy the encoder from (size base)")
    t.add_argument("--compare", help="policy checkpoint whose value head to report (default: --init)")
    t.add_argument("--epochs", type=int, default=4)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--bootstrap", help="value network for TD-style targets")
    t.add_argument("--horizon", type=int, default=20, help="turns ahead for --bootstrap")
    t.add_argument("--lam", type=float, default=0.5, help="weight of the actual result with --bootstrap")
    t.add_argument("--max-rows", type=int, default=None)
    args = ap.parse_args()
    if args.cmd == "generate":
        generate(args.checkpoint, args.out, args.games, args.explore, args.keep, args.hours)
    else:
        train(args.data, args.out, size=args.size, init=args.init, compare=args.compare, epochs=args.epochs,
              lr=args.lr, bootstrap=args.bootstrap, horizon=args.horizon, lam=args.lam, max_rows=args.max_rows)


if __name__ == "__main__":
    main()
