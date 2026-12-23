"""Learning from the look-ahead (expert iteration).

    python -m catanbot.distill generate --checkpoint runs/phase2b/checkpoints/latest.pt \\
        --out data/distill/r1 --games 120000 [--hours 5] [--lookahead tuned]
    python -m catanbot.distill train --init runs/phase2b/checkpoints/latest.pt \\
        --data data/distill/r1 --out runs/distill_r1

``generate``: the agent plays with look-ahead against tables of three strategy
bots (all ten combinations, seats rotated). For every decision the look-ahead
searched it records the observation, the legal moves, the move the look-ahead
chose and the scores of the candidates; it also keeps a sample of the other
decisions. When a game ends, each of its recorded decisions gets the result
(win 1, loss -1/3, draw 0) as a value target. Shards are written as they fill,
and a rerun continues with new games, so an interrupted run loses little.

``train``: fine-tunes the network so that it (1) picks what the look-ahead
picked on searched decisions, (2) keeps its old choices on the others (KL to
the starting network) and (3) predicts the game result with its value head.
2% of games are held out to report agreement and value error.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from catanbot import NUM_ACTIONS
from catanbot.env import CatanVecEnv, policy_code
from catanbot.lookahead import Lookahead, LookaheadConfig
from catanbot.model import load_policy
from catanbot.tournament import STRATEGIES

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SHARD_ROWS = 100_000
#: Seeds far from the evaluation seeds (10M, 20M, 30M, 50M) and training seeds.
GEN_SEED = 900_000_000
FIELDS = ("obs", "mask", "action", "greedy", "searched", "cands", "q", "value", "game")
WIN, LOSS = 1.0, -1.0 / 3.0


def _lineups(num_envs: int) -> tuple[list[str], list[list[int]]]:
    """All ten tables of three strategies, spread over the envs, seats rotated."""
    specs = sorted(STRATEGIES)
    tables = list(itertools.combinations(range(len(specs)), 3))
    lineups = []
    for i in range(num_envs):
        base = [policy_code(0), *tables[i % len(tables)]]
        r = (i // len(tables)) % 4
        lineups.append(base[-r:] + base[:-r] if r else base)
    return specs, lineups


_DTYPES = {"action": np.int16, "greedy": np.int16, "searched": np.bool_, "value": np.float32, "game": np.int32}


def _write_shard(out: Path, index: int, rows: dict[str, list]) -> int:
    arrays = {k: np.stack(v) if k in ("obs", "mask", "cands", "q") else np.asarray(v, dtype=_DTYPES[k])
              for k, v in rows.items()}
    np.savez(out / f"shard_{index:04d}.npz", **arrays)
    return len(arrays["value"])


def generate(checkpoint: str, out: str | Path, games: int, la_cfg: LookaheadConfig, hours: float = 1e9,
             num_envs: int = 512, unsearched_frac: float = 0.1, seed: int = GEN_SEED,
             shard_rows: int = SHARD_ROWS, device: str = DEVICE) -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    meta_path = out / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {
        "checkpoint": checkpoint, "lookahead": asdict(la_cfg), "games": 0, "rows": 0, "searched_rows": 0,
        "shards": 0, "seconds": 0.0, "runs": 0}
    if meta["checkpoint"] != checkpoint or meta["lookahead"] != asdict(la_cfg):
        raise SystemExit(f"{out} holds data from another checkpoint or look-ahead config; use a new --out")
    if meta["games"] >= games:
        print(f"{out}: already {meta['games']:,} games")
        return meta
    run = meta["runs"]
    meta["runs"] += 1
    net = load_policy(checkpoint, device)
    specs, lineups = _lineups(num_envs)
    # Each (re)start plays new games.
    env = CatanVecEnv(specs, lineups, seed=seed + 10_000_000 * run)
    la = Lookahead(net, la_cfg, device, seed=seed + run)
    rng = np.random.default_rng(seed + run)
    all_envs = np.arange(num_envs)
    pending: list[list[tuple]] = [[] for _ in range(num_envs)]
    shard: dict[str, list] = {k: [] for k in FIELDS}
    t0, last_print, before = time.time(), time.time(), meta["seconds"]
    games0 = meta["games"]

    def save_meta() -> None:
        meta["seconds"] = before + time.time() - t0
        meta["lookahead_stats"] = la.stats()
        meta_path.write_text(json.dumps(meta, indent=1))

    step = env.reset()
    while meta["games"] < games and time.time() - t0 < hours * 3600:
        obs_t = torch.from_numpy(step.obs).to(device)
        mask_t = torch.from_numpy(step.mask).to(device)
        with torch.no_grad():
            logits, _ = net(obs_t, mask_t)
        actions = la.choose(env._env, all_envs, logits, step.obs)
        greedy = logits.argmax(-1).cpu().numpy()
        searched = la.last_searched
        keep = searched | (rng.random(num_envs) < unsearched_frac)
        if keep.any():
            idx = np.nonzero(keep)[0]
            obs16 = step.obs[idx].astype(np.float16)
            packed = np.packbits(step.mask[idx], axis=1)
            for j, e in enumerate(idx):
                pending[e].append((obs16[j], packed[j], int(actions[e]), int(greedy[e]), bool(searched[e]),
                                   la.last_cands[e].astype(np.int16), la.last_q[e].astype(np.float16)))
        step = env.step(actions)
        for e in np.nonzero(step.done)[0]:
            seat = int(np.nonzero(step.lineup[e] == policy_code(0))[0][0])
            w = int(step.winner[e])
            value = WIN if w == seat else (0.0 if w == -1 else LOSS)
            for row in pending[e]:
                for k, v in zip(FIELDS[:7], row):
                    shard[k].append(v)
                shard["value"].append(value)
                shard["game"].append(meta["games"])
                meta["searched_rows"] += int(row[4])
            pending[e] = []
            meta["games"] += 1
            if len(shard["value"]) >= shard_rows or meta["games"] >= games:
                meta["rows"] += _write_shard(out, meta["shards"], shard)
                meta["shards"] += 1
                save_meta()
                shard = {k: [] for k in FIELDS}
            if meta["games"] >= games:
                break
        if time.time() - last_print > 600:
            last_print = time.time()
            rate = (meta["games"] - games0) / (time.time() - t0)
            print(f"  {meta['games']:,} games, {meta['rows'] + len(shard['value']):,} rows "
                  f"({3600 * rate:,.0f} games/h)", flush=True)
    if shard["value"]:
        meta["rows"] += _write_shard(out, meta["shards"], shard)
        meta["shards"] += 1
    save_meta()
    print(f"{out}: {meta['games']:,} games, {meta['rows']:,} rows ({meta['searched_rows']:,} searched), "
          f"{meta['seconds'] / 3600:.1f} h")
    return meta


# ----------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------

def _load_shard(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as d:
        return {k: d[k] for k in d.files}


def _batch(d: dict[str, np.ndarray], idx: np.ndarray, device) -> dict[str, torch.Tensor]:
    obs = torch.from_numpy(d["obs"][idx].astype(np.float32)).to(device)
    mask = torch.from_numpy(np.unpackbits(d["mask"][idx], axis=1)[:, :NUM_ACTIONS].astype(bool)).to(device)
    return {"obs": obs, "mask": mask,
            "action": torch.from_numpy(d["action"][idx].astype(np.int64)).to(device),
            "greedy": torch.from_numpy(d["greedy"][idx].astype(np.int64)).to(device),
            "searched": torch.from_numpy(d["searched"][idx]).to(device),
            "value": torch.from_numpy(d["value"][idx].astype(np.float32)).to(device),
            "cands": torch.from_numpy(d["cands"][idx].astype(np.int64)).to(device),
            "q": torch.from_numpy(d["q"][idx].astype(np.float32)).to(device)}


def soft_target(old_logp: torch.Tensor, cands: torch.Tensor, q: torch.Tensor, tau: float) -> torch.Tensor:
    """The old policy tilted towards the candidates the look-ahead scored higher.

    Each candidate's log-probability moves by (its score - the prior-weighted mean
    score) / ``tau``; moves that weren't candidates keep their old probability
    relative to each other. Small, noisy score differences change little, large
    ones a lot (as in Gumbel MuZero's policy improvement). Unsearched rows (no
    candidates) get the old policy back.
    """
    valid = (cands >= 0) & torch.isfinite(q)
    idx = cands.clamp(min=0)
    prior = old_logp.gather(1, idx).masked_fill(~valid, -torch.inf)
    w = torch.softmax(prior, 1).nan_to_num(0.0)
    q0 = q.nan_to_num(0.0)
    qbar = (w * q0).sum(1, keepdim=True)
    bonus = torch.where(valid, (q0 - qbar) / tau, torch.zeros_like(q0))
    return torch.softmax(old_logp.scatter_add(1, idx, bonus), -1)


def _losses(net, old, b: dict[str, torch.Tensor], kl_coef: float, value_coef: float,
            tau: float | None = None) -> dict[str, torch.Tensor]:
    logits, v = net(b["obs"], b["mask"])
    logp = F.log_softmax(logits.float(), -1)
    with torch.no_grad():
        old_logits, _ = old(b["obs"], b["mask"])
        old_logp = F.log_softmax(old_logits.float(), -1)
    s = b["searched"].float()
    if tau is None:  # the look-ahead's choice
        ce = -logp.gather(1, b["action"][:, None])[:, 0]
    else:
        ce = -(soft_target(old_logp, b["cands"], b["q"], tau) * logp).sum(-1)
    kl = (old_logp.exp() * (old_logp - logp)).sum(-1)
    vloss = (v.float() - b["value"]) ** 2
    n = len(s)
    policy = (s * ce).sum() / n + kl_coef * ((1 - s) * kl).sum() / n
    return {"loss": policy + value_coef * vloss.mean(), "ce": (s * ce).sum() / s.sum().clamp(min=1),
            "kl": ((1 - s) * kl).sum() / (1 - s).sum().clamp(min=1), "value_mse": vloss.mean()}


@torch.no_grad()
def _validate(net, val: dict[str, np.ndarray], device, batch: int = 4096) -> dict:
    net.eval()
    agree = searched = keep = unsearched = 0
    se = 0.0
    for i in range(0, len(val["value"]), batch):
        b = _batch(val, np.arange(i, min(i + batch, len(val["value"]))), device)
        logits, v = net(b["obs"], b["mask"])
        top = logits.argmax(-1)
        s = b["searched"]
        agree += int((top == b["action"])[s].sum())
        searched += int(s.sum())
        keep += int((top == b["greedy"])[~s].sum())
        unsearched += int((~s).sum())
        se += float(((v.float() - b["value"]) ** 2).sum())
    net.train()
    return {"agree_with_lookahead": agree / max(searched, 1), "keeps_old_choice": keep / max(unsearched, 1),
            "value_mse": se / max(len(val["value"]), 1), "rows": len(val["value"])}


def train(init: str, data: str | Path, out: str | Path, epochs: int = 3, lr: float = 5e-5, batch: int = 2048,
          kl_coef: float = 1.0, value_coef: float = 0.5, val_every: int = 50, seed: int = 0,
          tau: float | None = None, device: str = DEVICE) -> dict:
    """``data`` is one folder of shards or a list of them; ``tau`` switches to soft targets (``soft_target``)."""
    dirs = [Path(x) for x in data] if isinstance(data, (list, tuple)) else [Path(data)]
    out = Path(out)
    shards = sorted(p for d in dirs for p in d.glob("shard_*.npz"))
    if not shards:
        raise SystemExit(f"no shards in {[str(d) for d in dirs]}")
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = load_policy(init, device)
    net.train()
    old = load_policy(init, device)
    for p in old.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.0)

    # Hold out every `val_every`-th game.
    val_parts, n_train = [], 0
    for path in shards:
        d = _load_shard(path)
        is_val = d["game"] % val_every == 0
        val_parts.append({k: v[is_val] for k, v in d.items()})
        n_train += int((~is_val).sum())
    val = {k: np.concatenate([p[k] for p in val_parts]) for k in val_parts[0]}
    del val_parts
    total_steps = max(1, epochs * math.ceil(n_train / batch))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0 - 0.9 * min(s / total_steps, 1.0))
    history = [{"epoch": 0, **_validate(net, val, device)}]
    print(f"train rows {n_train:,}, validation rows {len(val['value']):,}; before: {history[0]}", flush=True)
    step, t0 = 0, time.time()
    for epoch in range(1, epochs + 1):
        sums = {"loss": 0.0, "ce": 0.0, "kl": 0.0, "value_mse": 0.0}
        count = 0
        for path in rng.permutation(shards):
            d = _load_shard(Path(path))
            idx = np.nonzero(d["game"] % val_every != 0)[0]
            rng.shuffle(idx)
            for i in range(0, len(idx), batch):
                b = _batch(d, np.sort(idx[i:i + batch]), device)
                losses = _losses(net, old, b, kl_coef, value_coef, tau)
                opt.zero_grad(set_to_none=True)
                losses["loss"].backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                sched.step()
                step += 1
                for k in sums:
                    sums[k] += losses[k].detach().item()
                count += 1
            del d
        rec = {"epoch": epoch, **{f"train_{k}": v / max(count, 1) for k, v in sums.items()},
               **_validate(net, val, device), "minutes": (time.time() - t0) / 60}
        history.append(rec)
        print(rec, flush=True)
        ckpt = {"model": net.state_dict(), "model_config": net.config(),
                "distill": {"init": init, "data": [str(d) for d in dirs], "epoch": epoch, "history": history,
                            "lr": lr, "batch": batch, "kl_coef": kl_coef, "value_coef": value_coef,
                            "tau": tau}}
        torch.save(ckpt, out / "checkpoints" / f"epoch_{epoch}.pt")
        tmp = out / "checkpoints" / "latest.tmp"
        torch.save(ckpt, tmp)
        tmp.replace(out / "checkpoints" / "latest.pt")
    meta = {"init": init, "data": [str(d) for d in dirs], "train_rows": n_train, "history": history,
            "tau": tau, "epochs": epochs, "lr": lr, "kl_coef": kl_coef, "value_coef": value_coef,
            "generation": [json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else None
                           for d in dirs]}
    (out / "distill.json").write_text(json.dumps(meta, indent=1))
    return meta


@torch.no_grad()
def policy_shape(checkpoints: dict[str, str], data: str | Path, val_every: int = 50, min_prior: float = 0.005,
                 batch: int = 4096, device: str = DEVICE) -> dict:
    """How each network's move probabilities relate to the search's choices, on the held-out games of ``data``
    (the games ``train`` held out). Rows are mostly searched decisions (``generate`` keeps a sample of the rest).

    Per network: how often its favourite is the search's choice (where the search kept the generating network's
    favourite / where it changed it), the probability it gives the search's choice, its entropy and how many moves
    reach ``min_prior`` (the look-ahead only searches a decision with two such moves)."""
    parts = []
    for p in sorted(Path(data).glob("shard_*.npz")):
        d = _load_shard(p)
        is_val = d["game"] % val_every == 0
        parts.append({k: v[is_val] for k, v in d.items()})
    val = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    n = len(val["value"])
    s_np = val["searched"].astype(bool)
    changed_np = s_np & (val["action"] != val["greedy"])
    out = {"data": str(data), "rows": n, "searched": int(s_np.sum()), "changed": int(changed_np.sum()),
           "min_prior": min_prior, "nets": []}
    for key, path in checkpoints.items():
        net = load_policy(path, device)
        net.eval()
        sums = dict.fromkeys(("agree", "agree_changed", "agree_kept", "p_choice", "p_choice_changed",
                              "entropy", "candidates"), 0.0)
        for i in range(0, n, batch):
            b = _batch(val, np.arange(i, min(i + batch, n)), device)
            logits, _ = net(b["obs"], b["mask"])
            logp = F.log_softmax(logits.float(), -1)
            p = logp.exp()
            s = b["searched"]
            changed = s & (b["action"] != b["greedy"])
            kept = s & (b["action"] == b["greedy"])
            hit = logits.argmax(-1) == b["action"]
            p_choice = p.gather(1, b["action"][:, None])[:, 0]
            sums["agree"] += float(hit[s].sum())
            sums["agree_changed"] += float(hit[changed].sum())
            sums["agree_kept"] += float(hit[kept].sum())
            sums["p_choice"] += float(p_choice[s].sum())
            sums["p_choice_changed"] += float(p_choice[changed].sum())
            sums["entropy"] += float(-(p * torch.where(p > 0, logp, torch.zeros_like(logp))).sum())
            sums["candidates"] += float((p >= min_prior).sum())
        searched, changed_n = max(out["searched"], 1), max(out["changed"], 1)
        kept_n = max(out["searched"] - out["changed"], 1)
        out["nets"].append({"key": key, "checkpoint": path, "agree": sums["agree"] / searched,
                            "agree_changed": sums["agree_changed"] / changed_n,
                            "agree_kept": sums["agree_kept"] / kept_n, "p_choice": sums["p_choice"] / searched,
                            "p_choice_changed": sums["p_choice_changed"] / changed_n,
                            "entropy": sums["entropy"] / max(n, 1), "candidates": sums["candidates"] / max(n, 1)})
        del net
    return out


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--checkpoint", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--games", type=int, default=200_000)
    g.add_argument("--hours", type=float, default=1e9)
    g.add_argument("--lookahead", default="tuned", help="'tuned', 'default' or JSON overrides")
    g.add_argument("--envs", type=int, default=512)
    t = sub.add_parser("train")
    t.add_argument("--init", required=True)
    t.add_argument("--data", required=True, nargs="+")
    t.add_argument("--out", required=True)
    t.add_argument("--epochs", type=int, default=3)
    t.add_argument("--lr", type=float, default=5e-5)
    t.add_argument("--tau", type=float, default=None, help="soft targets with this temperature")
    c = sub.add_parser("shape", help="compare networks' move probabilities with the search's held-out choices")
    c.add_argument("--data", required=True)
    c.add_argument("--checkpoints", required=True, nargs="+", help="key=path pairs")
    c.add_argument("--out", default=None, help="write the result to this JSON file")
    args = ap.parse_args()
    if args.cmd == "generate":
        from catanbot.pipeline import lookahead_from_arg
        generate(args.checkpoint, args.out, args.games, lookahead_from_arg(args.lookahead), args.hours, args.envs)
    elif args.cmd == "shape":
        res = policy_shape(dict(x.split("=", 1) for x in args.checkpoints), args.data)
        print(json.dumps(res, indent=1))
        if args.out:
            Path(args.out).write_text(json.dumps(res, indent=1))
    else:
        train(args.init, args.data, args.out, epochs=args.epochs, lr=args.lr, tau=args.tau)


if __name__ == "__main__":
    main()
