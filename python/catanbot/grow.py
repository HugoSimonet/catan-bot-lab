"""Copy what the published network knows into a bigger one (plan #4), before more PPO training (phase 3).

    python -m catanbot.grow --teacher runs/distill_r1/checkpoints/latest.pt --out runs/big [--steps 25000]

The current network is small (384 wide, 3 blocks, 1.8M weights), and each training phase has gained less
than the one before, which can mean it is running out of room. PPO from scratch with a bigger network would
take weeks, so the bigger network (``SIZES``) first learns to play like the current one (the teacher) and
then carries on with PPO (``configs/phase3.yaml``).

The teacher plays against tables of three strategy bots (all ten combinations, seats rotated, as in
``catanbot.distill``). With probability ``explore`` a move is sampled from its policy instead of its
favourite, so the student also sees positions after second-choice moves. Every decision goes into a replay
buffer on the GPU: the observation (one byte per feature, ``value.obs_scale``), the legal moves, and the
teacher's move probabilities and value. The student trains on that buffer as it fills: it matches the
teacher's probabilities (cross-entropy, i.e. KL divergence plus a constant) and its value. From
``student_from`` of the way through, the student plays instead (still exploring) and the teacher only labels
the positions, so the student also learns what to do in the positions its own mistakes lead to (DAgger).

Held-out positions (separate games, teacher playing) report how often the student's favourite move is the
teacher's, the KL divergence and the value error. Progress is saved to ``checkpoints/progress.pt`` (a rerun
continues); the finished student is written to ``checkpoints/latest.pt`` only at the end, with ``grow.json``.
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

from catanbot import NUM_ACTIONS, OBS_SIZE
from catanbot.distill import _lineups
from catanbot.env import CatanVecEnv
from catanbot.model import GraphPolicyNet, load_policy
from catanbot.value import obs_scale, quantize

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
#: Seeds far from the evaluation (10M, 20M, 50M), training, distillation (900M) and value (700M) seeds.
GEN_SEED = 600_000_000
#: The bigger network. Most of the cost is in the per-intersection layers (``ent``, ``rounds``), so the
#: global layers grow most: 8.9M weights (5x), about twice the training time per update.
SIZES = {"big": {"hidden": 768, "blocks": 6, "ent": 96, "rounds": 3}}


class _Replay:
    """Ring buffer of labelled positions on the device."""

    def __init__(self, capacity: int, device) -> None:
        self.obs = torch.zeros(capacity, OBS_SIZE, dtype=torch.uint8, device=device)
        self.mask = torch.zeros(capacity, NUM_ACTIONS, dtype=torch.bool, device=device)
        self.probs = torch.zeros(capacity, NUM_ACTIONS, dtype=torch.float16, device=device)
        self.value = torch.zeros(capacity, device=device)
        self.capacity, self.n, self.pos = capacity, 0, 0

    def add(self, obs: torch.Tensor, mask: torch.Tensor, probs: torch.Tensor, value: torch.Tensor) -> None:
        for i in range(0, len(obs), self.capacity):
            o, m, p, v = obs[i:i + self.capacity], mask[i:i + self.capacity], probs[i:i + self.capacity], \
                value[i:i + self.capacity]
            k = len(o)
            idx = (torch.arange(k, device=o.device) + self.pos) % self.capacity
            self.obs[idx], self.mask[idx], self.probs[idx], self.value[idx] = o, m, p.half(), v
            self.pos = (self.pos + k) % self.capacity
            self.n = min(self.n + k, self.capacity)

    def sample(self, batch: int, gen: torch.Generator) -> torch.Tensor:
        return torch.randint(0, self.n, (batch,), device=self.obs.device, generator=gen)


def _losses(student, b: dict[str, torch.Tensor], value_coef: float) -> dict[str, torch.Tensor]:
    logits, v = student(b["obs"], b["mask"])
    logp = F.log_softmax(logits.float(), -1)
    p = b["probs"].float()
    ce = -(p * logp).sum(-1)
    ent = -(p * torch.log(p.clamp(min=1e-12))).sum(-1)
    vloss = (v.float() - b["value"]) ** 2
    return {"loss": ce.mean() + value_coef * vloss.mean(), "kl": (ce - ent).mean(), "value_mse": vloss.mean(),
            "agree": (logits.argmax(-1) == p.argmax(-1)).float().mean()}


class _Player:
    """One table of games: a network plays (with exploration), the teacher labels every decision."""

    def __init__(self, num_envs: int, seed: int, inv_scale: torch.Tensor, scale: np.ndarray) -> None:
        specs, lineups = _lineups(num_envs)
        self.env = CatanVecEnv(specs, lineups, seed=seed)
        self.step = self.env.reset()
        self.inv_scale, self.scale = inv_scale, scale
        self.rng = np.random.default_rng(seed)
        self.games = 0

    @torch.no_grad()
    def play(self, teacher, actor, explore: float, device) -> tuple[torch.Tensor, ...]:
        """One move in every game; returns this step's (obs uint8, mask, teacher probs, teacher value)."""
        q = torch.from_numpy(quantize(self.step.obs, self.scale)).to(device)
        obs = q.float() * self.inv_scale  # exactly the stored observation
        mask = torch.from_numpy(self.step.mask).to(device)
        t_logits, t_value = teacher(obs, mask)
        logits = t_logits if actor is teacher else actor(obs, mask)[0]
        actions = logits.argmax(-1)
        sampled = torch.distributions.Categorical(logits=logits).sample()
        explore_rows = torch.from_numpy(self.rng.random(len(actions)) < explore).to(device)
        actions = torch.where(explore_rows, sampled, actions).cpu().numpy()
        self.step = self.env.step(actions)
        self.games += int(self.step.done.sum())
        return q, mask, torch.softmax(t_logits.float(), -1), t_value.float()


def grow(teacher_path: str, out: str | Path, size: str = "big", steps: int = 25_000, hours: float = 1e9,
         batch: int = 4096, lr: float = 3e-4, value_coef: float = 1.0, explore: float = 0.25,
         student_from: float = 0.5, rows_per_step: int = 1024, capacity: int = 262_144,
         num_envs: int = 512, val_rows: int = 32_768, eval_every: int = 1000, save_every: int = 500,
         seed: int = GEN_SEED, device: str = DEVICE) -> dict:
    """Train a ``SIZES[size]`` network to play like ``teacher_path`` (see the module docstring)."""
    out = Path(out)
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    final = out / "checkpoints" / "latest.pt"
    if final.exists():
        print(f"{final} already exists")
        return json.loads((out / "grow.json").read_text())
    torch.manual_seed(seed)
    teacher = load_policy(teacher_path, device)
    student = GraphPolicyNet(**SIZES[size]).to(device)
    opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=1e-4)
    warmup = min(1000, steps // 10 + 1)

    def lr_at(s: int) -> float:
        if s < warmup:
            return (s + 1) / warmup
        p = min((s - warmup) / max(steps - warmup, 1), 1.0)
        return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * p))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    step, history, seconds, games = 0, [], 0.0, 0
    progress = out / "checkpoints" / "progress.pt"
    if progress.exists():
        ck = torch.load(progress, map_location=device, weights_only=False)
        student.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["sched"])
        step, history, seconds, games = ck["step"], ck["history"], ck["seconds"], ck["games"]
        print(f"resumed {out} at step {step:,}", flush=True)
    student.train()
    scale = obs_scale()
    inv_scale = torch.from_numpy(1.0 / scale).to(device)

    # Held-out positions: separate games, the teacher playing its favourite moves.
    val_player = _Player(num_envs, seed - 1, inv_scale, scale)
    parts = []
    while sum(len(p[0]) for p in parts) < val_rows:
        parts.append(val_player.play(teacher, teacher, 0.0, device))
    val = {k: torch.cat([p[i] for p in parts])[:val_rows] for i, k in enumerate(("obs", "mask", "probs", "value"))}
    del val_player, parts

    @torch.no_grad()
    def validate() -> dict:
        student.eval()
        sums = {"kl": 0.0, "value_mse": 0.0, "agree": 0.0}
        for i in range(0, val_rows, 4096):
            b = {k: v[i:i + 4096] for k, v in val.items()}
            b["obs"] = b["obs"].float() * inv_scale
            for k, v in _losses(student, b, value_coef).items():
                if k in sums:
                    sums[k] += float(v) * len(b["mask"])
        student.train()
        return {k: v / val_rows for k, v in sums.items()}

    # Each (re)start plays new games.
    player = _Player(num_envs, seed + 1_000_003 * (len(history) + 1) + step, inv_scale, scale)
    replay = _Replay(capacity, device)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed + step)
    n_params = sum(p.numel() for p in student.parameters())
    print(f"{out}: {size} network {SIZES[size]} ({n_params / 1e6:.1f}M weights) learns from {teacher_path}; "
          f"{steps:,} steps of {batch} positions, {rows_per_step} new positions per step", flush=True)
    # Fill the buffer a little before the first step.
    while replay.n < 8 * batch:
        replay.add(*player.play(teacher, teacher, explore, device))
    t0 = time.time()
    sums = {"loss": 0.0, "kl": 0.0, "value_mse": 0.0, "agree": 0.0}
    count = 0

    def save(path: Path, extra: dict) -> None:
        tmp = path.with_suffix(".tmp")
        torch.save({"model": student.state_dict(), "model_config": student.config(), **extra}, tmp)
        tmp.replace(path)

    while step < steps and seconds + time.time() - t0 < hours * 3600:
        actor = student if step >= student_from * steps else teacher
        if actor is student:
            student.eval()
        new = 0
        while new < rows_per_step:
            rows = player.play(teacher, actor, explore, device)
            replay.add(*rows)
            new += len(rows[0])
        student.train()
        idx = replay.sample(batch, gen)
        b = {"obs": replay.obs[idx].float() * inv_scale, "mask": replay.mask[idx], "probs": replay.probs[idx],
             "value": replay.value[idx]}
        losses = _losses(student, b, value_coef)
        opt.zero_grad(set_to_none=True)
        losses["loss"].backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        sched.step()
        step += 1
        for k in sums:
            sums[k] += float(losses[k].detach())
        count += 1
        if step % eval_every == 0 or step == steps:
            rec = {"step": step, **{f"train_{k}": v / count for k, v in sums.items()}, **validate(),
                   "games": games + player.games, "minutes": (seconds + time.time() - t0) / 60,
                   "actor": "student" if actor is student else "teacher", "lr": sched.get_last_lr()[0]}
            history.append(rec)
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}, flush=True)
            sums = {k: 0.0 for k in sums}
            count = 0
        if step % save_every == 0 and step < steps:
            save(progress, {"optimizer": opt.state_dict(), "sched": sched.state_dict(), "step": step,
                            "history": history, "seconds": seconds + time.time() - t0,
                            "games": games + player.games})
    seconds += time.time() - t0
    games += player.games
    if step < steps:
        save(progress, {"optimizer": opt.state_dict(), "sched": sched.state_dict(), "step": step,
                        "history": history, "seconds": seconds, "games": games})
        print(f"stopped at the time limit after step {step:,} of {steps:,}; run again to continue", flush=True)
        return {"step": step, "steps": steps, "finished": False}
    meta = {"teacher": teacher_path, "size": size, "config": student.config(), "weights": n_params,
            "steps": steps, "batch": batch, "lr": lr, "value_coef": value_coef, "explore": explore,
            "student_from": student_from, "rows_per_step": rows_per_step, "capacity": capacity,
            "games": games, "hours": seconds / 3600, "final": history[-1] if history else None,
            "history": history, "finished": True}
    save(final, {"grow": meta})
    (out / "grow.json").write_text(json.dumps(meta, indent=1))
    progress.unlink(missing_ok=True)
    print(f"{final}: agrees with the teacher on {100 * meta['final']['agree']:.1f}% of held-out positions, "
          f"KL {meta['final']['kl']:.4f}, value error {meta['final']['value_mse']:.5f} ({seconds / 3600:.1f} h)")
    return meta


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", default="big", choices=sorted(SIZES))
    ap.add_argument("--steps", type=int, default=25_000)
    ap.add_argument("--hours", type=float, default=1e9)
    ap.add_argument("--lr", type=float, default=3e-4)
    args = ap.parse_args()
    grow(args.teacher, args.out, size=args.size, steps=args.steps, hours=args.hours, lr=args.lr)


if __name__ == "__main__":
    main()
