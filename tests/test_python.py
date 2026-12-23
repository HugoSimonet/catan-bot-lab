"""Tests for the Python side: bindings, environment, model, PPO pieces, league."""

import json

import numpy as np
import pytest
import torch

import catanbot as cb
from catanbot.env import CatanVecEnv, policy_code
from catanbot.league import League, Stage
from catanbot.model import PolicyNet
from catanbot.train import Buffer, compute_gae


def test_constants():
    assert cb.NUM_ACTIONS == 252
    assert cb.OBS_SIZE > 1000
    assert "ows" in cb.PRESET_NAMES


def test_tournament_columns_and_one_winner_per_game():
    d = cb.run_rotated(["ows", "road_builder", "dev_rush", "balanced"], [0, 1, 2, 3], 50)
    n = len(d["game_id"])
    assert n == 50 * 4 * 4  # seeds x rotations x seats
    games = d["game_id"].reshape(-1, 4)
    assert (games == games[:, :1]).all()
    wins = d["won"].reshape(-1, 4).sum(1)
    draws = d["draw"].reshape(-1, 4)[:, 0]
    assert ((wins == 1) | (draws == 1)).all()
    # Every bot plays every seat equally often (seat rotation).
    for b in range(4):
        seats = d["seat"][d["bot"] == b]
        assert np.bincount(seats, minlength=4).tolist() == [50] * 4


def test_same_seed_same_result():
    a = cb.run_rotated(["ows", "balanced", "dev_rush", "port_master"], [0, 1, 2, 3], 20, 99)
    b = cb.run_rotated(["ows", "balanced", "dev_rush", "port_master"], [0, 1, 2, 3], 20, 99)
    for k in ("won", "vp", "turns"):
        assert (a[k] == b[k]).all()


def test_custom_json_spec():
    spec = json.loads(dict(cb.presets())["ows"])
    spec["name"] = "ows_variant"
    spec["priority_city"] = 2.0
    assert cb.spec_name(json.dumps(spec)) == "ows_variant"
    d = cb.run_rotated([json.dumps(spec), "balanced", "dev_rush", "road_builder"], [0, 1, 2, 3], 5)
    assert d["bot_names"][0] == "ows_variant"


def test_play_replay_is_consistent():
    r = json.loads(cb.play_replay(["ows", "balanced", "dev_rush", "road_builder"], 7))
    assert r["frames"], "replay has frames"
    assert len(r["topology"]["node_xy"]) == 54
    last = r["frames"][-1]
    if r["winner"] is not None:
        assert last["vp"][r["winner"]] >= 10


def _random_legal(mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = np.empty(len(mask), dtype=np.int64)
    for i, m in enumerate(mask):
        legal = np.flatnonzero(m)
        assert len(legal) >= 2, "forced moves should be auto-played"
        out[i] = rng.choice(legal)
    return out


def test_vec_env_runs_and_reports_games():
    specs = ["random", "balanced"]
    lineups = [[policy_code(0), 0, 1, 0]] * 8
    env = CatanVecEnv(specs, lineups, seed=3)
    env.set_rewards(shaping=0.01)
    step = env.reset()
    assert step.obs.shape == (8, cb.OBS_SIZE)
    assert step.mask.shape == (8, cb.NUM_ACTIONS)
    assert (step.policy == 0).all()
    rng = np.random.default_rng(0)
    finished = 0
    for _ in range(1500):
        step = env.step(_random_legal(step.mask, rng))
        for e in np.flatnonzero(step.done):
            finished += 1
            assert step.winner[e] >= -1
            assert policy_code(0) in step.lineup[e].tolist()
            res = env.last_result(int(e))
            assert len(res["vp"]) == 4
    assert finished > 0


def test_illegal_action_raises():
    env = CatanVecEnv(["random"], [[policy_code(0), 0, 0, 0]], seed=1)
    step = env.reset()
    illegal = int(np.flatnonzero(~step.mask[0])[0])
    with pytest.raises(ValueError):
        env.step(np.array([illegal]))


def test_lineup_needs_a_policy_seat():
    with pytest.raises(ValueError):
        CatanVecEnv(["random"], [[0, 0, 0, 0]])


def test_policy_never_samples_illegal_actions():
    net = PolicyNet(hidden=64, blocks=1)
    obs = torch.randn(32, cb.OBS_SIZE)
    mask = torch.zeros(32, cb.NUM_ACTIONS, dtype=torch.bool)
    for i in range(32):
        mask[i, torch.randperm(cb.NUM_ACTIONS)[:3]] = True
    for _ in range(20):
        a, logp, v = net.act(obs, mask)
        assert mask[torch.arange(32), a].all()
        assert torch.isfinite(logp).all() and torch.isfinite(v).all()


def test_graph_policy_shapes_and_masking():
    from catanbot.model import GraphPolicyNet, load_policy

    net = GraphPolicyNet(hidden=64, blocks=1, ent=16, rounds=1)
    assert sorted(net.action_order.tolist()) == list(range(cb.NUM_ACTIONS))
    env = CatanVecEnv(["balanced"], [[policy_code(0), 0, 0, 0]] * 6, seed=5)
    step = env.reset()
    obs = torch.from_numpy(step.obs)
    mask = torch.from_numpy(step.mask)
    logits, value = net(obs, mask)
    assert logits.shape == (6, cb.NUM_ACTIONS) and value.shape == (6,)
    for _ in range(10):
        a, logp, _ = net.act(obs, mask)
        assert mask[torch.arange(6), a].all()
    # Settlement logits during setup come from the per-node head: changing one
    # node's features must change that node's logit.
    lay = cb.layout()
    off, n, f = lay["nodes"]
    obs2 = obs.clone()
    obs2[:, off + 7 * f + 14] += 1.0  # "buildable" flag of node 7
    l1, _ = net(obs, torch.ones_like(mask))
    l2, _ = net(obs2, torch.ones_like(mask))
    sb = lay["settlement_base"]
    assert not torch.allclose(l1[:, sb + 7], l2[:, sb + 7])


def test_gae_follows_seat_trajectories():
    buf = Buffer(8, torch.device("cpu"))
    # Two interleaved trajectories: A = 0 -> 2 -> end, B = 1 -> 3 -> (cut)
    buf.n = 4
    buf.value[:4] = torch.tensor([0.5, 0.2, 0.6, 0.3])
    buf.reward[:4] = [0.0, 0.0, 1.0, 0.0]
    buf.next[:4] = [2, 3, -1, -2]
    adv, ret, valid = compute_gae(buf, gamma=1.0, lam=1.0)
    assert valid.tolist() == [True, True, True, False]
    assert adv[2] == pytest.approx(1.0 - 0.6)
    assert adv[0] == pytest.approx((0.6 - 0.5) + adv[2])
    assert adv[1] == pytest.approx(0.3 - 0.2)  # bootstraps from the cut transition's value
    assert ret[0] == pytest.approx(1.0)


def test_league_lineups_and_stats():
    names = list(cb.PRESET_NAMES)
    league = League(stages=[Stage(name="s", bots=["ows", "balanced"])],
                    bot_index={n: i for i, n in enumerate(names)}, seed=1)
    for _ in range(50):
        lineup = league.sample_lineup()
        assert lineup.count(policy_code(0)) == 1
        assert all(c == policy_code(0) or names[c] in ("ows", "balanced") for c in lineup)
    lineup = [policy_code(0), names.index("ows"), names.index("balanced"), names.index("ows")]
    for _ in range(100):
        league.record_game(lineup, [10, 5, 6, 7], winner=0)
    assert league.recent_win_rate() == 1.0
    assert league.beat_rate[("bot", "ows")] > 0.5


@pytest.mark.parametrize("options", [
    {"horizon": "decision"},
    {"horizon": "turn"},
    {"turns": 2},
    {"opponent": "policy"},
    {"opponent": "balanced,ows"},
    {"opponent": "actual"},
    {"setup_k": 4, "setup_sims": 1, "past_setup": True},
    {"setup_k": 8, "setup_min_prior": 0.0, "setup_sims": 2, "setup_turns": 3},
    {"tree": True, "tree_wave": 1},
    {"tree": True, "tree_c": 0.25, "halving": 2, "turns": 2},
    {"halving": 1, "setup_sims": 3, "setup_turns": 2},
])
def test_lookahead_plays_legal_moves(options):
    from catanbot.lookahead import Lookahead, LookaheadConfig
    from catanbot.model import GraphPolicyNet

    torch.manual_seed(0)
    net = GraphPolicyNet(hidden=64, blocks=1, ent=16, rounds=1).eval()
    n = 8
    env = CatanVecEnv(["balanced"], [[policy_code(0), 0, 0, 0]] * n, seed=11)
    # threshold > 1: search every decision with at least two plausible moves.
    la = Lookahead(net, LookaheadConfig(k=3, sims=2, threshold=1.01, **options), "cpu", seed=1)
    step = env.reset()
    for _ in range(40):
        obs, mask = torch.from_numpy(step.obs), torch.from_numpy(step.mask)
        with torch.no_grad():
            logits, _ = net(obs, mask)
        actions = la.choose(env._env, np.arange(n), logits, step.obs)
        assert step.mask[np.arange(n), actions].all()
        # The search record matches the rows that were searched.
        assert (la.last_cands[la.last_searched, 0] >= 0).all()
        assert (la.last_cands[~la.last_searched] == -1).all()
        step = env.step(actions)
    assert la.searched > 0


def test_lookahead_splits_big_searches(monkeypatch):
    from catanbot import lookahead
    from catanbot.lookahead import Lookahead, LookaheadConfig
    from catanbot.model import GraphPolicyNet

    torch.manual_seed(0)
    net = GraphPolicyNet(hidden=64, blocks=1, ent=16, rounds=1).eval()
    n = 6
    env = CatanVecEnv(["balanced"], [[policy_code(0), 0, 0, 0]] * n, seed=11)
    cfg = LookaheadConfig(k=3, sims=2, setup_k=5, setup_min_prior=0.0, setup_sims=3)
    # Room for one game's search at a time (3 x 2 futures; the placements' 5 x 3 don't fit at all):
    # every searched game gets its own call.
    monkeypatch.setattr(lookahead, "MAX_ROLLOUTS", 6)
    la = Lookahead(net, cfg, "cpu", seed=1)
    step = env.reset()
    for _ in range(10):
        with torch.no_grad():
            logits, _ = net(torch.from_numpy(step.obs), torch.from_numpy(step.mask))
        actions = la.choose(env._env, np.arange(n), logits, step.obs)
        assert step.mask[np.arange(n), actions].all()
        step = env.step(actions)
    assert la.searched > n and la.calls == la.searched


def test_distill_generates_and_trains(tmp_path):
    from catanbot.distill import generate, train
    from catanbot.lookahead import LookaheadConfig
    from catanbot.model import GraphPolicyNet, load_policy

    torch.manual_seed(0)
    net = GraphPolicyNet(hidden=32, blocks=1, ent=8, rounds=1)
    init = tmp_path / "init.pt"
    torch.save({"model": net.state_dict(), "model_config": net.config()}, init)
    data = tmp_path / "data"
    meta = generate(str(init), data, games=3, la_cfg=LookaheadConfig(k=2, sims=1), num_envs=3, device="cpu",
                    shard_rows=200)
    assert meta["games"] >= 3 and meta["rows"] > 0 and meta["searched_rows"] > 0
    with np.load(next(data.glob("shard_*.npz"))) as d:
        assert np.isclose(d["value"][:, None], [1.0, 0.0, -1 / 3]).any(1).all()
        assert d["obs"].dtype == np.float16
    # A rerun with enough games does nothing; a different config is refused.
    assert generate(str(init), data, games=3, la_cfg=LookaheadConfig(k=2, sims=1), num_envs=3,
                    device="cpu")["games"] == meta["games"]
    with pytest.raises(SystemExit):
        generate(str(init), data, games=5, la_cfg=LookaheadConfig(k=3, sims=1), num_envs=3, device="cpu")
    out = tmp_path / "run"
    res = train(str(init), data, out, epochs=1, batch=64, val_every=3, device="cpu")
    assert len(res["history"]) == 2
    trained = load_policy(str(out / "checkpoints" / "latest.pt"))
    assert sum(p.numel() for p in trained.parameters()) == sum(p.numel() for p in net.parameters())
    # Soft targets, and several rounds' data at once.
    res = train(str(init), [data, data], tmp_path / "soft", epochs=1, batch=64, val_every=3, tau=0.1, device="cpu")
    assert res["tau"] == 0.1 and res["train_rows"] == 2 * meta["rows"] - res["history"][0]["rows"]
    # The generating network's favourite is the search's choice exactly where the search kept it.
    from catanbot.distill import policy_shape
    shape = policy_shape({"before": str(init), "after": str(out / "checkpoints" / "latest.pt")}, data,
                         val_every=3, device="cpu")
    before, after = shape["nets"]
    assert shape["searched"] > 0 and shape["searched"] <= shape["rows"]
    assert before["agree_kept"] == pytest.approx(1.0)
    assert before["agree"] == pytest.approx(1 - shape["changed"] / shape["searched"])
    assert before["agree"] == pytest.approx(res["history"][0]["agree_with_lookahead"])
    assert 0 < after["p_choice"] <= 1 and after["candidates"] >= 1 and after["entropy"] >= 0


def test_soft_target_tilts_towards_better_candidates():
    from catanbot.distill import soft_target

    old = torch.log_softmax(torch.tensor([[2.0, 1.0, 0.0, -1e9], [2.0, 1.0, 0.0, -1e9]]), -1)
    cands = torch.tensor([[0, 1, -1], [-1, -1, -1]])
    q = torch.tensor([[0.0, 0.1, float("nan")], [float("nan")] * 3])
    t = soft_target(old, cands, q, 0.05)
    assert t[0, 1] > t[0, 0] and torch.isclose(t[0].sum(), torch.tensor(1.0))
    assert torch.allclose(t[1], old[1].exp())  # no candidates: the old policy
    assert t[0, 3] < 1e-6  # illegal moves stay impossible



def _fake_evaluate(calls, win_rates):
    """Stand-in for evaluate.evaluate: records the look-ahead settings, returns a fixed win rate."""
    from types import SimpleNamespace

    def evaluate(net, table, games, num_envs, device, lookahead=None, seed=0):
        calls.append(lookahead)
        wr = win_rates(lookahead)
        return SimpleNamespace(games=games, win_rate=wr, ci_low=wr - 0.01, ci_high=wr + 0.01, avg_vp=8.0,
                               opponent_win_rate={}, seat_win_rate=[wr] * 4, seconds=1.0, lookahead={},
                               line=lambda: "fake")
    return evaluate


def test_tune_combines_only_different_settings(tmp_path, monkeypatch):
    from catanbot import pipeline

    calls = []
    rates = {(2, 0.0, 0.005): 0.40, (2, 0.01, 0.005): 0.43, (2, 0.04, 0.005): 0.42, (2, 0.0, 0.002): 0.41}
    monkeypatch.setattr(pipeline, "load_policy", lambda *a, **k: None)
    monkeypatch.setattr(pipeline, "evaluate", _fake_evaluate(
        calls, lambda c: rates.get((c.turns, c.margin, c.min_prior), 0.45 if c.opponent == "balanced" else 0.5)))
    variants = [("base", "base", {}), ("m1", "m1", {"margin": 0.01}), ("m4", "m4", {"margin": 0.04}),
                ("wide", "wide", {"min_prior": 0.002}), ("actual", "actual", {"opponent": "actual"})]
    out = pipeline.tune_lookahead("ckpt", 64, variants=variants, base={"turns": 2}, path=tmp_path / "t.json")
    combined = out["variants"][-1]
    # m1 and m4 change the same setting: only the better one is combined (with wide).
    assert combined["key"] == "combined" and combined["overrides"] == {"turns": 2, "margin": 0.01, "min_prior": 0.002}
    # The ceiling test is measured but never chosen, even when it wins.
    assert out["variants"][4]["diagnostic"] and out["chosen"]["key"] == "combined"
    # A rerun reuses everything.
    n = len(calls)
    pipeline.tune_lookahead("ckpt", 64, variants=variants, base={"turns": 2}, path=tmp_path / "t.json")
    assert len(calls) == n


def test_tune_reuses_settings_measured_by_any_tuning_run(tmp_path, monkeypatch):
    from catanbot import pipeline

    calls = []
    rates = {(None, None): 0.44, (12, None): 0.45, (None, 64): 0.46, (12, 64): 0.455}
    monkeypatch.setattr(pipeline, "load_policy", lambda *a, **k: None)
    monkeypatch.setattr(pipeline, "evaluate", _fake_evaluate(calls, lambda c: rates[(c.setup_k, c.setup_sims)]))
    base = {"turns": 2, "margin": 0.02}
    earlier = tmp_path / "r1.json"
    earlier.write_text(json.dumps({"checkpoint": "ckpt", "requested_games": 64, "seed": 1, "variants": [
        {"key": "margin", "label": "margin", "overrides": base, "change": {"margin": 0.02}, "win_rate": 0.44}]}))
    monkeypatch.setattr(pipeline, "TUNED", {"tuned_r1": earlier, "tuned_open": tmp_path / "open.json"})
    variants = [("base", "base", {}), ("wide", "wide", {"setup_k": 12}), ("sims", "sims", {"setup_sims": 64}),
                ("both", "both", {"setup_k": 12, "setup_sims": 64})]
    out = pipeline.tune_lookahead("ckpt", 64, seed=1, variants=variants, base=base, path=tmp_path / "open.json")
    # The base was measured by the earlier run; "combined" (wide + sims) is the same as "both".
    assert [c.setup_k for c in calls] == [12, None, 12] and [c.setup_sims for c in calls] == [None, 64, 64]
    assert out["variants"][0]["key"] == "base" and out["variants"][0]["change"] == {}
    combined = out["variants"][-1]
    assert combined["key"] == "combined" and combined["win_rate"] == 0.455
    assert out["chosen"]["key"] == "sims"
    # Other games or seeds are never reused.
    calls.clear()
    pipeline.tune_lookahead("ckpt", 64, seed=2, variants=variants[:1], base=base, path=tmp_path / "other.json")
    assert len(calls) == 1


def test_improvements_resolves_lookahead_settings(tmp_path, monkeypatch):
    from catanbot import pipeline

    res = tmp_path / "results"
    res.mkdir()
    for f in ("tournament.json",):
        (res / f).write_text((pipeline.RESULTS / f).read_text())
    (res / "tuned_r1.json").write_text(json.dumps({"chosen": {"overrides": {"turns": 2, "margin": 0.02}}}))
    ckpt = tmp_path / "net.pt"
    ckpt.write_text("")
    spec = tmp_path / "spec.yaml"
    spec.write_text(f"games: 40\nseed: 5\nsteps:\n"
                    f"  - {{key: alone, label: alone, checkpoint: '{ckpt.as_posix()}'}}\n"
                    f"  - {{key: la, label: la, checkpoint: '{ckpt.as_posix()}', lookahead: {{}}}}\n"
                    f"  - {{key: r1, label: r1, checkpoint: '{ckpt.as_posix()}', lookahead: tuned_r1}}\n"
                    f"  - {{key: missing, label: missing, checkpoint: '{ckpt.as_posix()}', lookahead: tuned}}\n")
    calls = []
    monkeypatch.setattr(pipeline, "RESULTS", res)
    monkeypatch.setattr(pipeline, "TUNED", {"tuned": res / "none.json", "tuned_r1": res / "tuned_r1.json"})
    monkeypatch.setattr(pipeline, "load_policy", lambda *a, **k: None)
    monkeypatch.setattr(pipeline, "evaluate", _fake_evaluate(calls, lambda c: 0.4))
    out = pipeline.improvements(str(spec))
    assert [s["key"] for s in out["steps"]] == ["alone", "la", "r1"]  # no "tuned" settings yet: skipped
    assert calls[0] is None and calls[1].margin == 0.0 and (calls[2].turns, calls[2].margin) == (2, 0.02)


def test_evaluation_resumes_after_an_interruption(tmp_path, monkeypatch):
    from catanbot import pipeline
    from catanbot.lookahead import LookaheadConfig

    res = tmp_path / "results"
    res.mkdir()
    (res / "tournament.json").write_text((pipeline.RESULTS / "tournament.json").read_text())
    calls = []
    fake = _fake_evaluate(calls, lambda c: 0.4)

    def evaluate(net, table, *a, **k):
        if len(calls) == 3 and not resumed:
            raise KeyboardInterrupt  # e.g. the PC restarts
        return fake(net, table, *a, **k)

    monkeypatch.setattr(pipeline, "RESULTS", res)
    monkeypatch.setattr(pipeline, "load_policy", lambda *a, **k: None)
    monkeypatch.setattr(pipeline, "evaluate", evaluate)
    monkeypatch.setattr(pipeline, "_baseline", lambda bot, table, n, seed: {"bot": bot, "win_rate": 0.3})
    la = LookaheadConfig(turns=2, margin=0.02)
    resumed = False
    with pytest.raises(KeyboardInterrupt):
        pipeline.evaluate_checkpoint("ckpt", 40, la, seed=5)
    assert len(json.loads((res / "evaluation_partial.json").read_text())["rows"]) == 3
    resumed = True
    rows = pipeline.evaluate_checkpoint("ckpt", 40, la, seed=5)
    assert len(rows) == 10 and len(calls) == 10  # 3 before the interruption + the 7 left
    assert not (res / "evaluation_partial.json").exists() and (res / "evaluation.json").exists()
    # Different settings start over.
    pipeline.evaluate_checkpoint("ckpt", 40, LookaheadConfig(turns=2), seed=5)
    assert len(calls) == 20


def test_observations_fit_one_byte_exactly():
    from catanbot.distill import _lineups
    from catanbot.value import obs_scale, quantize

    scale = obs_scale()
    specs, lineups = _lineups(8)
    env = CatanVecEnv(specs, lineups, seed=3)  # the policy's seat plays random legal moves
    step = env.reset()
    rng = np.random.default_rng(0)
    seen = []
    for _ in range(300):
        seen.append(step.obs.copy())
        legal = [np.nonzero(m)[0] for m in step.mask]
        step = env.step(np.array([rng.choice(l) for l in legal]))
    obs = np.concatenate(seen)
    q = quantize(obs, scale)
    assert q.dtype == np.uint8
    # The same observations, up to float rounding (obs.rs adds some features up in fractions).
    assert np.abs(q.astype(np.float32) / scale - obs).max() < 1e-6
    with pytest.raises(ValueError):
        quantize(obs + 0.3, scale)


def test_win_auc():
    from catanbot.value import win_auc

    won = np.array([True, False, True, False])
    assert win_auc(np.array([0.9, 0.1, 0.8, 0.2]), won) == 1.0
    assert win_auc(np.array([0.1, 0.9, 0.2, 0.8]), won) == 0.0
    assert win_auc(np.array([0.9, 0.8, 0.1, 0.2]), won) == 0.5


def test_value_net_generates_trains_and_scores_futures(tmp_path, monkeypatch):
    from catanbot import pipeline, value
    from catanbot.lookahead import Lookahead, LookaheadConfig
    from catanbot.model import GraphPolicyNet, GraphValueNet, load_policy
    from catanbot.value import generate, init_from_policy, train

    torch.manual_seed(0)
    pol = GraphPolicyNet(hidden=32, blocks=1, ent=8, rounds=1)
    init = tmp_path / "init.pt"
    torch.save({"model": pol.state_dict(), "model_config": pol.config()}, init)
    data = tmp_path / "data"
    meta = generate(str(init), data, games=4, num_envs=4, keep=1.0, device="cpu", shard_rows=100)
    assert meta["games"] >= 4 and meta["rows"] > 0
    with np.load(next(data.glob("shard_*.npz"))) as d:
        assert d["obs"].dtype == np.uint8 and set(np.unique(d["outcome"])) <= {0, 1, 2, 3, 4}
        assert (d["vp"][d["outcome"] < 4].max(1) >= 10).all()  # somebody reached 10 points
    with pytest.raises(SystemExit):
        generate(str(init), data, games=8, num_envs=4, keep=0.5, device="cpu")

    # Starting from a policy copies its encoder: the same global vector and intersection embeddings.
    small = {"hidden": 32, "blocks": 1, "ent": 8, "rounds": 1, "head": 16}
    vnet = GraphValueNet(**small)
    assert "embed.0.weight" in init_from_policy(vnet, str(init))
    obs = torch.rand(5, cb.OBS_SIZE)
    with torch.no_grad():
        for a, b in zip(vnet._encode(obs), pol._encode(obs)):
            assert torch.allclose(a, b)

    monkeypatch.setitem(value.SIZES, "tiny", small)
    runs = []
    for key, kw in (("ft", {"init": str(init)}), ("scratch", {})):
        res = train(data, tmp_path / key, size="tiny", epochs=2, batch=32, val_every=2, device="cpu", **kw)
        assert len(res["history"]) == 2
        assert (tmp_path / key / "checkpoints" / "best.pt").exists()
        runs.append((key, key, tmp_path / key))
    v = load_policy(str(tmp_path / "ft" / "checkpoints" / "best.pt"))
    assert isinstance(v, GraphValueNet)
    with torch.no_grad():
        values = v.value(obs)
    assert ((values >= -1 / 3 - 1e-6) & (values <= 1 + 1e-6)).all()

    # The chooser writes the look-ahead settings: the current ones, scored by the best network.
    res = tmp_path / "results"
    res.mkdir()
    (res / "open2.json").write_text(json.dumps({"chosen": {"overrides": {"turns": 2, "setup_sims": 64}}}))
    monkeypatch.setattr(pipeline, "TUNED", {"tuned_open2": res / "open2.json", "tuned_value": res / "value.json"})
    monkeypatch.setattr(pipeline, "VALUE_NET", res / "value.json")
    out = pipeline.choose_value_net(runs)
    best = min(out["nets"], key=lambda r: r["best"]["value_mse"])
    assert out["chosen"]["overrides"] == {"turns": 2, "setup_sims": 64, "value_net": best["path"]}
    la_cfg = pipeline.tuned_lookahead("tuned_value")
    assert la_cfg.value_net == best["path"] and la_cfg.setup_sims == 64
    # TD-style targets from a value network, compared with the policy's own value head.
    res = train(data, tmp_path / "td", size="tiny", epochs=1, batch=32, val_every=2, compare=str(init),
                bootstrap=best["path"], horizon=4, device="cpu")
    assert res["bootstrap"] == best["path"] and res["baseline"]["value_mse"] >= 0
    # A network that doesn't beat the policy's own value head on the held-out games isn't used.
    meta = json.loads((tmp_path / "td" / "value.json").read_text())
    meta["baseline"]["value_mse"] = 0.0
    (tmp_path / "td" / "value.json").write_text(json.dumps(meta))
    out = pipeline.choose_value_net([("td", "td", tmp_path / "td"), *runs])
    assert out["chosen"]["key"] == "own" and out["chosen"]["overrides"] == {"turns": 2, "setup_sims": 64}

    # The look-ahead scores its futures with the value network.
    n = 4
    env = CatanVecEnv(["balanced"], [[policy_code(0), 0, 0, 0]] * n, seed=11)
    la = Lookahead(pol.eval(), LookaheadConfig(k=3, sims=2, value_net=best["path"]), "cpu", seed=1)
    assert isinstance(la.scorer, GraphValueNet)
    scored = []
    original = la.scorer.value
    la.scorer.value = lambda o: scored.append(len(o)) or original(o)
    step = env.reset()
    for _ in range(10):
        with torch.no_grad():
            logits, _ = pol(torch.from_numpy(step.obs), torch.from_numpy(step.mask))
        actions = la.choose(env._env, np.arange(n), logits, step.obs)
        assert step.mask[np.arange(n), actions].all()
        step = env.step(actions)
    assert la.searched > 0 and sum(scored) > 0


def test_bootstrap_targets_look_ahead_in_the_same_game():
    from catanbot.value import _Batches, bootstrap_targets

    class Fixed(torch.nn.Module):  # predicts "next player wins" for every position
        def forward(self, obs, mask=None):
            logits = torch.full((len(obs), 5), -30.0)
            logits[:, 1] = 30.0
            return logits, torch.zeros(len(obs), 4)

    n = 5
    d = {"obs": np.zeros((n, cb.OBS_SIZE), dtype=np.uint8), "vp": np.zeros((n, 4), dtype=np.int8),
         "outcome": np.array([0, 0, 0, 3, 3], dtype=np.int8), "game": np.array([7, 7, 7, 8, 8], dtype=np.int32),
         "turn": np.array([30, 0, 10, 5, 12], dtype=np.int16), "phase": np.zeros(n, dtype=np.int8)}
    t = bootstrap_targets(d, Fixed(), _Batches("cpu"), horizon=20, lam=0.25)
    # Game 7: turns 0 and 10 look ahead to turn 30; turn 30 has nothing later. Game 8 never reaches 20 turns later.
    np.testing.assert_allclose(t[1], [0.25, 0.75, 0, 0, 0], atol=1e-6)
    np.testing.assert_allclose(t[2], [0.25, 0.75, 0, 0, 0], atol=1e-6)
    np.testing.assert_allclose(t[0], [1, 0, 0, 0, 0])
    np.testing.assert_allclose(t[3:], [[0, 0, 0, 1, 0]] * 2)


def test_greedy_tree_search_plays_like_the_lookahead():
    """With no exploration the tree search picks the policy's favourite everywhere: the plain look-ahead."""
    from catanbot.lookahead import Lookahead, LookaheadConfig
    from catanbot.model import GraphPolicyNet

    torch.manual_seed(0)
    net = GraphPolicyNet(hidden=64, blocks=1, ent=16, rounds=1).eval()
    n = 8
    plain = LookaheadConfig(k=3, sims=3, turns=2)
    greedy = LookaheadConfig(k=3, sims=3, turns=2, tree=True, tree_c=0.0, tree_fpu=1e9, tree_wave=2)
    envs = [CatanVecEnv(["balanced"], [[policy_code(0), 0, 0, 0]] * n, seed=5) for _ in range(2)]
    las = [Lookahead(net, cfg, "cpu", seed=3) for cfg in (plain, greedy)]
    steps = [e.reset() for e in envs]
    for _ in range(30):
        acts = []
        for e, la, st in zip(envs, las, steps):
            with torch.no_grad():
                logits, _ = net(torch.from_numpy(st.obs), torch.from_numpy(st.mask))
            acts.append(la.choose(e._env, np.arange(n), logits, st.obs))
        assert (acts[0] == acts[1]).all()
        np.testing.assert_allclose(las[0].last_q, las[1].last_q, atol=1e-5)
        steps = [e.step(a) for e, a in zip(envs, acts)]
    assert las[1].searched > 0 and las[1].tree_nodes > 0


def test_halving_keeps_the_favourite_and_the_better_half():
    from catanbot.lookahead import halve

    q = np.array([[0.1, 0.5, 0.3, 0.2, 0.4, -np.inf],
                  [0.9, 0.1, 0.2, -np.inf, -np.inf, -np.inf],
                  [0.0, 0.3, -np.inf, -np.inf, -np.inf, -np.inf]])
    alive = np.isfinite(q)
    out = halve(q, alive)
    # Five in: the favourite and the two best others (0.5, 0.4). Three in: the favourite and the best other.
    assert out[0].tolist() == [True, True, False, False, True, False]
    assert out[1].tolist() == [True, False, True, False, False, False]
    assert out[2].tolist() == [True, True, False, False, False, False]
    assert halve(q, out)[0].tolist() == [True, True, False, False, False, False]


def test_grow_copies_a_teacher_into_a_bigger_network(tmp_path, monkeypatch):
    from catanbot import grow
    from catanbot.model import GraphPolicyNet, load_policy

    torch.manual_seed(0)
    teacher = GraphPolicyNet(hidden=32, blocks=1, ent=8, rounds=1)
    path = tmp_path / "teacher.pt"
    torch.save({"model": teacher.state_dict(), "model_config": teacher.config()}, path)
    monkeypatch.setitem(grow.SIZES, "big", {"hidden": 48, "blocks": 2, "ent": 8, "rounds": 2})
    kw = dict(steps=8, batch=64, rows_per_step=32, num_envs=8, capacity=1024, val_rows=64, eval_every=2,
              save_every=2, device="cpu")
    # Stopped by the time limit, then continued.
    out = tmp_path / "big"
    assert not grow.grow(str(path), out, hours=0.0, **kw)["finished"]
    assert (out / "checkpoints" / "progress.pt").exists() and not (out / "checkpoints" / "latest.pt").exists()
    meta = grow.grow(str(path), out, **kw)
    assert meta["finished"] and meta["history"][-1]["step"] == 8
    assert {h["actor"] for h in meta["history"]} == {"teacher", "student"}
    net = load_policy(str(out / "checkpoints" / "latest.pt"))
    assert net.config()["hidden"] == 48
    assert not (out / "checkpoints" / "progress.pt").exists()
