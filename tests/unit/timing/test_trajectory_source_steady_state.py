"""Tests for agentic replay's `--trajectory-start-mode steady-state` (timing/trajectory_source.py).

Every test builds synthetic dataset metadata, so no server, tokenizer or dataset cache is needed.
"""
import collections
import json

import numpy as np

from aiperf.common.models.dataset_models import ConversationMetadata, DatasetMetadata, TurnMetadata
from aiperf.dataset.dataset_samplers import SequentialSampler
from aiperf.timing.trajectory_source import TrajectorySource


def conv(cid, turns):
    """turns: list of (timestamp_ms, delay_ms, api_time_ms, max_tokens)."""
    return ConversationMetadata(conversation_id=cid, turns=[
        TurnMetadata(timestamp_ms=t, delay_ms=d, api_time_ms=a, max_tokens=m) for t, d, a, m in turns])


def metadata(convs):
    return DatasetMetadata(conversations=convs, sampling_strategy="sequential", has_timing_data=True)


def source(convs, c, mode="steady-state", seed=7, **kw):
    md = metadata(convs)
    return TrajectorySource(dataset_metadata=md, dataset_sampler=SequentialSampler([x.conversation_id for x in convs]),
                            concurrency=c, random_seed=seed, start_mode=mode, allow_dataset_wrap=True,
                            cache_bust_enabled=True, **kw)


def chain(cid, n, gen_ms, gap_ms, t0=0.0, max_tokens=100):
    """n turns, each `gen_ms` long (recorded api_time), separated by `gap_ms` of idle time."""
    turns, t = [], t0
    for k in range(n):
        turns.append((t, 0.0 if k == 0 else gap_ms, gen_ms, max_tokens))
        t += gen_ms + gap_ms
    return conv(cid, turns)


def root_next(t):
    """Next turn of the lane's root stream; 0 marks a fresh session (the instant fell in a trace's final turn)."""
    return next(s for s in t.snapshot.states if s.conversation_id == t.conversation_id).next_turn_index


def test_length_bias():
    # Two traces: B replays 9x as long as A, so 90% of lanes should be in B. A draw inside a trace's final turn
    # (1/4 of each trace here) starts a fresh sampler-drawn session instead, so count the other lanes.
    convs = [chain("A", 4, 1000.0, 0.0), chain("B", 4, 9000.0, 0.0)]
    src = source(convs, 4000)
    mid = [t for t in src.trajectories if root_next(t) >= 1]
    frac_b = sum(t.conversation_id == "B" for t in mid) / len(mid)
    assert abs(frac_b - 0.9) < 0.02, frac_b
    frac_fresh = 1 - len(mid) / len(src.trajectories)
    assert abs(frac_fresh - 0.25) < 0.03, frac_fresh
    # ratio mode draws traces from the sampler: 50/50 with the sequential sampler
    src = source(convs, 4000, mode="ratio")
    frac_b = sum(t.conversation_id == "B" for t in src.trajectories) / len(src.trajectories)
    assert abs(frac_b - 0.5) < 0.01, frac_b


def test_instant_mapping_and_cap():
    # One trace: turn 0 generates 100 ms, an idle gap of 900 s capped at 300 s, then turn 1 generates 100 s.
    # Timeline: gen0 0.1 s | gap1 300 s | gen1 100 s = 400.1 s.
    convs = [conv("T", [(0.0, 0.0, 100.0, 10), (900100.0, 900000.0, 100000.0, 10)]), chain("F", 3, 1000.0, 0.0,
                                                                                           t0=5e6)]
    # make "T" dominate: "F" is short (3 s), so almost all lanes land in T
    src = source(convs, 6000, trace_idle_gap_cap_seconds=300)
    kinds = collections.Counter()
    for t in src.trajectories:
        root = next(s for s in t.snapshot.states if s.conversation_id == t.conversation_id)
        if root.next_turn_index == 0:
            # fresh session: its first turn fires after the rest of the final turn it replaced (<= 100 s)
            assert 0.0 <= root.next_dispatch_offset_ms <= 100000.0 + 1e-6, root.next_dispatch_offset_ms
            kinds["fresh"] += 1
            continue
        if t.conversation_id == "T":
            assert root.next_turn_index == 1, root.next_turn_index
            # residual before turn 1 is at most the capped gap (300 s) + rest of turn 0 (0.1 s)
            assert 0.0 <= root.next_dispatch_offset_ms <= 300100.0 + 1e-6, root.next_dispatch_offset_ms
            kinds["gap" if root.next_dispatch_offset_ms <= 300000.0 else "in0"] += 1
        else:
            kinds["F"] += 1
    n = len(src.trajectories)
    # shares of lane time: gen0 0.1/403.1, gap 300/403.1, gen1 (final: fresh session) 100/403.1, F 3/403.1
    tot = 403.1
    assert abs(kinds["gap"] / n - 300 / tot) < 0.03, kinds
    assert abs((kinds["fresh"] + kinds["F"]) / n - (100 + 3) / tot) < 0.03, kinds


def test_residual_uniform_in_gap():
    # A long idle gap: the residual before the next turn is uniform on [0, gap] (stationary residual of a renewal).
    convs = [conv("G", [(0.0, 0.0, 1.0, 5), (100001.0, 100000.0, 1.0, 5), (200002.0, 100000.0, 1.0, 5)])]
    src = source(convs, 5000)
    res = []
    for t in src.trajectories:
        root = next((s for s in t.snapshot.states if s.conversation_id == "G"), None)
        if root is not None and root.next_turn_index in (1, 2):
            res.append(root.next_dispatch_offset_ms / 100000.0)
    res = np.array(res)
    assert len(res) > 4000, len(res)
    assert abs(res.mean() - 0.5) < 0.02 and abs(np.median(res) - 0.5) < 0.03, (res.mean(), np.median(res))


def test_itl_estimate_overrides_recorded_time():
    # Same recorded timing, different output lengths: with --trajectory-start-itl-ms the long-output trace dominates.
    convs = [chain("short_out", 4, 5000.0, 0.0, max_tokens=10), chain("long_out", 4, 5000.0, 0.0, max_tokens=1000)]
    def frac_long(src):
        mid = [t for t in src.trajectories if root_next(t) >= 1]
        return sum(t.conversation_id == "long_out" for t in mid) / len(mid)
    frac = frac_long(source(convs, 4000))  # recorded api_time: equal weights
    assert abs(frac - 0.5) < 0.03, frac
    frac = frac_long(source(convs, 4000, start_itl_ms=10.0, start_ttft_ms=0.0))  # 100 ms vs 10 s per turn
    assert abs(frac - 10000 / 10100) < 0.01, frac


def test_deterministic():
    convs = [chain(f"c{i}", 3 + i % 5, 1000.0 * (1 + i % 3), 2000.0, t0=1e6 * i) for i in range(30)]
    a = source(convs, 64, seed=3)
    b = source(convs, 64, seed=3)
    c = source(convs, 64, seed=4)
    key = lambda s: [(t.conversation_id, t.start_turn_index, round(t.snapshot.t_star_ms, 3)) for t in s.trajectories]
    assert key(a) == key(b)
    assert key(a) != key(c)


def test_timestampless_legacy():
    # No timestamps (e.g. --ignore-trace-delays): weights from api_time, start = the turn in progress (k <= n - 2).
    convs = [conv("A", [(None, None, 1000.0, 5)] * 4), conv("B", [(None, None, 9000.0, 5)] * 4)]
    src = source(convs, 4000)
    frac_b = sum(t.conversation_id == "B" for t in src.trajectories) / len(src.trajectories)
    assert abs(frac_b - 0.9) < 0.02, frac_b
    ks = collections.Counter(t.start_turn_index for t in src.trajectories)
    assert set(ks) <= {0, 1, 2} and all(t.snapshot is None for t in src.trajectories), ks


# What stock aiperf v0.14.0 builds for the dataset in test_ratio_mode_unchanged (concurrency 25, seed 11).
RATIO_V0_14_0 = [
    ["c0", 1, 1362.907190088306],
    ["c1", 2, 1005008.1697840068],
    ["c2", 3, 2015089.2682778586],
    ["c3", 2, 3013350.599197041],
    ["c4", 3, 4005968.5628147717],
    ["c5", 5, 5017724.989070348],
    ["c6", 3, 6013499.873622295],
    ["c7", 2, 7007709.208659679],
    ["c8", 2, 8004129.929810847],
    ["c9", 2, 9005951.776190521],
    ["c10", 4, 10018367.454140445],
    ["c11", 3, 11015469.286362866],
    ["c12", 3, 12005018.639564617],
    ["c13", 6, 13019830.374931052],
    ["c14", 1, 14003091.429426465],
    ["c15", 2, 15008066.034183249],
    ["c16", 3, 16006642.453484923],
    ["c17", 3, 17009333.268712647],
    ["c18", 4, 18018132.8089541],
    ["c19", 6, 19034853.979824025],
    ["c20", 4, 20008649.735171806],
    ["c21", 1, 21002079.50661164],
    ["c22", 2, 22008953.1034545],
    ["c23", 3, 23018004.912048258],
    ["c24", 3, 24006514.53177619],
]


def test_ratio_mode_unchanged():
    """ratio mode (the default) builds exactly what aiperf v0.14.0 builds."""
    convs = []
    for i in range(40):
        turns, t = [], 1e6 * i
        for k in range(3 + i % 7):
            turns.append(TurnMetadata(timestamp_ms=t, delay_ms=0.0 if k == 0 else 1500.0 * (1 + i % 4),
                                      api_time_ms=800.0))
            t += 800.0 + 1500.0 * (1 + i % 4)
        convs.append(ConversationMetadata(conversation_id=f"c{i}", turns=turns))
    md = DatasetMetadata(conversations=convs, sampling_strategy="sequential", has_timing_data=True)
    src = TrajectorySource(dataset_metadata=md, dataset_sampler=SequentialSampler([c.conversation_id for c in convs]),
                           concurrency=25, random_seed=11, allow_dataset_wrap=True, cache_bust_enabled=True)
    got = [[t.conversation_id, t.start_turn_index, t.snapshot.t_star_ms] for t in src.trajectories]
    assert got == RATIO_V0_14_0


def test_cli_flags_reach_phase_config():
    from aiperf.config.flags.cli_config import CLIConfig
    from aiperf.config.flags.converter import convert_cli_to_aiperf
    cli = CLIConfig.model_validate({"model_names": ["m"], "urls": ["http://localhost:1"], "concurrency": 4,
                                    "trajectory_start_mode": "steady-state", "trajectory_start_itl_ms": 13.6,
                                    "trajectory_start_ttft_ms": 2400.0})
    cfg = convert_cli_to_aiperf(cli)
    dump = json.dumps(cfg.model_dump(mode="json"), default=str)
    assert '"trajectory_start_mode": "steady-state"' in dump, "mode not routed"
    assert '"trajectory_start_itl_ms": 13.6' in dump and '"trajectory_start_ttft_ms": 2400.0' in dump, "itl/ttft"
