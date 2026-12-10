import numpy as np
import pytest

from bikeimu.prep import (ClipRepair, CausalResampler, Pipeline, PrepConfig, process_batch,
                          rotation_to_up)
from bikeimu.sim import G, BikeParams, Trail, make_ride, sample_imu, simulate_dynamics

EVENT_FIELDS = {"label", "type", "t_start_ns", "t_end_ns", "confidence",
                "atomic_sequence", "source", "annotator"}


@pytest.fixture(scope="module")
def ride():
    return make_ride(seed=12)  # held-out seed: thresholds were tuned on seeds 1-8


def test_streaming_equals_batch(ride):
    """No look-ahead: random, interleaved chunks give exactly the batch result."""
    _, frame, axle, _ = ride
    batch = process_batch(frame, axle)

    rng = np.random.default_rng(0)
    p = Pipeline(PrepConfig())
    i = {"frame": 0, "front_axle": 0}
    src = {"frame": frame, "front_axle": axle}
    while any(i[n] < len(src[n].t_mono_ns) for n in src):
        n = rng.choice([k for k in src if i[k] < len(src[k].t_mono_ns)])
        step = int(rng.integers(1, 40))
        sl = slice(i[n], i[n] + step)
        p.push(n, src[n].t_mono_ns[sl], src[n].acc[sl])
        i[n] += step
    stream = p.result()

    for key in ("t_ns", "travel", "susp_vel", "a_up_axle", "airborne", "clipped"):
        np.testing.assert_allclose(stream[key], batch[key], rtol=0, atol=1e-12, err_msg=key)
    assert stream["events"] == batch["events"]


def test_rotation_to_up_maps_gravity_to_z():
    rng = np.random.default_rng(1)
    for _ in range(200):
        g = rng.normal(size=3)
        R = rotation_to_up(g)
        np.testing.assert_allclose(R @ (g / np.linalg.norm(g)), [0, 0, 1], atol=1e-9)
        np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-9)


def test_outputs_are_yaw_invariant():
    """Mounting the sensors with a different heading must not change the results."""
    truth = simulate_dynamics(BikeParams(), Trail(seed=3, length=60.0))
    out = []
    for yaw in (0.0, 73.0):
        fr = sample_imu("frame", truth, truth.a_sprung, mount_euler_deg=(10, -5, yaw),
                        noise_std=0.0, jitter_ms=0.0, bias=(0, 0, 0))
        ax = sample_imu("front_axle", truth, truth.a_unsprung, mount_euler_deg=(-15, 8, yaw),
                        noise_std=0.0, jitter_ms=0.0, bias=(0, 0, 0))
        out.append(process_batch(fr, ax)["travel"])
    np.testing.assert_allclose(out[0], out[1], atol=1e-6)


def test_resampler_is_exact_for_linear_signals():
    rng = np.random.default_rng(2)
    t = np.sort(1_000_000_000 + np.arange(500) * 10_000_000 + rng.integers(-2_000_000, 2_000_000, 500))
    x = np.stack([t * 1e-9, -2 * t * 1e-9, np.ones_like(t, dtype=float)], 1)
    out = CausalResampler(100.0).push(t, x)
    k = np.array([o[0] for o in out])
    y = np.array([o[1] for o in out])
    tg = k * 10_000_000
    np.testing.assert_allclose(y[:, 0], tg * 1e-9, atol=1e-9)
    np.testing.assert_allclose(y[:, 1], -2 * tg * 1e-9, atol=1e-9)


def test_clip_repair_recovers_lost_area():
    """A 20 g half-sine landing pulse clipped at 16 g loses area; repair brings it back."""
    n = np.arange(60)
    pulse = np.where((n >= 20) & (n < 26), 20 * G * np.sin(np.pi * (n - 19.5) / 6.5), 0.0)
    true_area = pulse.sum()
    clipped = np.clip(pulse, -16 * G, 16 * G)
    rep = ClipRepair(16 * G - 1e-9, delay=4)
    out = [r for k, v in enumerate(clipped) for r in rep.push(k, np.array([v, 0, 0]))]
    repaired = np.array([o[1][0] for o in out])
    lost_before = true_area - clipped[: len(repaired)].sum()
    lost_after = true_area - repaired.sum()
    assert rep.repaired_runs == 1
    assert abs(lost_after) < 0.5 * abs(lost_before)


def test_airtime_detection_quality():
    from examples_eval import evaluate
    r = evaluate(12)
    assert r["airtime"]["recall"] >= 0.99
    assert r["airtime"]["f1"] >= 0.85


def test_travel_accuracy_normal_riding():
    from examples_eval import evaluate
    r = evaluate(12)
    assert r["travel_normal"]["rmse_mm"] < 15.0       # < 10% of 150 mm travel
    assert abs(r["travel_ride"]["max_travel_err_mm"]) < 10.0


def test_events_follow_shared_schema(ride):
    _, frame, axle, _ = ride
    events = process_batch(frame, axle)["events"]
    assert events, "expected airtime and impact events"
    for e in events:
        assert EVENT_FIELDS <= set(e)
        assert e["t_end_ns"] >= e["t_start_ns"]
        assert 0.0 <= e["confidence"] <= 1.0


def test_faster_than_real_time(ride):
    import time
    truth, frame, axle, _ = ride
    tic = time.perf_counter()
    process_batch(frame, axle)
    assert truth.t[-1] / (time.perf_counter() - tic) > 20  # pure Python, one core
