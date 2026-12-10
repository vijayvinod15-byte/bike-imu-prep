"""Evaluate the pipeline on simulated rides and print a metrics table.

Thresholds were tuned on seeds 1-8. Report held-out seeds (default 11-20) to avoid
fooling yourself:  python examples/evaluate.py --seeds 11 12 13 14 15 16 17 18 19 20
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from bikeimu.metrics import event_f1, travel_errors
from bikeimu.prep import PrepConfig, process_batch
from bikeimu.sim import make_ride

T0_NS = 1_000_000_000  # the simulated sensor clock starts here (see sim.sample_imu)


def evaluate(seed: int, cfg: PrepConfig = PrepConfig()) -> dict:
    truth, frame, axle, bike = make_ride(seed, cfg.rate_hz)
    tic = time.perf_counter()
    r = process_batch(frame, axle, cfg)
    elapsed = time.perf_counter() - tic
    t = (r["t_ns"] - T0_NS) / 1e9
    air = [((e["t_start_ns"] - T0_NS) / 1e9, (e["t_end_ns"] - T0_NS) / 1e9)
           for e in r["events"] if e["label"] == "airtime"]
    riding = t > 3.0
    near_landing = np.zeros_like(riding)
    for a, b in truth.airtime:
        near_landing |= (t > a) & (t < b + 2.0)
    args = (t, r["travel"], truth.t, truth.compression, bike.travel)
    return dict(
        seed=seed,
        speedup_x_realtime=truth.t[-1] / elapsed,
        airtime=event_f1(air, truth.airtime),
        travel_ride=travel_errors(*args, riding),
        travel_normal=travel_errors(*args, riding & ~near_landing),
        travel_landing=travel_errors(*args, riding & near_landing),
        clipped_samples=int(r["clipped"].sum()),
        repaired_runs=r["repaired_runs"],
        impacts=sum(e["label"] == "impact" for e in r["events"]),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(11, 21)))
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    rows = [evaluate(s) for s in args.seeds]
    if args.json:
        print(json.dumps(rows, indent=2, default=float))
        return
    hdr = (f"{'seed':>4} | {'air P':>5} {'air R':>5} {'air F1':>6} | {'RMSE normal':>11} "
           f"{'RMSE landing':>12} {'RMSE ride':>9} | {'max err':>7} | {'x realtime':>10}")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        a = r["airtime"]
        print(f"{r['seed']:>4} | {a['precision']:>5.2f} {a['recall']:>5.2f} {a['f1']:>6.2f} | "
              f"{r['travel_normal']['rmse_mm']:>8.1f} mm {r['travel_landing']['rmse_mm']:>9.1f} mm "
              f"{r['travel_ride']['rmse_mm']:>6.1f} mm | {r['travel_ride']['max_travel_err_mm']:>4.1f} mm | "
              f"{r['speedup_x_realtime']:>9.0f}x")
    m = lambda key, sub: np.mean([r[key][sub] for r in rows])  # noqa: E731
    print("-" * len(hdr))
    print(f"mean | airtime P {m('airtime', 'precision'):.2f} R {m('airtime', 'recall'):.2f} "
          f"F1 {m('airtime', 'f1'):.2f} | travel RMSE normal riding {m('travel_normal', 'rmse_mm'):.1f} mm "
          f"({m('travel_normal', 'rmse_pct'):.0f}% of travel), near landings "
          f"{m('travel_landing', 'rmse_mm'):.1f} mm | "
          f"{np.mean([r['speedup_x_realtime'] for r in rows]):.0f}x real time")


if __name__ == "__main__":
    main()
