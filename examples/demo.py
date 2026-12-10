"""Simulate one ride, run the causal pipeline, and save the plots used in the README."""
from __future__ import annotations

import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from bikeimu.prep import process_batch  # noqa: E402
from bikeimu.sim import G, make_ride  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parents[1] / "docs"
T0_NS = 1_000_000_000
TRUE_C, EST_C, AIR_C, IMP_C = "#1f4e79", "#e07b00", "#9ecae1", "#b22222"


def main(seed: int = 12):
    OUT.mkdir(exist_ok=True)
    truth, frame, axle, bike = make_ride(seed)
    r = process_batch(frame, axle)
    t = (r["t_ns"] - T0_NS) / 1e9
    air = [e for e in r["events"] if e["label"] == "airtime"]
    imp = [e for e in r["events"] if e["label"] == "impact"]

    # ---- 1: whole ride
    fig, ax = plt.subplots(figsize=(12, 4.2))
    for e in air:
        ax.axvspan((e["t_start_ns"] - T0_NS) / 1e9, (e["t_end_ns"] - T0_NS) / 1e9,
                   color=AIR_C, alpha=0.6, lw=0)
    ax.plot(truth.t, truth.compression * 1e3, color=TRUE_C, lw=1.0, label="true travel (simulation)")
    ax.plot(t, r["travel"] * 1e3, color=EST_C, lw=1.0, label="estimated from 2 IMUs (causal)")
    ax.axhline(bike.travel * 1e3, color="grey", ls=":", lw=0.8)
    ax.text(3.2, bike.travel * 1e3 + 3, "full travel 150 mm", color="grey", fontsize=8)
    ax.set(xlim=(3, truth.t[-1]), ylim=(-5, 175), xlabel="time [s]", ylabel="fork travel [mm]",
           title="Front suspension travel over a simulated ride (shaded = detected airtime)")
    ax.legend(loc="upper left", frameon=False, ncol=2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "ride_overview.png", dpi=130)
    plt.close(fig)

    # ---- 2: zoom on the biggest drop
    a, b = max(truth.airtime, key=lambda ab: ab[1] - ab[0])
    lo, hi = a - 1.0, b + 1.5
    m = (t > lo) & (t < hi)
    mt = (truth.t > lo) & (truth.t < hi)
    fig, axs = plt.subplots(3, 1, figsize=(10, 7.5), sharex=True,
                            gridspec_kw=dict(height_ratios=[1.3, 1, 1]))
    for axx in axs:
        for e in air:
            axx.axvspan((e["t_start_ns"] - T0_NS) / 1e9, (e["t_end_ns"] - T0_NS) / 1e9,
                        color=AIR_C, alpha=0.6, lw=0)
        for s in ("top", "right"):
            axx.spines[s].set_visible(False)
    axs[0].plot(truth.t[mt], truth.compression[mt] * 1e3, color=TRUE_C, lw=1.4, label="true")
    axs[0].plot(t[m], r["travel"][m] * 1e3, color=EST_C, lw=1.4, label="estimated")
    axs[0].set(ylabel="travel [mm]", title=f"Zoom on the largest drop ({b - a:.2f} s airtime)")
    axs[0].legend(frameon=False, loc="upper left")
    fmag = np.linalg.norm(frame.acc, axis=1) / G
    tf = (frame.t_mono_ns - T0_NS) / 1e9
    mf = (tf > lo) & (tf < hi)
    axs[1].plot(tf[mf], fmag[mf], color=TRUE_C, lw=1.0)
    axs[1].axhline(0.25, color="grey", ls=":", lw=0.8)
    axs[1].text(hi - 0.02, 0.35, "airtime threshold 0.25 g", color="grey", fontsize=8, ha="right")
    axs[1].set(ylabel="frame |specific force| [g]")
    ta = (axle.t_mono_ns - T0_NS) / 1e9
    ma = (ta > lo) & (ta < hi)
    axs[2].plot(ta[ma], np.abs(axle.acc[ma]).max(1) / G, color=TRUE_C, lw=1.0)
    axs[2].axhline(16, color=IMP_C, ls="--", lw=0.8)
    axs[2].text(hi - 0.02, 16.6, "sensor range ±16 g (clipping)", color=IMP_C, fontsize=8, ha="right")
    axs[2].plot([], [], "v", color=IMP_C, label="impact events")
    axs[2].legend(frameon=False, loc="upper left")
    for e in imp:
        te = (e["t_start_ns"] - T0_NS) / 1e9
        if lo < te < hi:
            axs[2].plot(te, e["peak_g"], "v", color=IMP_C, ms=6)
    axs[2].set(ylabel="axle max |axis| [g]", xlabel="time [s]", xlim=(lo, hi))
    fig.tight_layout()
    fig.savefig(OUT / "drop_zoom.png", dpi=130)
    plt.close(fig)

    # ---- events as the rasp-server would publish them
    with open(OUT / "example_events.json", "w") as f:
        json.dump(air[:2] + imp[:2], f, indent=2)
    print(f"saved plots and example events to {OUT}")


if __name__ == "__main__":
    main()
