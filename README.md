# bike-imu-prep

## Project status

**Python reference (complete).** Built with help from an AI coding agent. It simulates rides, estimates fork travel and detects airtime. Results are below.

**C++ port (in progress).** Written by me, step by step, for real-time use on a Raspberry Pi. See [`cpp/README.md`](cpp/README.md).

| Component | Status | Expected output |
|---|---|---|
| High-pass filter | Done, tested | Bias of 0.1 decays to ~0 within 2.5 s |
| Resampler | Done, tested | Jittery readings land exactly on a 10 ms grid |
| Mounting alignment | Done, tested | Tilted sensor: still gives 0, bump gives correct value |
| Travel estimator | Done, tested | No drift with bias; 7.4 mm RMSE on a moving fork |
| Airtime detector | Next | Airtime F1 around 0.96, matching the Python version |
| Full pipeline + golden test | Planned | C++ output matches Python on the same ride |
| Pi 5 benchmark | Planned | Faster than real time on one core |

Causal IMU preprocessing for mountain-bike suspension and airtime: estimate **front-fork travel** from two cheap IMUs (axle + frame) and detect **airtime and impacts**, in real time, on simulated rides.

It is a small, self-contained prototype of an IMU preprocessing library: every stage is causal, so the same code runs on a live sensor stream (for example on a Raspberry Pi) and on recorded rides, with identical results.

![Suspension travel over a simulated ride](docs/ride_overview.png)

## Results (held-out rides, seeds 11–20)

Thresholds and time constants were tuned on seeds 1–8 only. Run `python examples/evaluate.py` to reproduce.

| Metric | Value |
|---|---|
| Airtime events: precision / recall / F1 | 0.95 / 0.99 / 0.96 |
| Fork travel RMSE, normal riding | **10.3 mm** (7% of 150 mm travel) |
| Fork travel RMSE, within 2 s of a jump or drop | 32.6 mm |
| Streaming vs. batch output | identical (tested) |
| Speed | roughly 400–600× faster than real time (pure Python, one core of an x86 cloud machine; not yet measured on a Pi 5) |

How each idea improved the hardest part, landings (same held-out rides):

| Travel estimator | RMSE normal riding | RMSE near landings |
|---|---|---|
| High-pass + leaky integrators only | 10.3 mm | 47.6 mm |
| + fast re-centring after landings | 10.3 mm | 46.3 mm |
| + top-out updates while airborne | 10.5 mm | 37.8 mm |
| + touchdown velocity injection | 10.3 mm | **32.6 mm** |

![Zoom on the largest drop](docs/drop_zoom.png)

## How it works

```
frame IMU ─┐                                                     ┌─> travel [mm], velocity
           ├─ resample ─ clip repair ─ mount alignment ─ travel ─┤
axle IMU ──┘  (100 Hz)   (±16 g)       (gravity → up)  estimator └─> airtime / impact events
```

1. **Resampling.** Each IMU's jittery timestamps (`t_mono_ns`) are interpolated onto a shared 100 Hz grid. A grid point is emitted as soon as one later sample has arrived, so there's no look-ahead.
2. **Clipping repair.** Axle hits on landings can exceed the ±16 g range. Losing even a few samples of that pulse ruins double integration for seconds. Short clipped runs are rebuilt with a quadratic fitted through the good samples on either side, at a fixed cost of 40 ms latency.
3. **Mounting alignment.** During a 2 s still period at the start, the measured gravity vector gives each sensor's tilt. Only the vertical component and the horizontal magnitude are used afterwards, so results don't depend on how the sensor is rotated about the vertical (tested).
4. **Suspension travel.** The fork's compression is the double integral of *axle minus frame* acceleration. Gravity cancels in that difference. Drift is controlled by:
   - a high-pass filter and leaky integrators (removes bias and random-walk drift);
   - physical bounds: outside [0, travel] the estimate is clamped and the outward velocity zeroed;
   - **top-out updates:** while truly weightless in the air, the fork is fully extended, so travel is known to be 0. This works like a zero-velocity update in pedestrian navigation;
   - **touchdown injection:** at landing the wheel stops while the frame keeps falling. The axle pulse that carries this velocity step is far too short for 100 Hz, so the compression speed is taken from the frame's integrated fall speed instead.
5. **Detectors.** Airtime is near-zero specific force on the frame, with hysteresis and a minimum duration. Impacts are axle peaks above 6 g. Events use the fields `label`, `type`, `t_start_ns`, `t_end_ns`, `confidence`, `atomic_sequence`, `source`, `annotator` (see [`docs/example_events.json`](docs/example_events.json)).

## Limitations

- **Sag must be given.** Accelerometers can't observe a constant compression, so the mean compression (≈ static sag) is an input, measured the usual way with an o-ring on the stanchion. I tried estimating it from top-out during airtime, but the drift control attenuates the slow extension in the air, and the readings were off by tens of millimetres or more.
- **Landings are still the weakest part** (32.6 mm RMSE). Rebounds after a landing can briefly make the frame weightless while the wheel is still on the ground. That produces a few false airtimes and wrong top-out updates (visible around 22 s in the zoom plot).
- **"Max travel" is helped by the bounds.** Bottom-outs are found reliably, but the estimate is clamped at full travel, so a small max-travel error partly reflects the clamp.
- **The simulation is simplified.** It's a vertical quarter-bike model of the front end only: fork axis treated as vertical, no pitch, a synthetic trail, and a simple sensor model (tilt, bias, noise, timestamp jitter, 40 Hz bandwidth, ±16 g clipping). Real rides will be harder.

## Next steps

- Validate on real recorded rides with a reference (linear potentiometer or sag/travel o-ring).
- Rear axle: project onto the wheel's arc using the frame's pivot geometry.
- Replace the hand-tuned drift control with a Kalman filter that treats bounds, top-out and touchdown as measurement updates.
- Steering angle (fork vs. frame yaw), brake-pressure calibration, GNSS speed fusion.
- Measure timing on a Raspberry Pi 5 core and port hot loops to NumPy or C++ if needed.

## Quick start

```bash
pip install -e ".[dev]"
pytest                          # 9 tests: streaming == batch, yaw invariance, accuracy, ...
python examples/evaluate.py     # metrics on held-out simulated rides
python examples/demo.py         # regenerates the plots in docs/
```

Streaming use:

```python
from bikeimu import Pipeline, PrepConfig

p = Pipeline(PrepConfig(sag_m=0.035, travel_m=0.150))
p.push("frame", t_ns_chunk, acc_chunk)        # whenever data arrives, any chunk size
p.push("front_axle", t_ns_chunk, acc_chunk)
out = p.result()                              # travel, velocity, flags, events
```

## Layout

```
src/bikeimu/sim.py      quarter-bike dynamics + IMU sensor model (ground truth for testing)
src/bikeimu/prep.py     causal pipeline: resampler, clip repair, alignment, estimator, detectors
src/bikeimu/metrics.py  event-level P/R/F1 and travel errors (no bare accuracy)
examples/               evaluation table and README plots
tests/                  pytest suite
```

## License

MIT
