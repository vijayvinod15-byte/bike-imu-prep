"""Causal IMU preprocessing for a mountain bike.

Stages: resampling onto a common clock -> clipping repair -> mounting alignment
(gravity-based, yaw-invariant) -> suspension travel with drift control -> airtime and
impact detection, emitting events in a shared event schema.

Every stage keeps its own state, so the same code runs in two ways:
  * streaming: call `Pipeline.push()` with chunks as they arrive (no look-ahead);
  * batch:     `process_batch()` pushes each whole recording once.
Both produce identical outputs (see tests/test_streaming_equals_batch.py).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np
from scipy.signal import butter

G = 9.80665


# --------------------------------------------------------------------------- resampling
class CausalResampler:
    """Linear interpolation of a jittery stream onto a fixed grid t = k * period_ns.

    A grid point is emitted only once a sample at or after it has arrived, so the
    output never depends on future data beyond one input sample.
    """

    def __init__(self, rate_hz: float):
        self.period_ns = int(round(1e9 / rate_hz))
        self._prev_t: int | None = None
        self._prev_x: np.ndarray | None = None
        self._next_k: int | None = None

    def push(self, t_ns: np.ndarray, x: np.ndarray) -> list[tuple[int, np.ndarray]]:
        out = []
        for ti, xi in zip(np.asarray(t_ns, dtype=np.int64), np.asarray(x, dtype=float)):
            if self._prev_t is None:
                self._prev_t, self._prev_x = int(ti), xi
                self._next_k = -(-int(ti) // self.period_ns)  # ceil division
                continue
            if ti <= self._prev_t:  # drop duplicates / out-of-order samples
                continue
            while self._next_k * self.period_ns <= ti:
                tg = self._next_k * self.period_ns
                w = (tg - self._prev_t) / (ti - self._prev_t)
                out.append((self._next_k, (1 - w) * self._prev_x + w * xi))
                self._next_k += 1
            self._prev_t, self._prev_x = int(ti), xi
        return out


class Aligner:
    """Joins several resampled streams on their grid index k."""

    def __init__(self, names):
        self.names = list(names)
        self._q = {n: deque() for n in self.names}

    def add(self, name, items):
        self._q[name].extend(items)

    def pop_ready(self):
        rows = []
        while all(self._q[n] for n in self.names):
            heads = [self._q[n][0][0] for n in self.names]
            kmax = max(heads)
            if all(h == kmax for h in heads):
                rows.append((kmax, {n: self._q[n].popleft()[1] for n in self.names}))
            else:  # a stream started later: drop older indices from the others
                for n in self.names:
                    while self._q[n] and self._q[n][0][0] < kmax:
                        self._q[n].popleft()
        return rows


# --------------------------------------------------------------------------- clipping
class ClipRepair:
    """Fixed-delay repair of short saturated runs (e.g. axle hits beyond +-16 g on landings).

    A clipped run of up to `delay - 2` samples is replaced by a quadratic fitted through
    two good samples before and two after it. This costs `delay` samples of latency
    (40 ms at 100 Hz) but stays causal: nothing later than the buffer is ever used.
    Clipping only a few landing samples otherwise loses enough acceleration area to
    ruin the double-integrated suspension travel for seconds.
    """

    def __init__(self, clip_value: float, delay: int = 4):
        self.clip = clip_value
        self.delay = delay
        self.buf: deque = deque()     # [k, x(3,), clipped(3,), repaired]
        self.hist: deque = deque(maxlen=2)
        self.repaired_runs = 0

    def push(self, k: int, x: np.ndarray):
        x = np.array(x, dtype=float)
        mask = np.abs(x) >= self.clip
        self.buf.append([k, x, mask, False, bool(mask.any())])
        out = []
        while len(self.buf) > self.delay:
            self._repair_oldest()
            k0, x0, _, rep, was_clipped = self.buf.popleft()
            self.hist.append(x0)
            out.append((k0, x0, was_clipped, rep))
        return out

    def _repair_oldest(self):
        k0, x0, c0, _, _ = self.buf[0]
        if not c0.any() or len(self.hist) < 2:
            return
        for ax in np.flatnonzero(c0):
            run = 0
            while run < len(self.buf) and self.buf[run][2][ax]:
                run += 1
            after = [self.buf[i][1][ax] for i in range(run, min(run + 2, len(self.buf)))
                     if not self.buf[i][2][ax]]
            if len(after) < 2:
                continue  # run too long for the buffer: leave it flagged, unrepaired
            xs = np.array([-2, -1, run, run + 1], dtype=float)
            ys = np.array([self.hist[0][ax], self.hist[1][ax], after[0], after[1]])
            coef = np.polyfit(xs, ys, 2)
            sign = np.sign(x0[ax])
            for i in range(run):
                fit = np.polyval(coef, i)
                self.buf[i][1][ax] = sign * max(abs(fit), self.clip) if np.sign(fit) == sign else x0[ax]
                self.buf[i][2][ax] = False
                self.buf[i][3] = True
            self.repaired_runs += 1


# --------------------------------------------------------------------------- mounting
def rotation_to_up(g_sensor: np.ndarray) -> np.ndarray:
    """Rotation matrix that maps the measured gravity direction onto +z (world up).

    Heading (yaw) is left undefined on purpose: outputs only use the vertical
    component and the horizontal magnitude, so they are yaw-invariant.
    """
    u = g_sensor / np.linalg.norm(g_sensor)
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(u, z)
    s, c = np.linalg.norm(v), float(np.dot(u, z))
    if s < 1e-12:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * ((1 - c) / s**2)


# --------------------------------------------------------------------------- filters
class SosStream:
    """scipy-style second-order-section filter that keeps its state between chunks."""

    def __init__(self, sos: np.ndarray):
        self.sos = np.asarray(sos, dtype=float)
        self.zi = np.zeros((self.sos.shape[0], 2))

    def step(self, x: float) -> float:
        # direct form II transposed, one sample, all sections
        for i, (b0, b1, b2, a0, a1, a2) in enumerate(self.sos):
            z0, z1 = self.zi[i]
            y = b0 * x + z0
            self.zi[i, 0] = b1 * x - a1 * y + z1
            self.zi[i, 1] = b2 * x - a2 * y
            x = y
        return x


class TravelEstimator:
    """Relative axle-frame acceleration -> suspension velocity -> travel, with drift control.

    * a 2nd-order high-pass removes sensor bias and slow drift from the acceleration;
    * leaky integrators stop integrated noise from random-walking away;
    * top-out updates: while airborne the fork is fully extended, so travel is known (0);
    * touchdown injection: at landing the compression speed is taken from the frame's
      fall speed, because the axle pulse that carries it is too short for 100 Hz;
    * physical bounds: when the estimate leaves [0, travel] it is clamped and the
      outward velocity is zeroed (like a zero-velocity update), which kills the
      velocity error left behind by a hard landing;
    * `offset` is the mean compression while riding, set from the rider's measured sag:
      accelerometers cannot observe a constant compression, so it has to be an input.

    Compression changes slower than the leak time constants (for example a long
    braking dive) are not observable from accelerometers alone.
    """

    def __init__(self, fs: float, travel: float, offset: float, fc: float = 0.25,
                 tau_v: float = 1.0, tau_x: float = 1.5, margin: float = 0.010,
                 fast_tau: float = 0.15):
        self.dt = 1.0 / fs
        self.hp = SosStream(butter(2, fc, btype="highpass", fs=fs, output="sos"))
        self.av, self.ax = np.exp(-self.dt / tau_v), np.exp(-self.dt / tau_x)
        self.travel, self.offset, self.margin = travel, offset, margin
        self.ax_fast = np.exp(-self.dt / fast_tau)
        self.fast_left = 0
        self.skip_left = 0
        self.v = 0.0
        self.x = 0.0      # zero-mean dynamic part; compression = x + offset

    def topout(self):
        """Measurement update while airborne: the fork is fully extended (travel = 0)
        and not moving. Like a zero-velocity update in pedestrian navigation, this gives
        the integrator a known state right before touchdown."""
        self.x = -self.offset
        self.v = 0.0

    def touchdown(self, v_compress: float, skip: int):
        """Landing: the wheel stops and the frame keeps falling, so the fork starts to
        compress at the frame's touchdown speed. The axle pulse that carries this
        velocity step is far too short (and often clipped) for a 100 Hz IMU, so the step
        is injected from the frame's integrated fall speed instead, and the next `skip`
        relative-acceleration samples (the under-sampled pulse) are not integrated."""
        self.v = v_compress
        self.skip_left = skip

    def recentre(self, n_samples: int):
        """Pull the estimate back to the mean quickly for a while (used after landings,
        whose short, huge axle pulses are under-sampled at 100 Hz)."""
        self.fast_left = n_samples

    def step(self, a_rel: float) -> tuple[float, float]:
        a_hp = self.hp.step(a_rel)
        if self.skip_left > 0:
            self.skip_left -= 1
            a_hp = 0.0
        self.v = self.av * self.v + self.dt * a_hp
        leak = self.ax_fast if self.fast_left > 0 else self.ax
        self.fast_left = max(0, self.fast_left - 1)
        self.x = leak * self.x + self.dt * self.v
        c = self.x + self.offset
        if c > self.travel + self.margin:
            self.x = self.travel + self.margin - self.offset
            self.v = min(self.v, 0.0)
        elif c < -self.margin:
            self.x = -self.margin - self.offset
            self.v = max(self.v, 0.0)
        return self.v, self.x


# --------------------------------------------------------------------------- config / events
@dataclass
class PrepConfig:
    rate_hz: float = 100.0
    calib_s: float = 2.0             # still period at the start used for mounting alignment
    travel_m: float = 0.150
    sag_m: float = 0.0375            # measured static sag (e.g. o-ring on the fork stanchion)
    hp_fc: float = 0.7
    tau_v: float = 0.4
    tau_x: float = 0.3
    air_enter_g: float = 0.25
    air_exit_g: float = 0.50
    air_min_s: float = 0.15
    topout_after_s: float = 0.15     # in the air this long -> fork assumed fully extended
    topout_g: float = 0.10           # ... but only while truly weightless (not at touchdown)
    touchdown_inject: bool = True    # inject the frame's fall speed at touchdown ...
    touchdown_skip: int = 2          # ... and skip this many under-sampled pulse samples
    touchdown_min_air_s: float = 0.25  # only after real jumps / drops
    frame_vel_tau_s: float = 1.0
    landing_recentre_s: float = 1.5  # fast drift control after a landing ...
    landing_fast_tau_s: float = 0.15  # ... with this leak time constant
    impact_g: float = 6.0
    impact_refractory_s: float = 0.15
    clip_g: float = 15.9
    clip_repair_delay: int = 4       # samples of latency spent on repairing clipped peaks


def make_event(label, t_start_ns, t_end_ns, confidence, source, **extra):
    """Event in the shared HWM schema (plus optional extra fields)."""
    ev = dict(label=label, type="detector", t_start_ns=int(t_start_ns), t_end_ns=int(t_end_ns),
              confidence=float(round(confidence, 3)), atomic_sequence=None,
              source=source, annotator="bikeimu-v0")
    ev.update(extra)
    return ev


@dataclass
class Output:
    t_ns: list = field(default_factory=list)
    f_up_frame: list = field(default_factory=list)   # m/s^2 specific force, up axis
    a_up_axle: list = field(default_factory=list)    # m/s^2 dynamic accel (gravity removed)
    a_up_frame: list = field(default_factory=list)
    susp_vel: list = field(default_factory=list)     # m/s, + = compressing
    travel_dyn: list = field(default_factory=list)   # m, drift-controlled relative travel (zero-mean)
    travel: list = field(default_factory=list)       # m, 0 = topped out
    airborne: list = field(default_factory=list)
    clipped: list = field(default_factory=list)      # a raw sample hit the +-16 g range
    repaired: list = field(default_factory=list)     # ... and was reconstructed
    events: list = field(default_factory=list)

    def arrays(self) -> dict:
        d = {k: np.asarray(v) for k, v in self.__dict__.items() if k != "events"}
        d["events"] = list(self.events)
        return d


# --------------------------------------------------------------------------- pipeline
class Pipeline:
    SENSORS = ("frame", "front_axle")

    def __init__(self, cfg: PrepConfig = PrepConfig()):
        self.cfg = cfg
        self.res = {n: CausalResampler(cfg.rate_hz) for n in self.SENSORS}
        self.align = Aligner(self.SENSORS)
        self.repair = {n: ClipRepair(cfg.clip_g * G, cfg.clip_repair_delay) for n in self.SENSORS}
        self.n_calib = int(round(cfg.calib_s * cfg.rate_hz))
        self._calib_rows: list = []
        self.R = None        # per-sensor mounting rotation
        self.g_local = None  # per-sensor measured |g| (absorbs vertical bias)
        self.est = TravelEstimator(cfg.rate_hz, cfg.travel_m, cfg.sag_m,
                                   cfg.hp_fc, cfg.tau_v, cfg.tau_x, fast_tau=cfg.landing_fast_tau_s)
        self._air = False
        self._air_start = None
        self._air_min_f = 1.0
        self._last_impact_ns = -(10**18)
        self._vf = 0.0
        self._vf_leak = np.exp(-1.0 / (cfg.rate_hz * cfg.frame_vel_tau_s))
        self.out = Output()

    # ---- public API
    def push(self, sensor: str, t_ns, acc) -> int:
        """Feed a chunk from one sensor. Returns how many output samples were produced."""
        self.align.add(sensor, self.res[sensor].push(t_ns, acc))
        n0 = len(self.out.t_ns)
        for k_in, row_in in self.align.pop_ready():
            fixed = {n: self.repair[n].push(k_in, row_in[n]) for n in self.SENSORS}
            for i in range(len(fixed[self.SENSORS[0]])):
                k = fixed[self.SENSORS[0]][i][0]
                row = {n: fixed[n][i][1] for n in self.SENSORS}
                row["_clipped"] = any(fixed[n][i][2] for n in self.SENSORS)
                row["_repaired"] = any(fixed[n][i][3] for n in self.SENSORS)
                self._handle(k, row)
        return len(self.out.t_ns) - n0

    def _handle(self, k, row):
        t = k * self.res[self.SENSORS[0]].period_ns
        if self.R is None:
            self._calib_rows.append((t, row))
            if len(self._calib_rows) == self.n_calib:
                self._calibrate()
                for tc, rc in self._calib_rows:
                    self._process(tc, rc)
                self._calib_rows.clear()
        else:
            self._process(t, row)

    def result(self) -> dict:
        return self.out.arrays()

    # ---- internals
    def _calibrate(self):
        self.R, self.g_local = {}, {}
        for n in self.SENSORS:
            acc = np.array([r[n] for _, r in self._calib_rows])
            if acc.std(0).max() > 0.3:
                raise ValueError(f"{n}: bike not still during calibration (std {acc.std(0)})")
            g = acc.mean(0)
            self.R[n] = rotation_to_up(g)
            self.g_local[n] = float(np.linalg.norm(g))

    def _process(self, t, row):
        cfg, o = self.cfg, self.out
        f_fr = self.R["frame"] @ row["frame"]
        f_ax = self.R["front_axle"] @ row["front_axle"]
        a_fr = f_fr[2] - self.g_local["frame"]
        a_ax = f_ax[2] - self.g_local["front_axle"]
        clipped, repaired = row["_clipped"], row["_repaired"]

        # suspension: relative acceleration -> velocity -> displacement (gravity cancels)
        # frame vertical speed (leaky on the ground, exact in free fall) for touchdowns
        self._vf = (1.0 if self._air else self._vf_leak) * self._vf + a_fr / cfg.rate_hz
        was_air = self._air

        # airtime on the frame: specific force near zero = free fall
        fmag = float(np.linalg.norm(f_fr)) / G
        if not self._air and fmag < cfg.air_enter_g:
            self._air, self._air_start, self._air_min_f = True, t, fmag
        if self._air:
            if t - self._air_start >= cfg.topout_after_s * 1e9 and fmag < cfg.topout_g:
                self.est.topout()
            self._air_min_f = min(self._air_min_f, fmag)
            if fmag > cfg.air_exit_g:
                self._end_airtime(t)

        if (was_air and not self._air and cfg.touchdown_inject
                and t - self._air_start >= cfg.touchdown_min_air_s * 1e9):
            self.est.touchdown(max(0.0, -self._vf), cfg.touchdown_skip)
        v, x_dyn = self.est.step(a_ax - a_fr)

        # impacts on the axle
        if a_ax > cfg.impact_g * G and t - self._last_impact_ns > cfg.impact_refractory_s * 1e9:
            self._last_impact_ns = t
            o.events.append(make_event("impact", t, t, min(1.0, a_ax / (2 * cfg.impact_g * G)),
                                       "bikeimu.impact", peak_g=round(a_ax / G, 1), clipped=clipped))

        row_out = dict(t_ns=t, f_up_frame=f_fr[2], a_up_axle=a_ax, a_up_frame=a_fr, susp_vel=v,
                       travel_dyn=x_dyn,
                       travel=float(np.clip(x_dyn + self.est.offset, 0.0, cfg.travel_m)),
                       airborne=self._air, clipped=clipped, repaired=repaired)
        for key, val in row_out.items():
            getattr(o, key).append(val)

    def _end_airtime(self, t_end):
        cfg = self.cfg
        dur = (t_end - self._air_start) / 1e9
        if dur >= cfg.air_min_s:
            conf = min(1.0, dur / 0.3) * (1.0 - self._air_min_f)
            self.out.events.append(make_event("airtime", self._air_start, t_end, conf,
                                              "bikeimu.airtime", duration_s=round(dur, 3)))
            self.est.recentre(int(cfg.landing_recentre_s * cfg.rate_hz))
        self._air = False


def process_batch(frame, axle, cfg: PrepConfig = PrepConfig()) -> dict:
    """Run the causal pipeline over whole recordings (frame / axle: objects with t_mono_ns, acc)."""
    p = Pipeline(cfg)
    p.push("frame", frame.t_mono_ns, frame.acc)
    p.push("front_axle", axle.t_mono_ns, axle.acc)
    r = p.result()
    r["repaired_runs"] = sum(rp.repaired_runs for rp in p.repair.values())
    return r
