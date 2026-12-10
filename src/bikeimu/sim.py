"""Synthetic mountain-bike ride: a 2-DOF front-end model plus an IMU sensor model.

The dynamics are a vertical quarter-bike: a sprung mass (frame + rider share on the
front wheel) and an unsprung mass (fork lowers + wheel), coupled by a spring-damper
with sag, a top-out stop and a bump stop, riding on a tyre that can leave the ground.

Simplifications (stated on purpose):
  * the fork axis is treated as vertical and bike pitch is ignored;
  * only the front end is modelled (rear axle uses the same idea with pivot geometry).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation

G = 9.80665


@dataclass
class BikeParams:
    m_sprung: float = 40.0        # kg, frame + rider share on the front wheel
    m_unsprung: float = 3.0       # kg, fork lowers + wheel
    travel: float = 0.150         # m, fork travel
    sag_frac: float = 0.25        # static sag as a fraction of travel
    zeta: float = 0.55            # damping ratio of the suspension
    k_tyre: float = 120_000.0     # N/m
    c_tyre: float = 600.0         # N s/m
    k_stop: float = 600_000.0   # N/m, bump stop / top-out stop

    @property
    def sag(self) -> float:
        return self.sag_frac * self.travel

    @property
    def k_spring(self) -> float:
        return self.m_sprung * G / self.sag

    @property
    def c_spring(self) -> float:
        return 2 * self.zeta * np.sqrt(self.k_spring * self.m_sprung)


@dataclass
class Trail:
    """Road height r(x) along the trail. Standing still for `t_still` seconds first."""
    speed: float = 5.0            # m/s while riding
    t_still: float = 3.0          # s standing still at the start (calibration pose)
    length: float = 200.0         # m
    seed: int = 1
    features: list = field(default_factory=lambda: [
        ("drop", 40.0, 0.6),      # (kind, position m, height m)
        ("kicker", 90.0, 0.4),
        ("drop", 150.0, 1.0),
    ])

    def __post_init__(self):
        rng = np.random.default_rng(self.seed)
        # band-limited roughness: sum of sinusoids, 0.6-3 m wavelengths, ~1 cm rms
        self._k = rng.uniform(2 * np.pi / 3.0, 2 * np.pi / 0.6, 40)
        self._a = rng.normal(0, 0.0025, 40)
        self._p = rng.uniform(0, 2 * np.pi, 40)
        self._roots = rng.uniform(5, self.length - 5, 25)

    def height(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        r = (self._a[:, None] * np.sin(self._k[:, None] * x[None, :] + self._p[:, None])).sum(0)
        for xr in self._roots:  # roots / rocks: 3 cm half-sine bumps, 0.35 m long
            u = (x - xr) / 0.35
            r += np.where((u > 0) & (u < 1), 0.03 * np.sin(np.pi * np.clip(u, 0, 1)), 0.0)
        level = np.zeros_like(x)
        for kind, xf, h in self.features:
            if kind == "drop":
                level -= np.where(x >= xf, h, 0.0)
            elif kind == "kicker":  # ramp up over 1 m, then the ground falls back at the lip
                level += np.where((x >= xf - 1.0) & (x < xf), h * (x - (xf - 1.0)), 0.0)
        smooth = np.where(x < 2.0, x / 2.0, 1.0)  # no roughness while rolling away
        return level + r * smooth


@dataclass
class Truth:
    t: np.ndarray            # s
    compression: np.ndarray  # m, true fork compression (0 = topped out)
    a_sprung: np.ndarray     # m/s^2, vertical acceleration of the frame
    a_unsprung: np.ndarray   # m/s^2, vertical acceleration of the axle
    a_forward: np.ndarray    # m/s^2
    tyre_force: np.ndarray   # N
    airtime: list            # [(t_start, t_end)] where the tyre is unloaded >= 150 ms


def simulate_dynamics(bike: BikeParams = BikeParams(), trail: Trail = Trail(),
                      fs: float = 2000.0) -> Truth:
    dt = 1.0 / fs
    t_ride = trail.length / trail.speed
    t = np.arange(0.0, trail.t_still + t_ride, dt)
    x_pos = np.clip(t - trail.t_still, 0, None) * trail.speed
    r = trail.height(x_pos)
    rd = np.gradient(r, dt)

    m_s, m_u = bike.m_sprung, bike.m_unsprung
    k, c, kt, ct, ks = bike.k_spring, bike.c_spring, bike.k_tyre, bike.c_tyre, bike.k_stop
    sag, travel = bike.sag, bike.travel
    d0 = (m_s + m_u) * G / kt  # static tyre deflection

    def forces(zs, vs, zu, vu, ri, rdi):
        comp = sag + zu - zs
        comp_rate = vu - vs
        if comp < 0.0:          # top-out: spring force reverses via the stop
            fsp = ks * comp
        elif comp > travel:     # bump stop
            fsp = k * comp + ks * (comp - travel)
        else:
            fsp = k * comp
        fd = c * comp_rate
        f_susp = fsp + fd       # pushes sprung up, unsprung down
        defl = d0 + ri - zu
        ft = kt * defl + ct * (rdi - vu) if defl > 0.0 else 0.0
        ft = max(ft, 0.0)
        a_s = (f_susp - m_s * G) / m_s
        a_u = (-f_susp + ft - m_u * G) / m_u
        return a_s, a_u, comp, ft

    n = len(t)
    zs = vs = zu = vu = 0.0
    comp_out, as_out, au_out, ft_out = (np.empty(n) for _ in range(4))
    for i in range(n):  # semi-implicit Euler at 2 kHz
        a_s, a_u, comp, ft = forces(zs, vs, zu, vu, r[i], rd[i])
        comp_out[i], as_out[i], au_out[i], ft_out[i] = comp, a_s, a_u, ft
        vs += a_s * dt
        zs += vs * dt
        vu += a_u * dt
        zu += vu * dt

    a_fwd = np.zeros(n)  # gentle braking before each feature, for realism
    for _, xf, _ in trail.features:
        tf = trail.t_still + (xf - 8.0) / trail.speed
        a_fwd -= np.where((t > tf) & (t < tf + 0.8), 2.0, 0.0)

    # ground-truth airtime: tyre unloaded for at least 150 ms
    off = ft_out <= 0.0
    airtime = []
    edges = np.flatnonzero(np.diff(off.astype(int)))
    starts = [i + 1 for i in edges if off[i + 1]]
    ends = [i + 1 for i in edges if not off[i + 1]]
    for s in starts:
        e = next((e for e in ends if e > s), n - 1)
        if t[e] - t[s] >= 0.15:
            airtime.append((t[s], t[e]))
    return Truth(t, comp_out, as_out, au_out, a_fwd, ft_out, airtime)


@dataclass
class ImuStream:
    """One recorded IMU: timestamps in monotonic ns and 3-axis specific force (m/s^2)."""
    name: str
    t_mono_ns: np.ndarray
    acc: np.ndarray           # shape (n, 3), sensor frame
    R_mount: np.ndarray       # true mounting rotation (sensor -> world), for checking only


def sample_imu(name: str, truth: Truth, a_vertical: np.ndarray, rate_hz: float = 100.0,
               mount_euler_deg=(12.0, -18.0, 35.0), bias=(0.12, -0.08, 0.15),
               noise_std: float = 0.06, jitter_ms: float = 1.5, t0_ns: int = 1_000_000_000,
               clip_g: float = 16.0, seed: int = 0) -> ImuStream:
    """Turn true vertical acceleration into what a tilted, biased, noisy 100 Hz IMU records."""
    rng = np.random.default_rng(seed)
    fs_sim = 1.0 / (truth.t[1] - truth.t[0])
    # specific force in the world frame (x forward, z up): f = a - g_vec = a + [0, 0, g]
    f_world = np.stack([truth.a_forward, np.zeros_like(a_vertical), a_vertical + G], axis=1)
    sos = butter(4, 0.4 * rate_hz, fs=fs_sim, output="sos")  # sensor's internal low-pass
    f_world = sosfiltfilt(sos, f_world, axis=0)
    R = Rotation.from_euler("xyz", mount_euler_deg, degrees=True).as_matrix()
    f_sensor = f_world @ R  # = (R^T f)^T for each row: world -> sensor

    t_nom = np.arange(truth.t[0], truth.t[-1], 1.0 / rate_hz)
    t_s = np.sort(t_nom + rng.normal(0, jitter_ms * 1e-3, len(t_nom)))
    t_s = np.clip(t_s, truth.t[0], truth.t[-1])
    acc = np.stack([np.interp(t_s, truth.t, f_sensor[:, j]) for j in range(3)], axis=1)
    acc += np.asarray(bias) + rng.normal(0, noise_std, acc.shape)
    acc = np.clip(acc, -clip_g * G, clip_g * G)
    t_ns = (t0_ns + np.round(t_s * 1e9)).astype(np.int64)
    return ImuStream(name, t_ns, acc, R)


def make_ride(seed: int = 1, rate_hz: float = 100.0):
    """Convenience: simulate one ride and return (truth, frame_imu, axle_imu, bike)."""
    bike = BikeParams()
    truth = simulate_dynamics(bike, Trail(seed=seed))
    frame = sample_imu("frame", truth, truth.a_sprung, mount_euler_deg=(8.0, -15.0, 40.0),
                       bias=(0.10, -0.12, 0.08), seed=seed * 10 + 1, rate_hz=rate_hz)
    axle = sample_imu("front_axle", truth, truth.a_unsprung, mount_euler_deg=(-20.0, 10.0, -70.0),
                      bias=(-0.15, 0.05, 0.12), seed=seed * 10 + 2, rate_hz=rate_hz)
    return truth, frame, axle, bike
