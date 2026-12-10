"""Event-level and signal-level metrics (no bare accuracy)."""
from __future__ import annotations

import numpy as np


def event_f1(pred, truth, tol_s: float = 0.10) -> dict:
    """Greedy one-to-one matching of intervals: a match needs overlap or starts within tol_s.

    pred, truth: lists of (t_start_s, t_end_s).
    """
    used, tp, lat = set(), 0, []
    for ps, pe in pred:
        best = None
        for j, (ts, te) in enumerate(truth):
            if j in used:
                continue
            overlap = min(pe, te) - max(ps, ts)
            if overlap > 0 or abs(ps - ts) <= tol_s:
                best = j
                break
        if best is not None:
            used.add(best)
            tp += 1
            lat.append(ps - truth[best][0])
    fp, fn = len(pred) - tp, len(truth) - tp
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(tp=tp, fp=fp, fn=fn, precision=prec, recall=rec, f1=f1,
                mean_start_offset_ms=float(np.mean(lat) * 1e3) if lat else float("nan"))


def travel_errors(t_est, travel_est, t_true, travel_true, travel_range, mask=None) -> dict:
    """RMSE / max-travel / mean-compression errors, in mm and in % of travel range."""
    tt = np.interp(t_est, t_true, travel_true)
    m = np.ones_like(t_est, dtype=bool) if mask is None else mask
    err = travel_est[m] - tt[m]
    rmse = float(np.sqrt(np.mean(err**2)))
    max_err = float(travel_est[m].max() - tt[m].max())
    mean_err = float(travel_est[m].mean() - tt[m].mean())
    return dict(rmse_mm=rmse * 1e3, rmse_pct=100 * rmse / travel_range,
                max_travel_true_mm=float(tt[m].max() * 1e3), max_travel_err_mm=max_err * 1e3,
                mean_compression_true_mm=float(tt[m].mean() * 1e3), mean_compression_err_mm=mean_err * 1e3)
