"""Timestamped listener-orientation ring buffer and 180-azimuth spherical kinematic solver.

Resolves front/back cone-of-confusion ambiguity by fitting observed lateral cues
``u_lat(t) ~= gamma * sin(alpha - yaw_cw(t))`` across natural listener head/sensor
rotations, optionally estimating bounded angular velocity ``omega`` for moving sources.
"""
from __future__ import annotations

import bisect
from collections import deque
import math
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np

from .config import wrap_deg

ALPHA_GRID_DEG = np.linspace(-178.0, 180.0, 180, dtype=np.float64)
ALPHA_GRID_RAD = np.deg2rad(ALPHA_GRID_DEG)
OMEGA_GRID_DEG_S = np.array([-28.0, -14.0, 0.0, 14.0, 28.0], dtype=np.float64)


def _sample_ts(item: Tuple[float, float, int, float]) -> float:
    return item[0]


class RingHeadingSyncBuffer:
    """Bounded timestamp-interpolating buffer for clockwise-positive listener yaw samples."""

    def __init__(self, capacity: int = 256, max_gap_ms: float = 250.0, max_extrap_ms: float = 80.0) -> None:
        self.buf: Deque[Tuple[float, float, int, float]] = deque(maxlen=capacity)
        self.max_gap_ms = float(max_gap_ms)
        self.max_extrap_ms = float(max_extrap_ms)
        self.epoch_id = 0
        self.tracker_epoch: Optional[int] = None

    def reset_epoch(self) -> int:
        self.epoch_id += 1
        self.tracker_epoch = None
        self.buf.clear()
        return self.epoch_id

    def push(
        self,
        ts_ms: float,
        yaw_cw_deg: float,
        epoch_id: Optional[int] = None,
        listener_speed: float = 0.0,
    ) -> None:
        if self.buf and ts_ms < self.buf[-1][0]:
            return
        if self.buf and (epoch_id != self.tracker_epoch or ts_ms - self.buf[-1][0] > self.max_gap_ms):
            self.reset_epoch()
        self.tracker_epoch = epoch_id
        if self.buf and ts_ms == self.buf[-1][0]:
            self.buf.pop()
        self.buf.append((float(ts_ms), float(yaw_cw_deg), self.epoch_id, float(max(0.0, min(80.0, listener_speed)))))

    def query_speed(self, ts_ms: float, window_ms: float = 250.0) -> float:
        if not self.buf:
            return 0.0
        vals = [item[3] for item in self.buf if 0.0 <= ts_ms - item[0] <= window_ms]
        return float(sum(vals) / len(vals)) if vals else float(self.buf[-1][3])

    def query(self, ts_ms: float) -> Optional[Tuple[float, int]]:
        n = len(self.buf)
        if n == 0:
            return None
        if n == 1:
            s = self.buf[0]
            return (s[1], s[2]) if abs(ts_ms - s[0]) <= self.max_extrap_ms else None
        idx = bisect.bisect_left(self.buf, ts_ms, key=_sample_ts)
        if idx == 0:
            s0 = self.buf[0]
            return (s0[1], s0[2]) if (s0[0] - ts_ms) <= self.max_extrap_ms else None
        if idx >= n:
            sn = self.buf[-1]
            return (sn[1], sn[2]) if (ts_ms - sn[0]) <= self.max_extrap_ms else None
        prev = self.buf[idx - 1]
        cur = self.buf[idx]
        if abs(ts_ms - cur[0]) <= 1e-3:
            return cur[1], cur[2]
        dt = cur[0] - prev[0]
        if prev[2] != cur[2] or dt <= 1e-6 or dt > self.max_gap_ms:
            return None
        a = (ts_ms - prev[0]) / dt
        return prev[1] + a * (cur[1] - prev[1]), prev[2]


class KinematicFrontBackSolver:
    """180-azimuth spherical listener-rotation kinematic front/back solver.

    Models lateral displacement as ``u_lat(t) ~= gamma * sin(alpha - yaw_cw(t))``
    with ``gamma in [0.38, 1.10]`` and clockwise-positive listener yaw ``yaw_cw``
    (turning right increases ``yaw_cw``).
    """

    def __init__(self, cfg: Dict[str, Any]) -> None:
        self.cfg = cfg["kinematics"]
        self.clusters: List[Dict[str, Any]] = []
        self.epoch_id: Optional[int] = None
        self.held_label = "unknown"
        self.held_conf = 0.0
        self.held_ks = 0.0
        self.held_alpha_world: Optional[float] = None
        self.held_gamma = 0.72
        self.held_set_ms = -1e12
        self.held_anchor_yaw = 0.0
        self.held_anchor_u = 0.0
        self.hold_mismatch_streak = 0
        self.hold_until_ms = -1e12
        self.last_conflict = False

    def reset(self) -> None:
        self.clusters.clear()
        self.held_label = "unknown"
        self.held_conf = 0.0
        self.held_ks = 0.0
        self.held_alpha_world = None
        self.held_gamma = 0.72
        self.held_set_ms = -1e12
        self.held_anchor_yaw = 0.0
        self.held_anchor_u = 0.0
        self.hold_mismatch_streak = 0
        self.hold_until_ms = -1e12
        self.last_conflict = False

    def get_held_with_angle(
        self,
        ts_ms: float,
        current_yaw_cw: Optional[float] = None,
    ) -> Tuple[str, float, float, float]:
        if self.held_label in ("front", "back") and ts_ms <= self.hold_until_ms:
            if current_yaw_cw is not None and self.held_alpha_world is not None:
                rel = float(wrap_deg(self.held_alpha_world - float(current_yaw_cw)))
                lbl = "front" if abs(rel) <= 90.0 else "back"
                return lbl, self.held_conf, self.held_ks, rel
            return self.held_label, self.held_conf, self.held_ks, 0.0
        return "unknown", 0.0, 0.0, 0.0

    def get_held(
        self,
        ts_ms: float,
        current_yaw_cw: Optional[float] = None,
    ) -> Tuple[str, float, float]:
        lbl, conf, ks, _ = self.get_held_with_angle(ts_ms, current_yaw_cw=current_yaw_cw)
        return lbl, conf, ks

    def _fit_cluster(
        self,
        frames: List[Dict[str, Any]],
        listener_speed: float = 0.0,
    ) -> Tuple[str, float, float, Optional[float], float]:
        if len(frames) < 4 or (frames[-1]["ts_ms"] - frames[0]["ts_ms"]) < 140.0:
            return "unknown", 0.0, 0.0, None, 0.72

        yaws = np.array([f["yaw"] for f in frames], dtype=np.float64)
        us = np.array([f["u"] for f in frames], dtype=np.float64)
        ts = np.array([f["ts_ms"] for f in frames], dtype=np.float64)
        ws = np.array([f["w"] for f in frames], dtype=np.float64)
        w_sum = float(np.sum(ws))
        if w_sum <= 1e-12:
            return "unknown", 0.0, 0.0, None, 0.72
        ws /= w_sum

        yaw_span = float(np.max(yaws) - np.min(yaws))
        drift_limit = 0.25 if (listener_speed >= 6.0 and yaw_span >= 8.0) else 0.17
        for a in range(len(frames)):
            for b in range(a + 1, len(frames)):
                if (ts[b] - ts[a]) >= 140.0 and abs(yaws[b] - yaws[a]) < 2.5 and abs(us[b] - us[a]) > drift_limit:
                    return "conflict", 0.0, 0.0, None, 0.72

        min_yaw = float(
            self.cfg["yaw_span_deg_aggressive"]
            if self.cfg.get("mode") == "aggressive"
            else self.cfg["yaw_span_deg_conservative"]
        )
        if yaw_span < min_yaw or float(np.max(us) - np.min(us)) < float(self.cfg["u_span_min"]):
            return "unknown", 0.0, 0.0, None, 0.72
        if np.max(np.abs(np.diff(yaws))) > 2.0 * min_yaw:
            return "unknown", 0.0, 0.0, None, 0.72

        linear = np.abs(us) < 0.92
        if not linear.all() and (linear.sum() < 3 or np.ptp(yaws[linear]) < min_yaw):
            return "unknown", 0.0, 0.0, None, 0.72

        dt_s = (ts - ts[-1]) / 1000.0
        total_dur_s = max(0.14, float(ts[-1] - ts[0]) / 1000.0)
        mean_yaw_rate = yaw_span / total_dur_s
        constant_loss = float(np.dot(ws, (us - np.dot(ws, us)) ** 2))
        rel_now = wrap_deg(ALPHA_GRID_DEG - wrap_deg(float(yaws[-1])))
        abs_rel = np.abs(rel_now)

        def eval_omega(omega_deg_s: float) -> Tuple[str, float, float, Optional[float], float, float]:
            eff_yaws = yaws - omega_deg_s * dt_s
            s_mat = np.sin(ALPHA_GRID_RAD[None, :] - np.deg2rad(eff_yaws)[:, None])
            num = np.sum(ws[:, None] * us[:, None] * s_mat, axis=0)
            den = np.sum(ws[:, None] * (s_mat ** 2), axis=0) + 1e-5
            raw_gamma = num / den
            gamma = np.clip(raw_gamma, 0.38, 1.10)
            reg = 0.00035 * ((omega_deg_s / 14.0) ** 2)
            loss = np.sum(ws[:, None] * ((us[:, None] - gamma[None, :] * s_mat) ** 2), axis=0) + reg

            front_loss = np.where(abs_rel <= 80.0, loss, 1e9)
            back_loss = np.where(abs_rel >= 100.0, loss, 1e9)
            idx_f = int(np.argmin(front_loss))
            idx_b = int(np.argmin(back_loss))
            l_front = float(front_loss[idx_f])
            l_back = float(back_loss[idx_b])
            l_min = float(np.min(loss))
            best_rel = float(abs_rel[int(np.argmin(loss))])

            if 80.0 < best_rel < 100.0 and l_min < min(l_front, l_back) * 0.90:
                return "unknown", 0.0, 0.0, None, 0.72, math.sqrt(l_min)

            rmse_f = math.sqrt(l_front)
            rmse_b = math.sqrt(l_back)
            rmse_min = min(rmse_f, rmse_b)
            if rmse_min > float(self.cfg["rmse_max"]) or rmse_min ** 2 > 0.45 * constant_loss:
                return "conflict", 0.0, 0.0, None, 0.72, rmse_min

            rmse_diff = rmse_b - rmse_f
            kin_score = abs(rmse_diff) / (rmse_min + 0.030)
            rmse_diff_min = float(self.cfg.get("rmse_diff_min", 0.026))
            if abs(rmse_diff) >= rmse_diff_min and kin_score >= float(self.cfg["score_min"]):
                win_idx = idx_f if rmse_diff > 0.0 else idx_b
                if raw_gamma[win_idx] > 1.38 or raw_gamma[win_idx] < 0.25:
                    return "unknown", 0.0, kin_score, None, 0.72, rmse_min
                conf = max(0.0, min(1.0, kin_score / 1.5))
                alpha_w = float(ALPHA_GRID_DEG[win_idx])
                return (
                    ("front" if rmse_diff > 0.0 else "back"),
                    conf,
                    kin_score,
                    alpha_w,
                    float(gamma[win_idx]),
                    rmse_min,
                )
            return "unknown", 0.0, kin_score, None, 0.72, rmse_min

        res0 = eval_omega(0.0)
        if res0[3] is not None or yaw_span < 12.0:
            return res0[:5]

        best_dyn = res0
        for om in OMEGA_GRID_DEG_S:
            if om == 0.0 or abs(om) > 0.45 * mean_yaw_rate:
                continue
            cand = eval_omega(float(om))
            if cand[3] is not None and (best_dyn[3] is None or cand[5] < best_dyn[5]):
                best_dyn = cand
        return best_dyn[:5]

    def push_and_solve(
        self,
        ts_ms: float,
        yaw_cw_deg: float,
        u_lat: float,
        epoch_id: int,
        weight: float = 1.0,
        coherence: float = 1.0,
        timbre: Optional[np.ndarray] = None,
        listener_speed: float = 0.0,
    ) -> Tuple[str, float, float]:
        if self.epoch_id is None or self.epoch_id != epoch_id:
            self.reset()
            self.epoch_id = epoch_id

        coh_min = float(self.cfg.get("coh_min", 0.48))
        if coherence < coh_min:
            return self.get_held(ts_ms)

        win_ms = float(self.cfg.get("window_ms", 1150.0))
        recency_ms = min(650.0, win_ms)
        hold_ms = float(self.cfg.get("hold_ms", 1200.0))

        alive: List[Dict[str, Any]] = []
        for cl in self.clusters:
            cl["frames"] = [f for f in cl["frames"] if (ts_ms - f["ts_ms"]) <= win_ms]
            if cl["frames"]:
                cl["energy"] = sum(f["w"] for f in cl["frames"])
                alive.append(cl)
        self.clusters = alive

        entry = {
            "ts_ms": float(ts_ms),
            "yaw": float(yaw_cw_deg),
            "u": float(u_lat),
            "w": max(1e-4, float(weight) * float(coherence)),
            "timbre": timbre,
        }

        if timbre is not None:
            best_c = None
            best_sim = -1.0
            for cl in self.clusters:
                if cl["cent"] is not None:
                    sim = float(np.dot(timbre, cl["cent"]))
                    if sim > best_sim:
                        best_sim = sim
                        best_c = cl
            if best_c is not None and best_sim >= 0.72 and (ts_ms - best_c["frames"][-1]["ts_ms"]) <= recency_ms:
                best_c["frames"].append(entry)
                wsum = sum(f["w"] for f in best_c["frames"])
                cent = sum(f["w"] * f["timbre"] for f in best_c["frames"] if f["timbre"] is not None) / max(1e-9, wsum)
                cn = float(np.linalg.norm(cent))
                if cn > 1e-9:
                    best_c["cent"] = cent / cn
                best_c["energy"] = wsum
            else:
                self.clusters.append({"cent": timbre.copy(), "energy": entry["w"], "frames": [entry]})
                if len(self.clusters) > 3:
                    self.clusters.sort(key=lambda c: c["energy"], reverse=True)
                    self.clusters = self.clusters[:3]
        else:
            if self.clusters and (ts_ms - self.clusters[0]["frames"][-1]["ts_ms"]) <= recency_ms:
                self.clusters[0]["frames"].append(entry)
                self.clusters[0]["energy"] = sum(f["w"] for f in self.clusters[0]["frames"])
            else:
                self.clusters = [{"cent": None, "energy": entry["w"], "frames": [entry]}]

        self.clusters.sort(key=lambda c: c["energy"], reverse=True)
        top_e = self.clusters[0]["energy"]
        refreshed = False
        self.last_conflict = False
        for cl in self.clusters:
            if cl["energy"] < 0.40 * top_e or cl["frames"][-1] is not entry:
                continue
            label, conf, ks, alpha, gamma_fit = self._fit_cluster(cl["frames"], listener_speed=listener_speed)
            if label == "conflict":
                self.hold_until_ms = -1e12
                self.hold_mismatch_streak = 0
                self.last_conflict = True
            elif alpha is not None:
                self.held_label, self.held_conf, self.held_ks = label, conf, ks
                self.held_alpha_world = alpha
                self.held_gamma = gamma_fit
                self.held_set_ms = ts_ms
                self.held_anchor_yaw = float(yaw_cw_deg)
                self.held_anchor_u = float(u_lat)
                self.hold_mismatch_streak = 0
                self.hold_until_ms = ts_ms + hold_ms
                refreshed = True
            break

        if not refreshed and self.held_alpha_world is not None and ts_ms <= self.hold_until_ms:
            u_pred = self.held_gamma * math.sin(
                math.radians(float(wrap_deg(self.held_alpha_world - float(yaw_cw_deg))))
            )
            stationary_drift = (
                abs(float(wrap_deg(float(yaw_cw_deg) - self.held_anchor_yaw))) < 2.5
                and (ts_ms - self.held_set_ms) >= 140.0
                and abs(float(u_lat) - self.held_anchor_u) > 0.15
            )
            if stationary_drift:
                self.hold_until_ms = -1e12
                self.hold_mismatch_streak = 0
            elif abs(float(u_lat)) < 0.90 and abs(float(u_lat) - u_pred) > 0.16:
                self.hold_mismatch_streak += 1
                if self.hold_mismatch_streak >= 2 or abs(float(u_lat) - u_pred) > 0.25:
                    self.hold_until_ms = -1e12
                    self.hold_mismatch_streak = 0
            else:
                self.hold_mismatch_streak = 0
        return self.get_held(ts_ms, current_yaw_cw=yaw_cw_deg)


class SingleSourceBearing:
    """Midline-crossing kinematic bearing fallback for unsplit broadband stereo frames."""

    def __init__(self, cfg: Dict[str, Any]) -> None:
        self.solver = KinematicFrontBackSolver(cfg)
        self.last_ms: float = -1

    def reset(self) -> None:
        self.solver.reset()
        self.last_ms = -1

    def update(
        self,
        now: float,
        packet: Optional[Dict[str, Any]],
        ring: RingHeadingSyncBuffer,
        yaw: float,
        locked: bool,
        source_count: int,
        ring_delay_ms: float = 0.0,
    ) -> Tuple[str, float, float, float]:
        unknown = ("unknown", 0.0, 0.0, 0.0)
        if not locked or source_count > 1 or (packet and packet.get("near_field_mask", False)):
            self.reset()
            return unknown
        if not packet or packet.get("state_code", 1) != 1:
            return unknown
        ts = float(packet["utc_ms"])
        peak = max(float(packet["rms_l"]), float(packet["rms_r"]))
        if ts < self.last_ms or not -50 <= now - ts <= 150 or peak < 0.0038:
            return unknown
        q = ring.query(ts - ring_delay_ms)
        if q is None:
            return unknown
        u = float(np.clip(1.18 * float(packet["pan_dir"]), -1.0, 1.0))
        if ts > self.last_ms:
            if ts - self.last_ms > ring.max_gap_ms:
                self.solver.reset()
            self.last_ms = ts
            bands = np.log(
                np.array([packet.get("low_peak", peak), packet.get("core_peak", peak), peak], dtype=np.float64) + 1e-6
            )
            bands -= bands.mean()
            bands /= max(1e-9, float(np.linalg.norm(bands)))
            self.solver.push_and_solve(
                ts,
                q[0],
                u,
                q[1],
                weight=peak,
                coherence=0.82 if packet.get("hrtf_core_active", True) else 0.58,
                timbre=bands,
            )
        label, conf, score, angle = self.solver.get_held_with_angle(now, yaw)
        if source_count or label == "unknown" or abs(u) > 0.25 or abs(math.sin(math.radians(angle)) - u) > 0.20:
            return unknown
        return label, conf, score, angle
