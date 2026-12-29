"""World-frame 72-bin (5 deg) circular Bayesian multi-source azimuth tracker.

Decouples directional posterior estimation from volatile short-term STFT-DUET track IDs
so intermittent transients, moving acoustic sources, low-pass occluded paths, and
concurrent mixtures accumulate spatial evidence smoothly in world coordinates anchored
to the listener's yaw orientation.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from . import binaural
from .config import wrap_deg
from .kinematics import KinematicFrontBackSolver

N_BINS = 72
STEP_DEG = 5.0
GRID_WORLD_DEG = binaural.GRID_72_DEG
GRID_WORLD_RAD = binaural.GRID_72_RAD
GAMMAS = np.array([0.64, 0.82, 0.98], dtype=np.float64)


def _logsumexp(a: np.ndarray, axis: Optional[int] = None) -> Any:
    m = np.max(a, axis=axis, keepdims=True)
    res = m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True) + 1e-30)
    return res.squeeze(axis=axis) if axis is not None else float(res.ravel()[0])


def _circular_diffuse(probs: np.ndarray, sigma_deg: float, uniform_mix: float) -> np.ndarray:
    """Apply FFT circular Gaussian diffusion plus a uniform recovery floor."""
    if sigma_deg > 1.0:
        sigma_bins = sigma_deg / STEP_DEG
        freqs = np.fft.rfftfreq(N_BINS) * (2.0 * math.pi)
        kernel_fft = np.exp(-0.5 * (sigma_bins * freqs) ** 2)
        probs = np.fft.irfft(np.fft.rfft(probs) * kernel_fft, n=N_BINS)
        probs = np.maximum(probs, 1e-12)
    if uniform_mix > 0.0:
        u = min(0.25, max(0.0, uniform_mix))
        probs = (1.0 - u) * probs + u / N_BINS
    s = float(probs.sum())
    return probs / s if s > 1e-12 else np.full(N_BINS, 1.0 / N_BINS, dtype=np.float64)


def _rotate_rel_ll_to_world(ll_rel: np.ndarray, yaw_cw_deg: float) -> np.ndarray:
    """Interpolate a body-relative 72-bin log-likelihood onto world coordinates."""
    idx_f = ((GRID_WORLD_DEG - yaw_cw_deg + 180.0) % 360.0) / STEP_DEG
    i0 = np.floor(idx_f).astype(np.int32) % N_BINS
    i1 = (i0 + 1) % N_BINS
    frac = idx_f - np.floor(idx_f)
    return ll_rel[i0] * (1.0 - frac) + ll_rel[i1] * frac


class _WorldHypothesis:
    __slots__ = (
        "hyp_id",
        "log_p",
        "last_seen_ms",
        "last_evidence_ms",
        "updates",
        "acoustic_score",
        "yaw_min",
        "yaw_max",
        "last_yaw",
        "timbre",
        "cue_kind",
        "last_u",
        "last_tid",
        "kin_solver",
    )

    def __init__(
        self,
        hyp_id: int,
        ts_ms: float,
        yaw_cw: float,
        u_lat: float,
        cue_kind: int,
        tid: int,
        timbre: Optional[np.ndarray],
        cfg: Dict[str, Any],
    ) -> None:
        self.hyp_id = hyp_id
        self.log_p = np.full(N_BINS, -math.log(N_BINS), dtype=np.float64)
        self.last_seen_ms = ts_ms
        self.last_evidence_ms = -1e12
        self.updates = 0
        self.acoustic_score = 0.0
        self.yaw_min = yaw_cw
        self.yaw_max = yaw_cw
        self.last_yaw = yaw_cw
        self.timbre = timbre.copy() if timbre is not None else None
        self.cue_kind = cue_kind
        self.last_u = u_lat
        self.last_tid = tid
        self.kin_solver = KinematicFrontBackSolver(cfg)

    @property
    def turn_span_deg(self) -> float:
        return float(self.yaw_max - self.yaw_min)


class WorldCircularTracker:
    """Maintains up to 4 world-frame circular azimuth posteriors across track-ID transitions."""

    def __init__(self, cfg: Dict[str, Any]) -> None:
        self.cfg = cfg
        bay = cfg.get("bayesian", {})
        self.enabled = bool(bay.get("enabled", True))
        self.hemi_thresh = float(bay.get("hemi_posterior_min", 0.78))
        self.max_spread_deg = float(bay.get("max_spread_deg", 33.0))
        self.transient_ttl_ms = float(bay.get("transient_ttl_ms", 1100.0))
        self.other_ttl_ms = float(bay.get("other_ttl_ms", 700.0))
        self.evidence_ttl_ms = float(bay.get("evidence_ttl_ms", 650.0))
        self.hyps: List[_WorldHypothesis] = []
        self.epoch_id: Optional[int] = None
        self._next_id = 1

    def reset(self) -> None:
        self.hyps.clear()
        self.epoch_id = None

    def _ttl_for(self, cue_kind: int) -> float:
        return self.transient_ttl_ms if cue_kind == 0 else self.other_ttl_ms

    def _predict_all(self, ts_ms: float, listener_speed: float) -> None:
        alive: List[_WorldHypothesis] = []
        speed_boost = min(2.0, max(0.0, listener_speed / 14.0))
        for h in self.hyps:
            dt_ms = ts_ms - h.last_seen_ms
            if dt_ms < 0.0:
                alive.append(h)
                continue
            if dt_ms > self._ttl_for(h.cue_kind):
                continue
            if dt_ms > 1.0:
                dt_s = min(1.5, dt_ms / 1000.0)
                base_rate = 17.0 if h.cue_kind == 0 else (7.5 if h.cue_kind == 1 else 11.0)
                sigma = (base_rate + 4.5 * speed_boost) * math.sqrt(dt_s)
                probs = np.exp(h.log_p)
                probs = _circular_diffuse(probs, sigma, uniform_mix=0.015 * dt_s)
                h.log_p = np.log(probs)
                h.acoustic_score *= math.exp(-dt_s / 1.4)
            alive.append(h)
        self.hyps = alive

    def _associate(self, tracks: List[Dict[str, Any]], yaw_cw: float) -> Dict[int, _WorldHypothesis]:
        """Associate active lateral tracks to world hypotheses across short-term ID changes."""
        used_hyps = set()
        mapping: Dict[int, _WorldHypothesis] = {}

        hyp_pred_u: Dict[int, float] = {}
        for h in self.hyps:
            probs = np.exp(h.log_p)
            rel_rad = np.deg2rad(wrap_deg(GRID_WORLD_DEG - yaw_cw))
            u_exp = float(0.84 * np.sum(probs * np.sin(rel_rad)))
            if h.updates <= 2:
                u_exp = 0.5 * u_exp + 0.5 * h.last_u
            hyp_pred_u[h.hyp_id] = u_exp

        pairs: List[Tuple[float, int, _WorldHypothesis]] = []
        timbres: List[Optional[np.ndarray]] = []
        for ti, tr in enumerate(tracks):
            tv = np.array(
                [tr.get("t0", 0.0), tr.get("t1", 0.0), tr.get("t2", 0.0), tr.get("t3", 0.0)],
                dtype=np.float64,
            )
            tn = float(np.linalg.norm(tv))
            t_unit = (tv / tn) if tn > 1e-6 else None
            timbres.append(t_unit)
            u = float(tr["u_lat"])
            tid = int(tr["track_id"])
            for h in self.hyps:
                u_ref = hyp_pred_u[h.hyp_id]
                if abs(u) >= 0.34 and abs(h.last_u) >= 0.34 and u * h.last_u < 0:
                    continue
                du = abs(u - u_ref)
                du_last = abs(u - h.last_u)
                d_lat = min(du, du_last)
                if d_lat > 0.38:
                    continue
                cost = d_lat
                if h.last_tid == tid:
                    cost -= 0.10
                if t_unit is not None and h.timbre is not None:
                    sim = float(np.clip(np.dot(t_unit, h.timbre), -1.0, 1.0))
                    cost += 0.14 * (1.0 - sim)
                if cost <= 0.42:
                    pairs.append((cost, ti, h))

        pairs.sort(key=lambda item: item[0])
        matched_tracks = set()
        for _, ti, h in pairs:
            if ti in matched_tracks or h.hyp_id in used_hyps:
                continue
            matched_tracks.add(ti)
            used_hyps.add(h.hyp_id)
            mapping[ti] = h

        for ti, tr in enumerate(tracks):
            if ti in mapping:
                continue
            if len(self.hyps) >= 4:
                unmatched = [h for h in self.hyps if h.hyp_id not in used_hyps]
                if unmatched:
                    victim = min(unmatched, key=lambda h: h.last_seen_ms)
                    self.hyps.remove(victim)
                else:
                    continue
            nh = _WorldHypothesis(
                self._next_id,
                float(tr.get("_ts_ms", 0.0)),
                yaw_cw,
                float(tr["u_lat"]),
                int(tr.get("cue_kind", 0)),
                int(tr["track_id"]),
                timbres[ti],
                self.cfg,
            )
            self._next_id += 1
            self.hyps.append(nh)
            used_hyps.add(nh.hyp_id)
            mapping[ti] = nh
        return mapping

    def update(
        self,
        ts_ms: float,
        tracks: List[Dict[str, Any]],
        yaw_cw: float,
        epoch_id: int,
        profile: Optional[binaural.BinauralProfile],
        anchors: Dict[int, Tuple[float, float, str]],
        listener_speed: float = 0.0,
    ) -> Dict[int, Dict[str, Any]]:
        """Update world hypotheses for all active tracks and return per-track 360° estimates."""
        if not self.enabled:
            return {}
        if self.epoch_id is None or self.epoch_id != epoch_id:
            self.reset()
            self.epoch_id = epoch_id

        self._predict_all(ts_ms, listener_speed)
        live = [t for t in tracks if int(t.get("track_id", 0)) > 0 and float(t.get("rms", 0.0)) >= 0.0026]
        if not live:
            return {}
        for t in live:
            t["_ts_ms"] = ts_ms

        assoc = self._associate(live, yaw_cw)
        rel_grid_deg = wrap_deg(GRID_WORLD_DEG - yaw_cw)
        rel_grid_rad = np.deg2rad(rel_grid_deg)
        sin_rel = np.sin(rel_grid_rad)

        results: Dict[int, Dict[str, Any]] = {}
        for ti, tr in enumerate(live):
            h = assoc.get(ti)
            if h is None:
                continue
            tid = int(tr["track_id"])
            u = float(np.clip(tr["u_lat"], -1.0, 1.0))
            purity = float(tr.get("purity", 1.0))
            cue_kind = int(tr.get("cue_kind", 0))

            dyaw = abs(float(wrap_deg(yaw_cw - h.last_yaw)))
            h.last_yaw = yaw_cw
            h.last_seen_ms = ts_ms
            h.updates += 1
            h.yaw_min = min(h.yaw_min, yaw_cw)
            h.yaw_max = max(h.yaw_max, yaw_cw)
            h.last_u = u
            h.last_tid = tid
            h.cue_kind = cue_kind
            got_fresh_evidence = False
            tv = np.array(
                [tr.get("t0", 0.0), tr.get("t1", 0.0), tr.get("t2", 0.0), tr.get("t3", 0.0)],
                dtype=np.float64,
            )
            tn = float(np.linalg.norm(tv))
            if tn > 1e-6:
                t_unit = tv / tn
                if h.timbre is None:
                    h.timbre = t_unit
                else:
                    blended = 0.7 * h.timbre + 0.3 * t_unit
                    bn = float(np.linalg.norm(blended))
                    h.timbre = blended / bn if bn > 1e-6 else t_unit

            # 1. Lateral u_lat observation likelihood marginalized over gamma in [0.64, 0.82, 0.98]
            sigma_u = 0.21
            err_u = (u - GAMMAS[:, None] * sin_rel[None, :]) / sigma_u
            ll_u = _logsumexp(-0.5 * (err_u ** 2), axis=0)
            ll_u -= float(ll_u.max())
            h.log_p += 0.45 * ll_u

            # 1b. Track-ID-invariant spherical listener-turn kinematics
            h.kin_solver.push_and_solve(
                ts_ms,
                yaw_cw,
                u,
                epoch_id,
                weight=max(0.01, float(tr.get("rms", 0.05))),
                coherence=0.78 if cue_kind != 1 else 0.72,
                timbre=h.timbre,
                listener_speed=listener_speed,
            )
            k_lbl, _, _, k_rel = h.kin_solver.get_held_with_angle(ts_ms, current_yaw_cw=yaw_cw)
            kin_conflict = bool(getattr(h.kin_solver, "last_conflict", False))
            if k_lbl != "unknown":
                k_world = float(wrap_deg(yaw_cw + k_rel))
                k_d = wrap_deg(GRID_WORLD_DEG - k_world)
                h.log_p += 4.2 * (-0.5 * ((k_d / 11.0) ** 2))
                h.acoustic_score += 2.0
                got_fresh_evidence = True

            # 2. 28-band binaural & CASA glimpse acoustic log-likelihood
            bands = tr.get("bands")
            if profile is not None and bands is not None:
                is_multi = len(live) >= 2
                ll_pack = profile.log_likelihood_72(bands, u, purity=purity, multi_source=is_multi)
                if ll_pack is not None:
                    ll_rel, meta = ll_pack
                    ll_world = _rotate_rel_ll_to_world(ll_rel, yaw_cw)
                    h.log_p += ll_world
                    if meta.get("glimpse"):
                        if meta["hemi_gap"] >= 0.07:
                            p_wt = 0.78 + 0.22 * purity
                            boost = min(1.50, 0.42 + 4.8 * meta["hemi_gap"])
                            h.acoustic_score += boost * p_wt
                            got_fresh_evidence = True
                    elif meta["hemi_gap"] >= 0.08:
                        h.acoustic_score += min(1.5, 0.72 + 2.4 * meta["hemi_gap"]) * purity
                        got_fresh_evidence = True

            # 3. Direct anchor injection (pulse / kinematics / binaural / rear_shallow)
            anc = anchors.get(tid)
            if anc is not None:
                a_rel, _, a_kind = anc
                a_world = float(wrap_deg(yaw_cw + a_rel))
                if a_kind == "pulse":
                    sig, wt = 8.0, 5.2
                elif a_kind == "kinematics":
                    sig, wt = 11.0, 3.8
                elif a_kind in ("binaural", "broadband"):
                    sig, wt = 9.5, 3.6
                else:
                    sig, wt = 13.0, 2.5
                ang_d = wrap_deg(GRID_WORLD_DEG - a_world)
                ll_anc = -0.5 * ((ang_d / sig) ** 2)
                h.log_p += wt * ll_anc
                h.acoustic_score += 2.2
                got_fresh_evidence = True

            if got_fresh_evidence:
                h.last_evidence_ms = ts_ms
            else:
                probs_cur = np.exp(h.log_p - _logsumexp(h.log_p))
                if kin_conflict and (len(live) == 1 or dyaw >= 2.0):
                    probs_cur = _circular_diffuse(probs_cur, 20.0, uniform_mix=0.18 if len(live) == 1 else 0.08)
                    if len(live) == 1:
                        h.acoustic_score *= 0.60
                else:
                    forget = 0.22 if abs(u) >= 0.82 else (0.03 if len(live) >= 2 else (0.06 if dyaw < 0.8 else 0.02))
                    probs_cur = _circular_diffuse(probs_cur, 12.0 if abs(u) >= 0.82 else 4.0, uniform_mix=forget)
                h.log_p = np.log(probs_cur)

            h.log_p -= _logsumexp(h.log_p)
            probs = np.exp(h.log_p)

            p_front = float(probs[np.abs(rel_grid_deg) < 82.0].sum())
            p_back = float(probs[np.abs(rel_grid_deg) > 98.0].sum())

            evidence_fresh = (ts_ms - h.last_evidence_ms) <= self.evidence_ttl_ms
            has_evidence = evidence_fresh and (h.acoustic_score >= 1.25)
            if not has_evidence:
                continue

            if p_front >= self.hemi_thresh:
                fb_code = 1
                p_win = p_front
                hemi_mask = np.abs(rel_grid_deg) <= 90.0
            elif p_back >= self.hemi_thresh:
                fb_code = 2
                p_win = p_back
                hemi_mask = np.abs(rel_grid_deg) >= 90.0
            else:
                continue

            w_h = probs * hemi_mask
            w_sum = float(w_h.sum())
            if w_sum <= 1e-9:
                continue
            w_h /= w_sum
            mean_sin = float(np.sum(w_h * np.sin(rel_grid_rad)))
            mean_cos = float(np.sum(w_h * np.cos(rel_grid_rad)))
            r_len = float(math.hypot(mean_sin, mean_cos))
            if r_len < 0.55:
                continue
            alpha_rel = float(math.degrees(math.atan2(mean_sin, mean_cos)))
            spread_deg = float(math.degrees(math.sqrt(max(0.0, -2.0 * math.log(min(0.999999, r_len))))))

            if spread_deg > self.max_spread_deg:
                continue
            lat_pred = math.sin(math.radians(alpha_rel))
            if abs(u) >= 0.16 and u * lat_pred < -0.04:
                continue
            if abs(u) > 1.15 * abs(lat_pred) + 0.24:
                continue
            min_lat_ratio = 0.28 if len(live) >= 2 else 0.42
            if (not got_fresh_evidence) and abs(u) < min_lat_ratio * abs(lat_pred) - 0.06:
                continue
            if fb_code == 1 and abs(alpha_rel) > 90.0:
                continue
            if fb_code == 2 and abs(alpha_rel) < 90.0:
                continue

            conf = float(np.clip(p_win * (1.0 - spread_deg / 62.0), 0.28, 0.96))
            results[tid] = {
                "fb_code": fb_code,
                "fb_label": "front" if fb_code == 1 else "back",
                "alpha_rel_deg": alpha_rel,
                "confidence": conf,
                "spread_deg": float(np.clip(spread_deg, 5.0, self.max_spread_deg)),
                "multi_safe": True,
                "p_win": p_win,
            }
        return results
