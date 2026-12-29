"""28-band binaural cross-spectral template matching and CASA robust glimpse likelihood.

Implements:
  - Folded near/far ear ILD + normalized cross-spectral phase feature extraction
    with static inter-channel gain bias compensation.
  - Small-angle frontal (``shallow``) and near-rear pinna-phase (``rear_shallow``)
    azimuth estimators.
  - Coherence-weighted 33-template L2 distance with a zero-IPD (pure amplitude-panned
    non-HRTF) null-hypothesis gate.
  - Computational Auditory Scene Analysis (CASA) bounded-Gaussian inlier glimpse
    72-azimuth log-likelihood for partially masked multi-source mixtures.
  - Temporal/disjoint-window corroborators (``ConsecutiveMatches``, ``BroadbandCheck``,
    ``FilteredCheck``).
"""
from __future__ import annotations

from collections import deque
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .config import DEFAULT_PROFILE_PATH

BANDS = 28
GRID_72_DEG = np.arange(-180.0, 180.0, 5.0, dtype=np.float64)
GRID_72_RAD = np.deg2rad(GRID_72_DEG)


def validate_bands(
    bands: Any,
    lateral: Optional[float] = None,
    min_lat: float = 0.17,
    max_lat: float = 1.0,
) -> Optional[np.ndarray]:
    """Validate a ``(28, 4)`` ``[L, R, Re, Im]`` cross-spectral band matrix."""
    if bands is None:
        return None
    if lateral is not None and not (min_lat <= abs(lateral) <= max_lat):
        return None
    b = np.asarray(bands, dtype=float)
    if b.shape != (BANDS, 4) or not np.isfinite(b).all() or (b[:, :2] < 0).any():
        return None
    return b


def features(bands: np.ndarray, side: int, channel_bias_db: float = 0.0) -> np.ndarray:
    """Fold left/right channels into near/far ear order while preserving cross-phase.

    ``channel_bias_db`` optionally compensates a static right-vs-left gain offset (dB).
    """
    left, right, real, imag = bands.T
    if channel_bias_db != 0.0:
        gain = 10.0 ** (-channel_bias_db / 10.0)
        right = right * gain
        root = gain ** 0.5
        real = real * root
        imag = imag * root
    cross = (real + (1j * side) * imag) / np.sqrt(left * right + 1e-20)
    level = np.log((right + 1e-10) / (left + 1e-10)) * side / 3.0
    return np.column_stack((level, cross.real, cross.imag))


def estimate_shallow_weighted(
    x: np.ndarray,
    weights: np.ndarray,
    frontal_phase: Optional[np.ndarray],
    level: float,
    side: int,
    lateral: float,
    scale_bounds: Tuple[float, float],
    err_max_sq: float,
    diff_max: float,
    check_lateral_arc: bool = True,
) -> Optional[float]:
    """Weighted ILD + interaural phase-slope shallow frontal angle estimator."""
    if frontal_phase is None:
        return None
    phase = np.arctan2(x[:, 2], x[:, 1])
    w = weights.copy()
    w[7:10] = 0.0
    w_sum = float(w.sum())
    if w_sum <= 1e-10:
        return None
    scale = float((frontal_phase * w) @ phase / max(1e-10, float((frontal_phase * w) @ frontal_phase)))
    err = float(w @ ((phase - scale * frontal_phase) ** 2) / w_sum)
    ild = float(np.degrees(np.arctan(1.5 * level)))
    ipd = float(np.degrees(np.arctan(0.58 * scale)))
    small = 0.5 * (ild + ipd)
    if not (scale_bounds[0] < scale < scale_bounds[1] and err < err_max_sq and abs(ipd - ild) <= diff_max):
        return None
    if not (10.0 < small < 43.0):
        return None
    if check_lateral_arc and abs(lateral) >= 1.1 * np.sin(np.radians(small)) + 0.18:
        return None
    return float(side * small)


class BinauralProfile:
    """Calibrated 28-band binaural cross-spectral template bank and likelihood evaluator."""

    def __init__(self, path: Path | str = DEFAULT_PROFILE_PATH, channel_bias_db: float = 0.0) -> None:
        self.channel_bias_db = float(channel_bias_db)
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        self.angles = np.asarray(data["angles"], dtype=float)
        self.templates = np.asarray(data["templates"], dtype=float)
        self.front = self.angles < 90
        if (
            data["format"] != 1
            or self.angles.ndim != 1
            or self.templates.shape != (len(self.angles), BANDS, 3)
            or not self.front.any()
            or self.front.all()
            or not np.all((self.angles > 0) & (self.angles < 180))
            or not np.isfinite(self.templates).all()
        ):
            raise ValueError("Invalid binaural calibration profile")
        extra = data.get("crossing")
        self.grid, self.bank = self.angles, self.templates
        if extra is not None:
            angles = np.asarray(extra["angles"], dtype=float)
            bank = np.asarray(extra["templates"], dtype=float)
            if (
                angles.ndim != 1
                or bank.shape != (len(angles), BANDS, 3)
                or not np.isfinite(bank).all()
                or not np.all((angles > 0) & (angles < 180))
            ):
                raise ValueError("Invalid lateral-crossing calibration")
            self.grid = np.concatenate((self.angles, angles))
            self.bank = np.concatenate((self.templates, bank))
        self.forward = self.grid < 80
        self.behind = self.grid > 100
        self.ambiguous = ~(self.forward | self.behind)
        self.frontal_phase: Optional[np.ndarray] = None
        if extra is not None:
            k = int(np.argmin(self.angles))
            if 40 <= self.angles[k] <= 45:
                self.frontal_phase = np.arctan2(self.templates[k, :, 2], self.templates[k, :, 1])
        self.rear_phase: Optional[np.ndarray] = None
        self.ext_angles: Optional[np.ndarray] = None
        self.ext_templates: Optional[np.ndarray] = None
        self.ext_var: Optional[np.ndarray] = None
        ext = data.get("extended")
        if ext is not None:
            ea = np.asarray(ext["angles"], dtype=float)
            et = np.asarray(ext["templates"], dtype=float)
            es = np.asarray(ext["stds"], dtype=float)
            if (
                ea.ndim == 1
                and et.shape == (len(ea), BANDS, 3)
                and es.shape == (len(ea), BANDS, 3)
                and np.isfinite(ea).all()
                and np.isfinite(et).all()
                and np.isfinite(es).all()
            ):
                self.ext_angles = ea
                self.ext_templates = et
                self.ext_var = np.maximum(es, 0.16) ** 2
                t_coh = np.sqrt(np.maximum(1e-8, et[:, :, 1] ** 2 + et[:, :, 2] ** 2))
                self.ext_ut_re = et[:, :, 1] / t_coh
                self.ext_ut_im = et[:, :, 2] / t_coh
                if "rear_phase" in ext:
                    rp = np.asarray(ext["rear_phase"], dtype=float)
                    if rp.shape == (BANDS,) and np.isfinite(rp).all():
                        self.rear_phase = rp
        if self.rear_phase is None:
            kr = int(np.argmax(self.angles))
            if 145 <= self.angles[kr] <= 165:
                self.rear_phase = np.arctan2(self.templates[kr, :, 2], self.templates[kr, :, 1])
        self.has_boundary = bool(self.ambiguous.any())
        if not (self.forward.any() and self.behind.any()):
            raise ValueError("Profile must cover both front and rear hemispheres")

    def extract_features(self, bands: np.ndarray, side: int) -> np.ndarray:
        return features(bands, side, self.channel_bias_db)

    def shallow(self, bands: Any, lateral: float) -> Optional[float]:
        """Small-angle frontal azimuth estimate from folded ILD and split low/high phase slope."""
        if self.frontal_phase is None:
            return None
        b = validate_bands(bands, lateral, min_lat=0.18, max_lat=0.80)
        if b is None:
            return None
        side = 1 if lateral > 0 else -1
        x = self.extract_features(b, side)
        level = float(x[:, 0].mean())
        if not 0.08 < level < 0.56:
            return None
        power = b[:, 0] + b[:, 1]
        coherent = (x[:, 1:] ** 2).sum(axis=1)
        good = (power > power.max() * 1e-5) & (coherent > 0.36)
        if (
            good.sum() < 22
            or good[:7].sum() < 5
            or good[10:27].sum() < 13
            or good[-7:].sum() < 4
            or coherent.max() > 1.01
        ):
            return None
        phase = np.arctan2(x[:, 2], x[:, 1])

        def fit(region: slice) -> Tuple[float, float]:
            m = good[region]
            u, v = self.frontal_phase[region][m], phase[region][m]
            scale = float((u @ v) / max(1e-8, float(u @ u)))
            return scale, float(np.sqrt(np.mean((v - scale * u) ** 2)))

        low, dl = fit(slice(0, 7))
        high, dh = fit(slice(10, 27))
        if not (0.16 <= low <= 1.5 and 0.20 <= high <= 1.5 and abs(low - high) < 0.40 and dl < 0.28 and dh < 0.36):
            return None
        level_angle = float(np.degrees(np.arctan(1.5 * level)))
        phase_angle = float(np.degrees(np.arctan(0.58 * high)))
        if abs(level_angle - phase_angle) > 8.0:
            return None
        angle = 0.5 * (level_angle + phase_angle)
        if angle > 38.0 or abs(lateral) > 1.1 * np.sin(np.radians(angle)) + 0.18:
            return None
        return side * float(angle)

    def rear_shallow(self, bands: Any, lateral: float) -> Optional[float]:
        """Near-rear azimuth estimate (146..174 deg) using rear pinna phase and high-band ILD contrast."""
        if self.rear_phase is None or self.frontal_phase is None:
            return None
        b = validate_bands(bands, lateral, min_lat=0.14, max_lat=0.72)
        if b is None:
            return None
        side = 1 if lateral > 0 else -1
        x = self.extract_features(b, side)
        power = b[:, 0] + b[:, 1]
        p_max = float(power.max())
        if p_max <= 1e-12:
            return None
        coherent = (x[:, 1:] ** 2).sum(axis=1)
        good = (power > p_max * 1e-5) & (coherent > 0.30)
        if coherent.max() > 1.01 or good.sum() < 15 or good[10:27].sum() < 8:
            return None
        w = np.where(good, np.clip((coherent - 0.15) / 0.50, 0.1, 1.0), 0.0)
        phase = np.arctan2(x[:, 2], x[:, 1])

        def fit_phase(ref_phase: np.ndarray, region: slice) -> Optional[Tuple[float, float]]:
            wr = w[region]
            if float(wr.sum()) < 1.5:
                return None
            u = ref_phase[region]
            v = phase[region]
            sc = float((u * wr) @ v / max(1e-8, float((u * wr) @ u)))
            diff = np.arctan2(np.sin(v - sc * u), np.cos(v - sc * u))
            err = float(np.sqrt((wr @ (diff ** 2)) / float(wr.sum())))
            return sc, err

        r_hi = fit_phase(self.rear_phase, slice(10, 27))
        f_hi = fit_phase(self.frontal_phase, slice(10, 27))
        if r_hi is None or f_hi is None:
            return None
        r_sc, r_err = r_hi
        _, f_err = f_hi
        if not (0.20 <= r_sc <= 1.45 and r_err < 0.72 and r_err + 0.10 < f_err):
            return None
        if self.ext_templates is not None and self.ext_angles is not None:
            bw = np.where(good, np.clip((coherent - 0.10) / 0.50, 0.1, 1.0), 0.05)
            d2 = np.minimum(((self.ext_templates - x[None, :, :]) ** 2).sum(axis=2), 2.0)
            dist_ext = np.sqrt((d2 @ bw) / (bw.sum() + 1e-9))
            front_best = float(dist_ext[self.ext_angles <= 55.0].min())
            rear_mask = self.ext_angles >= 140.0
            rear_best = float(dist_ext[rear_mask].min())
            if rear_best + 0.10 >= front_best or rear_best > 0.44:
                return None
            r_angs = self.ext_angles[rear_mask]
            r_d = dist_ext[rear_mask]
            weights_a = np.exp(-(r_d - rear_best) / 0.06)
            est_ang = float(np.clip((r_angs @ weights_a) / max(1e-9, weights_a.sum()), 146.0, 173.0))
            return float(side * est_ang)
        level = float(x[:, 0] @ w / max(1e-9, w.sum()))
        if not (0.04 < level < 0.65):
            return None
        off_rear = float(np.clip(np.degrees(np.arctan(1.25 * level)), 7.0, 34.0))
        return float(side * (180.0 - off_rear))

    def _glimpse_log_likelihood_72(
        self,
        x: np.ndarray,
        power: np.ndarray,
        p_max: float,
        coh_sq: np.ndarray,
        lateral: float,
        side: int,
        purity: float,
        multi_source: bool,
    ) -> Optional[Tuple[np.ndarray, Dict[str, Any]]]:
        """CASA robust glimpse matcher for multi-source spectral overlap and diffuse mixtures.

        Uses a bounded Gaussian inlier kernel in coherence-invariant unit-phase + soft-ILD space
        so uncontaminated spectral glimpses resolve Front/Back hemisphere accurately even when
        30..50% of frequency bands suffer concurrent interference, while rejecting zero-IPD panning.
        """
        assert self.ext_templates is not None and self.ext_angles is not None
        coh = np.sqrt(np.maximum(0.0, coh_sq))
        active = (power > p_max * 1e-5) & (coh_sq > 0.20)
        n_act = int(active.sum())
        if n_act < 8:
            return None
        w = np.where(active, np.clip(coh_sq, 0.0, 1.0), 0.0)
        w_sum = float(w.sum())
        if w_sum < 3.0:
            return None
        w_hi = w.copy()
        w_hi[:7] = 0.0
        w_hi_sum = float(w_hi.sum())
        if w_hi_sum < 1.8:
            return None

        ux_r = x[:, 1] / np.maximum(coh, 1e-6)
        ux_i = x[:, 2] / np.maximum(coh, 1e-6)
        ph_d2 = (self.ext_ut_re - ux_r[None, :]) ** 2 + (self.ext_ut_im - ux_i[None, :]) ** 2
        ild_d2 = (self.ext_templates[:, :, 0] - x[None, :, 0]) ** 2
        # Concurrent opposite-side sources compress broadband ILD while preserving glimpse phase
        ph_wt = 0.86 if multi_source else 0.72
        ild_wt = 1.0 - ph_wt
        err2 = ph_wt * ph_d2 + ild_wt * np.minimum(ild_d2, 1.5)

        sigma2 = 0.20
        glimpse = np.exp(-0.5 * err2 / sigma2)
        score = (glimpse @ w) / w_sum
        inlier_n = (glimpse * active[None, :]).sum(axis=1)
        score_hi = (glimpse @ w_hi) / w_hi_sum

        null_ph_d2 = (ux_r - 1.0) ** 2 + ux_i ** 2
        null_score = float((np.exp(-0.5 * (ph_wt * null_ph_d2) / sigma2) @ w) / w_sum)

        fwd_m = self.ext_angles <= 75.0
        bck_m = self.ext_angles >= 105.0
        side_m = (~fwd_m) & (~bck_m)
        best_f = float(score[fwd_m].max())
        best_b = float(score[bck_m].max())
        best_s = float(score[side_m].max()) if side_m.any() else 0.0
        best_k = int(np.argmax(score))
        best_ang_abs = float(self.ext_angles[best_k])
        best_sc = float(score[best_k])
        best_inliers = float(inlier_n[best_k])
        hemi_gap = abs(best_f - best_b)

        hi_f = float(score_hi[fwd_m].max())
        hi_b = float(score_hi[bck_m].max())
        hi_gap = (hi_f - hi_b) if best_ang_abs < 90.0 else (hi_b - hi_f)

        min_sc = 0.32 if multi_source else 0.48
        min_in = 6.0 if multi_source else 8.0
        min_hgap = 0.07 if multi_source else 0.18
        min_higap = 0.07 if multi_source else 0.17
        min_null_adv = 0.05 if multi_source else 0.13
        if best_sc < min_sc or best_inliers < min_in:
            return None
        if best_s > max(best_f, best_b) - 0.025:
            return None
        if hemi_gap < min_hgap or hi_gap < min_higap:
            return None
        if best_sc < null_score + min_null_adv:
            return None
        inlier_w = w * glimpse[best_k]
        iw_sum = max(1e-9, float(inlier_w.sum()))
        d_null_in = float(np.sqrt((null_ph_d2 @ inlier_w) / iw_sum))
        if d_null_in < 0.38:
            return None
        t_dev_r = self.ext_ut_re[best_k] - 1.0
        t_dev_i = self.ext_ut_im[best_k]
        x_dev_r = ux_r - 1.0
        x_dev_i = ux_i
        ph_proj = float(np.sum(inlier_w * (t_dev_r * x_dev_r + t_dev_i * x_dev_i))) / (
            float(np.sum(inlier_w * (t_dev_r ** 2 + t_dev_i ** 2))) + 1e-9
        )
        if ph_proj < 0.35:
            return None
        # Low-IPD cliff guard for 10..15 deg shallow templates
        if best_ang_abs <= 17.5:
            ild_obs = float(np.sum(inlier_w * x[:, 0]) / iw_sum)
            ild_tpl = float(np.sum(inlier_w * self.ext_templates[best_k, :, 0]) / iw_sum)
            if ild_obs > ild_tpl + 0.22:
                return None
        if best_ang_abs <= 28.0 and abs(lateral) > 1.10 * float(np.sin(np.radians(best_ang_abs))) + 0.18:
            return None

        pseudo_d = 1.0 - score
        opp_penalty = 0.45 * min(1.0, max(0.0, (abs(lateral) - 0.12) / 0.30))
        abs_grid = np.abs(GRID_72_DEG)
        edge_pad = np.maximum(0.0, 10.0 - abs_grid) * 0.015 + np.maximum(0.0, abs_grid - 170.0) * 0.015
        interp_d = np.interp(abs_grid, self.ext_angles, pseudo_d) + edge_pad
        same_side = (
            (GRID_72_DEG * side > 0)
            | ((abs_grid == 0.0) & (abs(lateral) < 0.22))
            | ((abs_grid == 180.0) & (abs(lateral) < 0.22))
        )
        eff_d = np.where(same_side, interp_d, interp_d + opp_penalty)

        pur_scale = float(np.clip((purity - 0.15) / 0.85, 0.50, 1.0))
        in_scale = min(1.0, best_inliers / 10.0)
        gap_scale = float(np.clip(hemi_gap / 0.16, 0.55, 1.45))
        temp = 13.0 * pur_scale * in_scale * gap_scale
        ll = -temp * (eff_d - float(eff_d.min()))
        best_idx = int(np.argmin(eff_d))
        return ll, {
            "best_angle": float(GRID_72_DEG[best_idx]),
            "best_score": float(1.0 - best_sc),
            "hemi_gap": hemi_gap,
            "hi_gap": hi_gap,
            "occluded": False,
            "n_sup": n_act,
            "inliers": best_inliers,
            "temp": temp,
            "glimpse": True,
        }

    def log_likelihood_72(
        self,
        bands: Any,
        lateral: float,
        purity: float = 1.0,
        multi_source: bool = False,
    ) -> Optional[Tuple[np.ndarray, Dict[str, Any]]]:
        """Compute calibrated 72-bin (5 deg) acoustic log-likelihood over ``[-180..175]`` deg.

        Applies unbiased coherence-weighted L2 template matching with zero-IPD null-hypothesis
        rejection on clean spectra, falling back to CASA glimpse matching under partial masking.
        """
        if self.ext_templates is None or self.ext_angles is None or purity < 0.18:
            return None
        b = validate_bands(bands, lateral, min_lat=0.14, max_lat=1.0)
        if b is None:
            return None
        side = 1 if lateral >= 0 else -1
        x = self.extract_features(b, side)
        power = b[:, 0] + b[:, 1]
        p_max = float(power.max())
        if p_max <= 1e-12:
            return None
        coh_sq = (x[:, 1:] ** 2).sum(axis=1)
        if coh_sq.max() > 1.02:
            return None
        active_pow = power > p_max * 1e-5
        supported = active_pow & (coh_sq > 0.30)
        n_sup = int(supported.sum())
        q = supported.reshape(4, 7).sum(axis=1)
        if n_sup < 12 or int(q[:3].min()) < 2:
            return self._glimpse_log_likelihood_72(x, power, p_max, coh_sq, lateral, side, purity, multi_source)

        # Down-weight low-pass occluded upper bands smoothly without distorting L2 scale
        occluded = int(q[3]) < 2
        if occluded and int(q[:3].sum()) < 13:
            return self._glimpse_log_likelihood_72(x, power, p_max, coh_sq, lateral, side, purity, multi_source)
        w = np.where(active_pow, 0.35 + np.clip(coh_sq, 0.0, 1.0), 0.05)
        if occluded:
            w[21:] *= 0.22
        w_sum = float(w.sum())
        if w_sum < 4.0:
            return self._glimpse_log_likelihood_72(x, power, p_max, coh_sq, lateral, side, purity, multi_source)

        loss = np.minimum(((self.ext_templates - x[None, :, :]) ** 2).sum(axis=2), 2.0)
        dist = np.sqrt((loss @ w) / w_sum)

        fwd_m = self.ext_angles <= 75.0
        bck_m = self.ext_angles >= 105.0
        side_m = (~fwd_m) & (~bck_m)
        best_f = float(dist[fwd_m].min())
        best_b = float(dist[bck_m].min())
        best_side = float(dist[side_m].min()) if side_m.any() else 9.0
        best_k = int(np.argmin(dist))
        best_ang_abs = float(self.ext_angles[best_k])
        best_all = float(dist[best_k])
        hemi_gap = abs(best_f - best_b)

        max_dist = 0.40 if (occluded or best_ang_abs <= 30.0) else 0.47
        if best_all > max_dist:
            return self._glimpse_log_likelihood_72(x, power, p_max, coh_sq, lateral, side, purity, multi_source)
        if best_ang_abs <= 28.0 and abs(lateral) > 1.10 * float(np.sin(np.radians(best_ang_abs))) + 0.16:
            return self._glimpse_log_likelihood_72(x, power, p_max, coh_sq, lateral, side, purity, multi_source)
        low_err = float(np.sqrt((loss[best_k, :7] @ w[:7]) / max(1e-9, float(w[:7].sum()))))
        if low_err > 0.44:
            return self._glimpse_log_likelihood_72(x, power, p_max, coh_sq, lateral, side, purity, multi_source)
        if best_side + 0.025 < min(best_f, best_b):
            return None
        min_gap = 0.12 if (occluded or best_ang_abs <= 30.0 or best_ang_abs >= 155.0) else 0.08
        if hemi_gap < min_gap:
            return None

        # Zero-IPD (pure amplitude-panned stereo) null-hypothesis gate:
        # Genuine binaural HRTF exhibits frequency-dependent interaural phase across the 28 bands,
        # so the winning template must beat zero-IPD (coh, 0) and project positively onto its phase departure.
        coh = np.sqrt(np.maximum(0.0, coh_sq))
        t_win = self.ext_templates[best_k]
        d_ph_tpl = float(np.sqrt((((x[:, 1] - t_win[:, 1]) ** 2 + (x[:, 2] - t_win[:, 2]) ** 2) @ w) / w_sum))
        d_ph_null = float(np.sqrt((((x[:, 1] - coh) ** 2 + (x[:, 2]) ** 2) @ w) / w_sum))
        t_dev = np.column_stack((t_win[:, 1] - 1.0, t_win[:, 2]))
        x_dev = np.column_stack((x[:, 1] - coh, x[:, 2]))
        ph_proj = float(np.sum(w[:, None] * t_dev * x_dev)) / (float(np.sum(w[:, None] * (t_dev ** 2))) + 1e-9)
        if d_ph_null < 0.22 or (d_ph_null - d_ph_tpl) < 0.06 or ph_proj < 0.35:
            return None

        opp_penalty = 0.45 * min(1.0, max(0.0, (abs(lateral) - 0.12) / 0.30))
        abs_grid = np.abs(GRID_72_DEG)
        edge_pad = np.maximum(0.0, 10.0 - abs_grid) * 0.015 + np.maximum(0.0, abs_grid - 170.0) * 0.015
        interp_d = np.interp(abs_grid, self.ext_angles, dist) + edge_pad
        same_side = (
            (GRID_72_DEG * side > 0)
            | ((abs_grid == 0.0) & (abs(lateral) < 0.22))
            | ((abs_grid == 180.0) & (abs(lateral) < 0.22))
        )
        eff_d = np.where(same_side, interp_d, interp_d + opp_penalty)

        sup_scale = min(1.0, n_sup / 22.0)
        occ_scale = 0.72 if occluded else 1.0
        pur_scale = float(np.clip((purity - 0.20) / 0.80, 0.25, 1.0))
        qual_scale = float(np.clip((max_dist + 0.06 - best_all) / 0.26, 0.25, 1.0))
        gap_scale = float(np.clip(hemi_gap / 0.22, 0.35, 1.15))
        temp = 5.2 * sup_scale * occ_scale * pur_scale * qual_scale * gap_scale

        ll = -temp * (eff_d - float(eff_d.min()))
        best_idx = int(np.argmin(eff_d))
        return ll, {
            "best_angle": float(GRID_72_DEG[best_idx]),
            "best_score": best_all,
            "hemi_gap": hemi_gap,
            "occluded": occluded,
            "n_sup": n_sup,
            "temp": temp,
        }

    def split_match(
        self,
        parts: Any,
        lateral: float,
        match: Optional[Tuple[float, float]],
    ) -> Optional[Tuple[float, float]]:
        """Corroborate a single-packet template match using two disjoint sub-windows."""
        if parts is None or match is None:
            return None
        front = 32 <= abs(match[0]) <= 70
        if not (110 <= abs(match[0]) <= 156 or front):
            return None
        if match[1] < (0.70 if front else 0.56):
            return None
        floor = 0.60 if front else 0.48
        arr = np.asarray(parts, dtype=float)
        if arr.shape != (2, BANDS, 4) or not np.isfinite(arr).all():
            return None
        levels = arr[:, :, :2].sum(axis=(1, 2))
        if min(levels) < 0.06 * max(levels):
            return None
        a = self.match(arr[0], lateral)
        if a is None or a[1] < floor or abs(a[0] - match[0]) > 5:
            return None
        b = self.match(arr[1], lateral)
        if b is None or b[1] < floor or abs(b[0] - match[0]) > 5 or abs(a[0] - b[0]) > 5:
            return None
        return match[0], min(0.55, a[1], b[1])

    def match(
        self,
        bands: Any,
        lateral: float,
        continuing: Optional[float] = None,
        boundary_seen: Optional[List[int]] = None,
    ) -> Optional[Tuple[float, float]]:
        """Direct single-frame binaural template match returning ``(signed_angle_deg, confidence)``."""
        b = validate_bands(bands, lateral, min_lat=0.25, max_lat=1.0)
        if b is None:
            return None
        side = 1 if lateral > 0 else -1
        x = self.extract_features(b, side)
        power = b[:, 0] + b[:, 1]
        coherence_sq = (x[:, 1:] ** 2).sum(axis=1)
        supported = (coherence_sq > 0.36) & (power > 1e-5 * power.max())
        quarters = supported.reshape(4, -1).sum(axis=1)
        occluded = quarters[3] < 2
        if (
            supported.sum() < BANDS // 2
            or quarters[:3].min() < 2
            or (occluded and (quarters[:3].sum() < 14 or (quarters[3] == 0 and quarters[2] < 6)))
            or x[:, 0].mean() < 0.33
        ):
            return None
        weights = 0.5 + np.minimum(coherence_sq, 1.0)
        if occluded:
            weights = np.where(supported, weights, 0.10)
        loss = np.minimum(((self.bank - x) ** 2).sum(axis=2), 2.0)
        distance = np.sqrt((loss @ weights) / weights.sum())
        boundary = np.inf
        if self.has_boundary:
            boundary = float(distance[self.ambiguous].min())
            distance[self.ambiguous] = np.inf
            if boundary < 0.26 and boundary + 0.035 < distance.min():
                if boundary_seen is not None:
                    boundary_seen.append(side)
                return None
        best = int(distance.argmin())
        margin = float(abs(distance[self.forward].min() - distance[self.behind].min()))
        crossing = abs(self.grid[best] - 90) <= 21 and best >= len(self.angles)
        if (
            crossing
            and self.grid[best] > 90
            and self.has_boundary
            and boundary < distance[best] + 0.10
            and (continuing is None or abs(continuing - side * self.grid[best]) > 6)
        ):
            if boundary_seen is not None:
                boundary_seen.append(side)
            return None
        limit, separation = (0.33, 0.30) if crossing else (0.45, 0.20)
        if occluded:
            if crossing or abs(self.grid[best] - 90) < 22:
                return None
            limit = min(limit, 0.32)
            separation = max(separation, 0.30)
        steady = (
            not crossing
            and not occluded
            and continuing is not None
            and abs(continuing - side * self.grid[best]) <= 6
        )
        if steady:
            limit, separation = 0.49, 0.16
        edge = BANDS // 4
        if (
            not occluded
            and 110 < self.grid[best] < 145
            and margin > 0.23
            and distance[best] < 0.59
            and loss[best, :edge].mean() < 0.40 ** 2
            and x[:, 0].mean() > 0.53
        ):
            trimmed = np.sqrt(np.sort(loss, axis=1)[:, :23].mean(axis=1))
            k = int(trimmed.argmin())
            if (
                abs(self.grid[k] - self.grid[best]) < 7
                and trimmed[k] < 0.38
                and trimmed[self.forward].min() - trimmed[k] > 0.22
                and np.median(loss[k, -edge:]) < 0.65 ** 2
            ):
                return side * float(self.grid[best]), float(min(0.70, 1 - distance[best], margin))
        upper_loss = (
            loss[best, 2 * edge : 3 * edge].mean() > 0.45 ** 2
            if occluded
            else loss[best, -edge:].mean() > 0.65 ** 2
        )
        if distance[best] > limit or margin < separation or loss[best, :edge].mean() > 0.40 ** 2 or upper_loss:
            return None
        angle = float(self.grid[best])
        if crossing and distance[best] > 0.05:
            near = np.abs(self.grid - angle) <= 8
            w = np.exp((distance[best] - distance[near]) / 0.055)
            angle = float(w @ self.grid[near] / w.sum())
        return side * angle, float(min(0.85, 1 - distance[best], margin))


def load_profile(
    enabled: bool = True,
    channel_bias_db: float = 0.0,
    path: Path | str = DEFAULT_PROFILE_PATH,
) -> Optional[BinauralProfile]:
    """Load the calibrated binaural profile when enabled."""
    if enabled:
        try:
            return BinauralProfile(Path(path), channel_bias_db=channel_bias_db)
        except (OSError, ValueError, KeyError, TypeError):
            return None
    return None


class ConsecutiveMatches:
    """Confirm single-source binaural azimuth across successive frames or disjoint sub-windows."""

    def __init__(self) -> None:
        self.previous: Any = None
        self.confirmed: Any = None
        self.last_ms: float = -1
        self.boundary: Any = None
        self.small: deque = deque(maxlen=3)
        self.small_hit: Any = None
        self.last_lateral_peak: Any = None

    def update(
        self,
        profile: Optional[BinauralProfile],
        tracks: List[Dict[str, Any]],
        ts: float,
        epoch: int,
        allowed: bool,
    ) -> Optional[Tuple[float, float]]:
        active = [t for t in tracks if t.get("rms", 0.0) >= 0.0026 and t["track_id"] > 0]
        if not allowed or profile is None or len(active) != 1:
            self.previous = self.confirmed = self.boundary = None
            self.small.clear()
            self.small_hit = None
            return None
        tr = active[0]
        key = (epoch, tr["track_id"])
        if ts <= self.last_ms:
            if ts == self.last_ms and self.small_hit and self.small and self.small[-1][0] == key:
                return self.small_hit
            if ts == self.last_ms and self.previous and self.previous[0] == key:
                return self.confirmed
            return None
        prev = self.previous
        recent = prev and prev[0] == key and ts - self.last_ms <= 100
        anchor = self.confirmed[0] if recent and self.confirmed else None
        side_zone: List[int] = []
        match = profile.match(tr.get("bands"), tr["u_lat"], anchor, side_zone)
        self.small_hit = None
        if abs(tr["u_lat"]) >= 0.50:
            self.last_lateral_peak = (epoch, ts)
        falling = (
            self.last_lateral_peak is not None
            and self.last_lateral_peak[0] == epoch
            and 0 <= ts - self.last_lateral_peak[1] < 450
        )
        narrow = None if falling or side_zone or match else profile.shallow(tr.get("bands"), tr["u_lat"])
        if narrow is None:
            self.small.clear()
        else:
            if self.small and (
                self.small[-1][0] != key or ts - self.small[-1][1] > 75 or abs(narrow - self.small[-1][2]) > 7
            ):
                self.small.clear()
            self.small.append((key, ts, narrow))
            if len(self.small) == 3 and ts - self.small[0][1] <= 130:
                self.small_hit = (float(np.median([v[2] for v in self.small])), 0.46)
        if side_zone:
            self.boundary = (key, side_zone[0], ts)
        elif self.boundary and (
            self.boundary[0] != key
            or self.boundary[1] * tr["u_lat"] <= 0
            or ts - self.boundary[2] > 180
            or tr.get("bands") is None
        ):
            self.boundary = None
        if (
            not match
            and recent
            and tr.get("bands") is not None
            and tr["u_lat"] * prev[1] > 0
            and 110 < abs(prev[1]) < 145
            and ts - prev[2] < 60
        ):
            self.confirmed = None
            self.last_ms = ts
            return None
        self.previous = (key, match[0], ts) if match else None
        self.confirmed = None
        if match and recent and (abs(match[0]) < 90) == (abs(prev[1]) < 90) and abs(match[0] - prev[1]) <= 12:
            if ts - prev[2] <= 100 and abs(match[0] - prev[1]) <= 6 and 65 <= abs(match[0]) <= 111:
                self.confirmed = (0.5 * (prev[1] + match[0]), match[1])
            elif ts - prev[2] <= 100:
                self.confirmed = match
            if self.confirmed and self.boundary and abs(abs(match[0]) - 90) < 21:
                a, confidence = self.confirmed
                factor = min(1.0, (ts - self.boundary[2]) / 180.0)
                self.confirmed = (90 * self.boundary[1] * (1 - factor) + factor * a, confidence)
        if match and not self.confirmed and not recent:
            self.confirmed = profile.split_match(tr.get("split"), tr["u_lat"], match)
        self.last_ms = ts
        return self.confirmed or self.small_hit


class BroadbandCheck:
    """Corroborate one broadband source across disjoint sub-windows or an adjacent frame."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.key: Any = None
        self.previous: Any = None
        self.cached: Any = None
        self.time: float = -1

    @staticmethod
    def estimate(profile: BinauralProfile, data: Any, lateral: float) -> Optional[float]:
        b = validate_bands(data, lateral, min_lat=0.17, max_lat=1.0)
        if b is None:
            return None
        side = 1 if lateral > 0 else -1
        x = profile.extract_features(b, side)
        power = b[:, 0] + b[:, 1]
        coherence = (x[:, 1:] ** 2).sum(axis=1)
        weights = (power > power.max() * 1e-5) * np.clip((coherence - 0.12) / 0.50, 0.0, 1.0)
        supported = weights > 0.48
        if coherence.max() > 1.01 or supported.sum() < 16 or supported.reshape(4, -1).sum(axis=1).min() < 2:
            return None
        loss = np.minimum(1.0, ((profile.bank - x) ** 2).sum(axis=2))
        dist = np.sqrt((loss @ weights) / weights.sum())
        k = int(dist.argmin())
        angle = float(profile.grid[k])
        margin = float(dist[profile.behind].min() - dist[profile.forward].min())
        level = float(x[:, 0] @ weights / weights.sum())
        if angle <= 48 and margin > 0.16 and 0.075 < level < 0.80 and abs(lateral) < 0.79:
            shallow = estimate_shallow_weighted(
                x, weights, profile.frontal_phase, level, side, lateral,
                scale_bounds=(0.20, 1.65), err_max_sq=0.33 ** 2, diff_max=10.0, check_lateral_arc=True,
            )
            if shallow is not None:
                return shallow
        if not (45 <= angle <= 74 or 110 <= angle <= 151):
            return None
        if dist[k] >= 0.36 or abs(margin) <= 0.26 or level <= 0.40:
            return None
        if profile.has_boundary and dist[profile.ambiguous].min() < dist[k] + 0.05:
            return None
        if loss[k, :7] @ weights[:7] > 0.45 ** 2 * weights[:7].sum():
            return None
        return float(side * angle)

    def update(
        self,
        profile: Optional[BinauralProfile],
        tracks: List[Dict[str, Any]],
        ts: float,
        epoch: int,
        allowed: bool,
    ) -> Optional[Tuple[float, float]]:
        live = [t for t in tracks if t.get("rms", 0.0) > 0 and t["track_id"] > 0]
        if not allowed or profile is None or len(live) != 1 or live[0]["rms"] < 0.0026:
            self.reset()
            return None
        tr = live[0]
        parts = tr.get("split")
        u = tr["u_lat"]
        if (
            (parts is not None and np.shape(parts) != (2, BANDS, 4))
            or tr.get("bands") is None
            or not 0.17 <= abs(u) <= 1
        ):
            self.reset()
            return None
        key = (epoch, tr["track_id"], u > 0)
        if ts <= self.time:
            return self.cached if ts == self.time and self.key == key else None
        previous = self.previous if self.key == key and ts - self.time <= 70 else None
        self.key, self.time, self.previous, self.cached = key, ts, None, None
        if parts is None:
            if not tr.get("analysis_rate"):
                return None
            angle = self.estimate(profile, tr["bands"], u)
            self.previous = angle
            if angle is not None and previous is not None and abs(angle - previous) <= 5:
                self.cached = (angle, 0.44)
            return self.cached
        halves = np.asarray(parts, dtype=float)
        if not np.isfinite(halves).all() or (halves[:, :, :2] < 0).any():
            return None
        levels = halves[:, :, :2].sum(axis=(1, 2))
        if levels.min() <= 0.05 * levels.max():
            return None
        angle = self.estimate(profile, tr["bands"], u)
        if angle is None:
            return None
        left, right = halves[:, :, :2].sum(axis=1).T
        if ((right - left) * u <= 0).any():
            return None
        early, late = (self.estimate(profile, h, u) for h in halves)
        votes = [v for v in (early, angle, late) if v is not None]
        spread = max(votes) - min(votes)
        if spread > 6 and not (
            previous is not None and abs(previous - angle) < 5 and spread <= 10 and max(map(abs, votes)) <= 45
        ):
            return None
        self.previous = angle
        if len(votes) == 3 and spread <= 6:
            self.cached = (float(sorted(votes)[1]), 0.54)
        elif previous is not None and abs(angle - previous) <= 7:
            self.cached = (angle, 0.46)
        return self.cached


class FilteredCheck(BroadbandCheck):
    """Low-pass attenuated single-source azimuth fallback with matching temporal/ID guards."""

    def reset(self) -> None:
        super().reset()
        self.quiet_ms: float = -1

    def update(
        self,
        profile: Optional[BinauralProfile],
        tracks: List[Dict[str, Any]],
        ts: float,
        epoch: int,
        allowed: bool,
    ) -> Optional[Tuple[float, float]]:
        peak = max((t.get("rms", 0.0) for t in tracks), default=0.0)
        quiet = peak < 0.0095
        prev, key = self.cached, self.key
        recent = self.quiet_ms >= 0 and 0 <= ts - self.quiet_ms <= 70
        permitted = quiet or (peak < 0.016 and recent and prev is not None)
        result = super().update(profile, tracks, ts, epoch, allowed and permitted)
        if not quiet and (result is None or key != self.key or abs(result[0] - prev[0]) > 6):
            self.reset()
            return None
        if quiet and result is not None:
            self.quiet_ms = ts
        return result

    @staticmethod
    def estimate(profile: BinauralProfile, bands: Any, lateral: float) -> Optional[float]:
        b = validate_bands(bands, lateral, min_lat=0.17, max_lat=1.0)
        if b is None:
            return None
        power = b[:, :2].sum(axis=1)
        total = float(power.sum())
        if (
            total < 1e-8
            or power[21:].sum() > 0.0015 * total
            or power[7:14].sum() < 0.00025 * total
            or power.max() > 0.94 * total
        ):
            return None
        side = 1 if lateral > 0 else -1
        x = profile.extract_features(b, side)
        coherence = (x[:, 1:] ** 2).sum(axis=1)
        w = np.clip((coherence - 0.12) / 0.50, 0, 1) * (power > 1e-5 * power.max())
        ok = w > 0.48
        if (
            coherence.max() > 1.01
            or ok[:7].sum() < 4
            or ok[7:14].sum() < 4
            or ok[:21].sum() < 11
            or ok[21:].sum() > 3
        ):
            return None
        w[21:] = 0.0
        loss = np.minimum(1.0, ((profile.bank - x) ** 2).sum(axis=2))
        distance = np.sqrt(loss @ w / w.sum())
        k = int(distance.argmin())
        angle = float(profile.grid[k])
        level = float(w @ x[:, 0] / w.sum())
        margin = float(distance[profile.behind].min() - distance[k])
        near_side = angle >= 57 and power[21:].sum() > 0.00003 * total
        if level < 0.10 or margin < (0.36 if near_side else 0.25):
            return None
        if profile.has_boundary and distance[profile.ambiguous].min() - distance[k] < 0.12:
            return None
        if angle <= 48 and abs(lateral) < 0.76:
            shallow = estimate_shallow_weighted(
                x, w, profile.frontal_phase, level, side, lateral,
                scale_bounds=(0.20, 1.70), err_max_sq=0.32 ** 2, diff_max=12.0, check_lateral_arc=False,
            )
            if shallow is not None:
                return shallow
        if not 45 <= angle <= 69 or distance[k] > 0.40 or level < 0.42 or loss[k, :7] @ w[:7] > 0.46 ** 2 * w[:7].sum():
            return None
        close = np.abs(profile.grid - angle) <= 6
        importance = np.exp((distance[k] - distance[close]) / 0.06)
        estimate = float(profile.grid[close] @ importance / importance.sum())
        return float(side * (estimate - 3.0))
