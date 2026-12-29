"""Multi-band stereo DSP feature extraction and STFT-DUET multi-source decomposition.

Provides:
  - ``MultiBandAudioAnalyzer``: Wideband + multi-band ILD, parabolic GCC-PHAT ITD,
    8-band log-spectral timbre, and near-field centered burst masking detection.
  - ``extract_28band_cross_spectrum``: Direct 512-point Hann STFT to 28-band
    ``[L, R, Re, Im]`` cross-spectral representation (375 Hz spacing).
  - ``StftDuetDecomposer``: Real-time / streaming 512-point STFT-DUET multi-source
    separator with 4-quadrant adaptive noise floor, persistent 4-track association,
    and side-aware Wiener glimpse 28-band cross-spectrum extraction.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

FFT_N = 512
HOP_N = 256
SPATIAL_BANDS = 28
HIST_BINS = 41
MAX_SUBFRAMES = 12
MAX_TRACKS = 4
CENTER_LIMIT = 0.17

CUE_TRANSIENT = 0
CUE_SUSTAINED = 1
CUE_IMPULSIVE = 2


@dataclass
class AudioFrameFeatures:
    """Per-frame broadband and multi-band binaural features."""

    ts_ms: float
    rms_l: float
    rms_r: float
    pan_wide: float
    pan_hrtf_core: float
    pan_dir: float
    itd_ms: float
    u_lat: Optional[float]
    coherence: float
    timbre: Optional[np.ndarray]
    near_field_mask: bool
    hrtf_core_active: bool
    conflict_veto: bool


class MultiBandAudioAnalyzer:
    """Multi-band ILD + sub-sample GCC-PHAT ITD + centered near-field burst detector."""

    def __init__(self, cfg: Dict[str, Any]) -> None:
        self.cfg = cfg["audio"]
        self.sr = int(self.cfg.get("sample_rate", 48000))
        self._veto_until_ms = -1.0
        self._last_ts_ms = -1.0
        self._prev_rms = 0.0
        self._lat_edges = np.geomspace(300.0, 4800.0, 7)
        self._tim_edges = np.geomspace(150.0, 4200.0, 9)

    def reset(self) -> None:
        self._veto_until_ms = -1.0
        self._last_ts_ms = -1.0
        self._prev_rms = 0.0

    def analyze_frame(self, ts_ms: float, stereo_f32: np.ndarray) -> AudioFrameFeatures:
        stereo = np.asarray(stereo_f32, dtype=np.float64)
        if stereo.ndim != 2 or stereo.shape[1] != 2:
            raise ValueError(f"Expected stereo array of shape (N, 2), got {stereo.shape}")
        if self._last_ts_ms >= 0.0 and ts_ms < self._last_ts_ms:
            self._veto_until_ms = -1.0
            self._prev_rms = 0.0
        self._last_ts_ms = ts_ms

        left = stereo[:, 0]
        right = stereo[:, 1]
        n = len(left)
        rms_l = float(np.sqrt(np.mean(left * left))) if n > 0 else 0.0
        rms_r = float(np.sqrt(np.mean(right * right))) if n > 0 else 0.0
        wide_peak = max(rms_l, rms_r)
        rms_tot = math.sqrt(0.5 * (rms_l * rms_l + rms_r * rms_r))
        pan_wide = (rms_r - rms_l) / max(1e-9, rms_r + rms_l)

        pan_max = float(self.cfg.get("center_burst_pan_max", 0.103))
        rms_min = float(self.cfg.get("center_burst_rms_min", 0.18))
        tail_ms = float(self.cfg.get("center_burst_tail_ms", 350.0))

        onset_burst = (
            abs(pan_wide) <= 0.090
            and rms_tot >= 0.0704
            and rms_tot >= 1.65 * max(0.015, self._prev_rms)
        )
        self._prev_rms = rms_tot
        if (abs(pan_wide) <= pan_max and wide_peak >= rms_min) or onset_burst:
            self._veto_until_ms = max(self._veto_until_ms, ts_ms + tail_ms)
        near_field_mask = ts_ms < self._veto_until_ms

        if wide_peak < float(self.cfg.get("quiet_rms_thresh", 0.0028)) or n < 64:
            return AudioFrameFeatures(
                ts_ms, rms_l, rms_r, pan_wide, 0.0, pan_wide,
                0.0, None, 0.0, None, near_field_mask, False, False,
            )

        win = np.hanning(n)
        fft_n = max(4096, 1 << int(math.ceil(math.log2(n))))
        fl = np.fft.rfft(left * win, n=fft_n)
        fr = np.fft.rfft(right * win, n=fft_n)
        freqs = np.fft.rfftfreq(fft_n, d=1.0 / self.sr)
        pl = fl.real ** 2 + fl.imag ** 2 + 1e-12
        pr = fr.real ** 2 + fr.imag ** 2 + 1e-12
        pm = 0.5 * (pl + pr)

        lo_lo, lo_hi = self.cfg["low_band_hz"]
        co_lo, co_hi = self.cfg["hrtf_core_band_hz"]
        hi_lo, hi_hi = self.cfg["high_band_hz"]

        m_lo = (freqs >= lo_lo) & (freqs <= lo_hi)
        m_co = (freqs >= co_lo) & (freqs <= co_hi)
        m_hi = (freqs >= hi_lo) & (freqs <= hi_hi)

        e_lo_l, e_lo_r = float(np.sqrt(np.sum(pl[m_lo]) / n)), float(np.sqrt(np.sum(pr[m_lo]) / n))
        e_co_l, e_co_r = float(np.sqrt(np.sum(pl[m_co]) / n)), float(np.sqrt(np.sum(pr[m_co]) / n))
        e_hi_l, e_hi_r = float(np.sqrt(np.sum(pl[m_hi]) / n)), float(np.sqrt(np.sum(pr[m_hi]) / n))

        pan_lo = (e_lo_r - e_lo_l) / max(1e-9, e_lo_r + e_lo_l)
        pan_core = (e_co_r - e_co_l) / max(1e-9, e_co_r + e_co_l)
        pan_hi = (e_hi_r - e_hi_l) / max(1e-9, e_hi_r + e_hi_l)

        core_peak = max(e_co_l, e_co_r)
        low_peak = max(e_lo_l, e_lo_r)
        hi_peak = max(e_hi_l, e_hi_r)
        core_share = core_peak / max(1e-9, wide_peak)
        core_active = core_peak >= 0.0012 and core_share >= 0.12

        # Isolate upper-band directional energy when a centered low-frequency event masks wideband pan
        centered_bass = (
            low_peak > 1.35 * core_peak
            and abs(pan_lo) < 0.15
            and abs(pan_core) > abs(pan_wide) + 0.06
        )
        if core_active and centered_bass:
            core_hi = (0.80 * pan_core + 0.20 * pan_hi) if hi_peak >= 0.0008 else pan_core
            pan_dir = 0.88 * core_hi + 0.12 * pan_wide
        elif hi_peak >= 0.0008 and pan_hi * pan_wide >= 0.0:
            blend = 0.78 * pan_wide + 0.22 * pan_hi
            pan_dir = blend if abs(blend) >= abs(pan_wide) else pan_wide
        else:
            pan_dir = pan_wide

        band_pans = np.zeros(6, dtype=np.float64)
        band_w = np.zeros(6, dtype=np.float64)
        for bi in range(6):
            bm = (freqs >= self._lat_edges[bi]) & (freqs < self._lat_edges[bi + 1])
            el = math.sqrt(float(np.sum(pl[bm])))
            er = math.sqrt(float(np.sum(pr[bm])))
            band_pans[bi] = (er - el) / max(1e-9, er + el)
            band_w[bi] = el + er
        wn = band_w / max(1e-9, float(np.sum(band_w)))
        pan_mid = float(np.sum(wn * band_pans))
        pan_std = math.sqrt(float(np.sum(wn * (band_pans - pan_mid) ** 2)))

        # Fractional-sample GCC-PHAT ITD (positive lag -> right channel leads)
        m_itd = (freqs >= 250.0) & (freqs <= 1800.0)
        cross = fl * np.conj(fr)
        phat = np.zeros_like(cross)
        phat[m_itd] = cross[m_itd] / (np.abs(cross[m_itd]) + 1e-9) ** 0.70
        cc = np.fft.irfft(phat, n=fft_n)
        max_lag = max(1, int(round(0.00085 * self.sr)))
        lags = np.concatenate([cc[-max_lag:], cc[: max_lag + 1]])
        pk = int(np.argmax(lags))
        lag_samp = float(pk - max_lag)
        if 0 < pk < len(lags) - 1:
            y0, y1, y2 = float(lags[pk - 1]), float(lags[pk]), float(lags[pk + 1])
            dp = y0 - 2.0 * y1 + y2
            if abs(dp) > 1e-12:
                lag_samp += max(-0.5, min(0.5, 0.5 * (y0 - y2) / dp))
        itd_ms = (lag_samp / float(self.sr)) * 1000.0
        itd_norm = max(-1.0, min(1.0, itd_ms / 0.70))

        crl = np.zeros_like(cross)
        crl[m_itd] = cross[m_itd]
        ccl = np.fft.irfft(crl, n=fft_n) * fft_n
        cclw = np.concatenate([ccl[-max_lag:], ccl[: max_lag + 1]])
        ic = max(
            0.0,
            min(
                1.0,
                float(np.max(cclw))
                / (2.0 * math.sqrt(float(np.sum(pl[m_itd]) * np.sum(pr[m_itd]))) + 1e-12),
            ),
        )
        coherence = math.sqrt(ic) * max(0.15, min(1.0, 1.05 - 1.1 * pan_std))

        conflict = False
        if abs(itd_ms) > float(self.cfg["itd_conflict_ms"]) and abs(pan_dir) > 0.08:
            if (itd_ms > 0 and pan_dir < -0.08) or (itd_ms < 0 and pan_dir > 0.08):
                conflict = True

        timbre = np.zeros(8, dtype=np.float64)
        for bi in range(8):
            tm = (freqs >= self._tim_edges[bi]) & (freqs < self._tim_edges[bi + 1])
            timbre[bi] = math.log(float(np.mean(pm[tm])) + 1e-12) if np.any(tm) else -27.0
        timbre -= float(np.mean(timbre))
        tn = float(np.linalg.norm(timbre))
        if tn > 1e-9:
            timbre /= tn

        u_lat = (
            None
            if (conflict or near_field_mask)
            else max(
                -1.0,
                min(
                    1.0,
                    float(self.cfg["ild_weight"]) * max(-1.0, min(1.0, pan_dir * 1.35))
                    + float(self.cfg["itd_weight"]) * itd_norm,
                ),
            )
        )
        return AudioFrameFeatures(
            ts_ms, rms_l, rms_r, pan_wide, pan_core, pan_dir,
            itd_ms, u_lat, coherence, timbre, near_field_mask, core_active, conflict,
        )


def _hann_512() -> np.ndarray:
    i = np.arange(FFT_N, dtype=np.float64)
    return 0.5 - 0.5 * np.cos(2.0 * math.pi * i / (FFT_N - 1))


_HANN_WIN = _hann_512()


def _stft_subframes(stereo: np.ndarray, max_sub: int = MAX_SUBFRAMES) -> Tuple[np.ndarray, np.ndarray]:
    """Compute 512-point Hann-windowed rFFT across evenly spaced subframes of a stereo block."""
    n = len(stereo)
    if n < FFT_N:
        pad = np.zeros((FFT_N - n, 2), dtype=np.float64)
        stereo = np.vstack([pad, stereo])
        n = FFT_N
    n_sub = min(max_sub, 1 + (n - FFT_N) // HOP_N)
    if n_sub <= 1:
        starts = [n - FFT_N]
    else:
        starts = [(m * (n - FFT_N)) // (n_sub - 1) for m in range(n_sub)]
    seg_l = np.stack([stereo[s : s + FFT_N, 0] * _HANN_WIN for s in starts], axis=0)
    seg_r = np.stack([stereo[s : s + FFT_N, 1] * _HANN_WIN for s in starts], axis=0)
    xl = np.fft.rfft(seg_l, n=FFT_N, axis=1)
    xr = np.fft.rfft(seg_r, n=FFT_N, axis=1)
    return xl, xr


def extract_28band_cross_spectrum(
    stereo_pcm: np.ndarray,
    sample_rate: int = 48000,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Extract the 28-band ``[L, R, Re, Im]`` cross-spectrum and optional disjoint half-split.

    Matches the 375 Hz linear band grid calibrated in ``binaural_profile.json``:
    ``band = (k * sample_rate - 72000) // (375 * 512)``.
    """
    arr = np.asarray(stereo_pcm, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"Expected stereo PCM of shape (N, 2), got {arr.shape}")
    if sample_rate in (176400, 192000):
        arr = 0.5 * (arr[0::2] + arr[1::2])
        sample_rate //= 2

    xl, xr = _stft_subframes(arr)
    n_sub = xl.shape[0]
    bin_lo = max(1, int(math.ceil(125.0 * FFT_N / sample_rate)))
    bin_hi = min(FFT_N // 2 - 1, int(math.floor(11000.0 * FFT_N / sample_rate)))

    el = xl.real ** 2 + xl.imag ** 2
    er = xr.real ** 2 + xr.imag ** 2
    cross = xl * np.conj(xr)
    cre = cross.real
    cim = cross.imag

    bands = np.zeros((SPATIAL_BANDS, 4), dtype=np.float64)
    half_count = (n_sub - 1) // 2 if n_sub >= 5 else 0
    split = np.zeros((2, SPATIAL_BANDS, 4), dtype=np.float64) if half_count > 0 else None

    for k in range(bin_lo, bin_hi + 1):
        scaled_hz = k * sample_rate - 72000
        if scaled_hz < 0:
            continue
        b = scaled_hz // (375 * FFT_N)
        if b >= SPATIAL_BANDS:
            break
        bands[b, 0] += float(el[:, k].sum())
        bands[b, 1] += float(er[:, k].sum())
        bands[b, 2] += float(cre[:, k].sum())
        bands[b, 3] += float(cim[:, k].sum())
        if split is not None:
            split[0, b, 0] += float(el[:half_count, k].sum())
            split[0, b, 1] += float(er[:half_count, k].sum())
            split[0, b, 2] += float(cre[:half_count, k].sum())
            split[0, b, 3] += float(cim[:half_count, k].sum())
            split[1, b, 0] += float(el[n_sub - half_count :, k].sum())
            split[1, b, 1] += float(er[n_sub - half_count :, k].sum())
            split[1, b, 2] += float(cre[n_sub - half_count :, k].sum())
            split[1, b, 3] += float(cim[n_sub - half_count :, k].sum())
    return bands, split


class StftDuetDecomposer:
    """Streaming STFT-DUET multi-source decomposer and 28-band Wiener glimpse extractor.

    Separates up to 4 concurrent spatial audio sources per frame from a 2-channel stereo
    stream and attaches per-source 28-band ``[L, R, Re, Im]`` masked cross-spectra and
    spectral purity estimates for downstream 360-degree binaural & Bayesian localization.
    """

    def __init__(self, sample_rate: int = 48000, track_lifetime_ms: float = 320.0) -> None:
        sr = max(16000, int(sample_rate))
        self._decimate_2x = sr in (176400, 192000)
        if self._decimate_2x:
            sr //= 2
        self.sample_rate = sr
        self.track_lifetime_ms = float(track_lifetime_ms)

        ref_samples = FFT_N + 9 * HOP_N
        self.ring_len = max(ref_samples, min(sr, 96000) * 58 // 1000)
        self._ring = np.zeros((self.ring_len, 2), dtype=np.float64)
        self._filled = 0

        self.grid_u = np.linspace(-1.0, 1.0, HIST_BINS, dtype=np.float64)
        gk = np.exp(-0.5 * (np.arange(-4, 5, dtype=np.float64) / 1.45) ** 2)
        self.gauss_k = gk / gk.sum()

        bin_hz = sr / float(FFT_N)
        self.bin_lo = max(1, int(math.ceil(125.0 / bin_hz)))
        self.bin_hi = min(FFT_N // 2 - 1, int(math.floor(11000.0 / bin_hz)))
        self.n_freq = self.bin_hi - self.bin_lo + 1

        freqs = np.arange(FFT_N // 2 + 1, dtype=np.float64) * bin_hz
        self.alpha_f = np.ones(FFT_N // 2 + 1, dtype=np.float64)
        self.weight_f = np.zeros(FFT_N // 2 + 1, dtype=np.float64)
        for k, fk in enumerate(freqs):
            if fk < 120.0 or fk > 11000.0:
                self.alpha_f[k], self.weight_f[k] = 1.0, 0.0
            elif fk < 420.0:
                self.alpha_f[k], self.weight_f[k] = 0.78, 1.00
            elif fk < 2600.0:
                self.alpha_f[k], self.weight_f[k] = 0.72, 0.55
            elif fk < 5500.0:
                self.alpha_f[k], self.weight_f[k] = 1.05, 1.15
            else:
                self.alpha_f[k], self.weight_f[k] = 1.35, 1.25

        self._tracks: List[Dict[str, Any]] = []
        self._next_tid = 1
        self.diffuse_antiphase_mask = False
        self.center_probe: Optional[np.ndarray] = None

    def reset(self) -> None:
        self._ring.fill(0.0)
        self._filled = 0
        self._tracks.clear()
        self.diffuse_antiphase_mask = False
        self.center_probe = None

    def _push_samples(self, stereo: np.ndarray) -> None:
        arr = np.asarray(stereo, dtype=np.float64)
        if self._decimate_2x and len(arr) >= 2:
            n_even = (len(arr) // 2) * 2
            arr = 0.5 * (arr[:n_even:2] + arr[1:n_even:2])
        m = len(arr)
        if m == 0:
            return
        if m >= self.ring_len:
            self._ring[:] = arr[-self.ring_len :]
            self._filled = self.ring_len
        else:
            self._ring[:-m] = self._ring[m:]
            self._ring[-m:] = arr
            self._filled = min(self.ring_len, self._filled + m)

    def process_block(
        self,
        ts_ms: float,
        stereo_block: np.ndarray,
        near_field_mask: bool = False,
        extract_spatial: bool = True,
    ) -> List[Dict[str, Any]]:
        """Ingest a stereo PCM block ``(N, 2)`` and return active spatial source tracks."""
        arr = np.asarray(stereo_block, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError(f"Expected (N, 2) stereo block, got {arr.shape}")
        rms_l = float(np.sqrt(np.mean(arr[:, 0] ** 2))) if len(arr) else 0.0
        rms_r = float(np.sqrt(np.mean(arr[:, 1] ** 2))) if len(arr) else 0.0
        block_rms_peak = max(rms_l, rms_r)

        self._push_samples(arr)
        self.center_probe = None
        if self._filled < FFT_N:
            return []

        buf = self._ring[-self._filled :]
        xl, xr = _stft_subframes(buf, max_sub=MAX_SUBFRAMES)
        n_sub = xl.shape[0]

        ks = slice(self.bin_lo, self.bin_hi + 1)
        sub_el = xl[:, ks].real ** 2 + xl[:, ks].imag ** 2
        sub_er = xr[:, ks].real ** 2 + xr[:, ks].imag ** 2
        cross = xl[:, ks] * np.conj(xr[:, ks])
        sub_cre = cross.real
        sub_cim = cross.imag
        sub_energy = sub_el + sub_er
        sum_energy_all = float(sub_energy.sum())

        # Anti-phase centered stereo-widened diffuse guard (< 920 Hz centered anti-phase check)
        low_cut = max(1, int(math.floor(920.0 * FFT_N / self.sample_rate)) - self.bin_lo)
        if not near_field_mask and block_rms_peak >= 0.010 and n_sub >= 2 and low_cut > 1:
            al_lo = np.sqrt(sub_el[:, :low_cut].sum(axis=1))
            ar_lo = np.sqrt(sub_er[:, :low_cut].sum(axis=1))
            pan_lo = (ar_lo - al_lo) / np.maximum(1e-12, ar_lo + al_lo)
            re_lo = sub_cre[:, :low_cut].sum(axis=1)
            anti_hits = np.sum((np.abs(pan_lo) < 0.25) & (re_lo < -0.55 * al_lo * ar_lo))
            self.diffuse_antiphase_mask = bool(anti_hits * 2 >= n_sub)
        else:
            self.diffuse_antiphase_mask = False

        if sum_energy_all <= 1e-12 or self.diffuse_antiphase_mask:
            self._expire_tracks(ts_ms)
            return []

        # 4-quadrant noise floor + local 3-bin coherence DUET time-frequency histogram
        mean_e = sum_energy_all / max(1, n_sub * self.n_freq)
        e_floor = max(1e-9, mean_e * 0.18)
        min_e = max(1e-9, mean_e * (0.017 if near_field_mask else 0.025))
        q_len = max(1, self.n_freq // 4)
        q_mean = np.array(
            [
                sub_energy[:, q * q_len : (q + 1) * q_len if q < 3 else self.n_freq].mean()
                for q in range(4)
            ],
            dtype=np.float64,
        )

        # 3-bin frequency neighborhood sums for local coherence
        pad_el = np.pad(sub_el, ((0, 0), (1, 1)), mode="edge")
        pad_er = np.pad(sub_er, ((0, 0), (1, 1)), mode="edge")
        pad_re = np.pad(sub_cre, ((0, 0), (1, 1)), mode="edge")
        pad_im = np.pad(sub_cim, ((0, 0), (1, 1)), mode="edge")
        b_l = pad_el[:, :-2] + pad_el[:, 1:-1] + pad_el[:, 2:]
        b_r = pad_er[:, :-2] + pad_er[:, 1:-1] + pad_er[:, 2:]
        c_re = pad_re[:, :-2] + pad_re[:, 1:-1] + pad_re[:, 2:]
        c_im = pad_im[:, :-2] + pad_im[:, 1:-1] + pad_im[:, 2:]
        prod = b_l * b_r
        c_mag_sq = c_re * c_re + c_im * c_im
        coh = np.sqrt(c_mag_sq) / (np.sqrt(prod) + 1e-12)

        al = np.sqrt(sub_el)
        ar = np.sqrt(sub_er)
        raw_pan = np.clip((ar - al) / (ar + al + 1e-12), -0.999999, 0.999999)
        alpha_slice = self.alpha_f[ks][None, :]
        weight_slice = self.weight_f[ks][None, :]
        sub_u = np.clip(np.arctanh(raw_pan) / alpha_slice, -1.0, 1.0)

        fi_idx = np.arange(self.n_freq)[None, :]
        qb_idx = np.minimum(3, fi_idx // q_len)
        band_crisp = bool(not near_field_mask) & (qb_idx >= 1) & (sub_energy >= 0.25 * q_mean[qb_idx]) & (coh >= 0.72)
        normal_act = ((sub_energy >= e_floor) & (coh >= 0.66)) | band_crisp
        flank_cand = bool(near_field_mask) & (~normal_act) & (coh >= 0.90) & (np.abs(sub_u) >= 0.25)
        sub_active = (
            (sub_energy >= min_e)
            & (weight_slice > 0.0)
            & (c_mag_sq >= 0.4356 * prod)
            & (normal_act | flank_cand)
        )

        hist_sub = np.zeros((n_sub, HIST_BINS), dtype=np.float64)
        if np.any(sub_active):
            w_tf = (sub_energy ** 0.60) * (coh ** 2) * weight_slice
            bi = np.clip(np.rint((sub_u + 1.0) * 0.5 * (HIST_BINS - 1)).astype(np.int32), 0, HIST_BINS - 1)
            for m in range(n_sub):
                act_m = sub_active[m]
                if np.any(act_m):
                    np.add.at(hist_sub[m], bi[m, act_m], w_tf[m, act_m])
        hist_raw = hist_sub.sum(axis=0)
        total_hist_e = float(hist_raw.sum())
        if total_hist_e <= 1e-12:
            self._expire_tracks(ts_ms)
            return []

        center_hist_e = float(hist_raw[np.abs(self.grid_u) < CENTER_LIMIT].sum())
        mask_center = (center_hist_e > 0.45 * total_hist_e) or near_field_mask
        src_hist = np.where(np.abs(self.grid_u) >= CENTER_LIMIT, hist_raw, 0.0) if mask_center else hist_raw
        hist_eval = np.convolve(src_hist, self.gauss_k, mode="same")
        max_peak_bin = int(np.argmax(hist_eval))
        max_peak = float(hist_eval[max_peak_bin])
        if max_peak <= 1e-12:
            self._expire_tracks(ts_ms)
            return []

        max_peak_u = float(self.grid_u[max_peak_bin])
        if mask_center:
            req = 0.005 if near_field_mask else 0.012
            min_peak_h = max(req * total_hist_e, 0.18 * max_peak)
        else:
            min_peak_h = 0.16 * max_peak
        opp_min_peak_h = min_peak_h if near_field_mask else max(0.008 * total_hist_e, 0.065 * max_peak)

        # Peak detection + parabolic refinement
        candidates: List[Dict[str, Any]] = []
        for b in range(HIST_BINS):
            if abs(self.grid_u[b]) < CENTER_LIMIT:
                continue
            lo, hi = max(0, b - 4), min(HIST_BINS - 1, b + 4)
            local_max = float(hist_eval[lo : hi + 1].max())
            req_h = opp_min_peak_h if (abs(max_peak_u) >= CENTER_LIMIT and self.grid_u[b] * max_peak_u < 0.0) else min_peak_h
            if hist_eval[b] >= local_max and hist_eval[b] >= req_h:
                u_est = float(self.grid_u[b])
                if 0 < b < HIST_BINS - 1:
                    y0, y1, y2 = float(hist_eval[b - 1]), float(hist_eval[b]), float(hist_eval[b + 1])
                    dp = y0 - 2.0 * y1 + y2
                    if dp < -1e-12:
                        u_est += max(-0.5, min(0.5, 0.5 * (y0 - y2) / dp)) * (2.0 / (HIST_BINS - 1))
                u_est = max(-1.0, min(1.0, u_est))
                e_lo, e_hi = max(0, b - 2), min(HIST_BINS - 1, b + 2)
                raw_env = hist_sub[:, e_lo : e_hi + 1].sum(axis=1)
                if near_field_mask and n_sub >= 3 and int(np.sum(raw_env > 0.0)) < 2:
                    continue
                env = np.zeros(n_sub, dtype=np.float64)
                for m in range(n_sub):
                    prev_e = raw_env[m - 1] if m > 0 else raw_env[m]
                    next_e = raw_env[m + 1] if m < n_sub - 1 else raw_env[m]
                    env[m] = 0.50 * raw_env[m] + 0.25 * prev_e + 0.25 * next_e
                crest = float(env.max() / max(1e-12, float(env.mean())))
                candidates.append(
                    {
                        "u": u_est,
                        "h": float(hist_eval[b]),
                        "env": env,
                        "crest": crest,
                        "peak_sub": int(np.argmax(env)),
                    }
                )

        candidates.sort(key=lambda c: c["h"], reverse=True)
        merged: List[Dict[str, Any]] = []
        for c in candidates:
            did_merge = False
            for m_cand in merged:
                same_hemi = (c["u"] * m_cand["u"]) > 0.0
                close_u = abs(c["u"] - m_cand["u"]) < 0.36
                denom = math.sqrt(float(np.sum(c["env"] ** 2) * np.sum(m_cand["env"] ** 2)))
                cos_sim = float(np.dot(c["env"], m_cand["env"])) / max(1e-12, denom)
                both_trans = c["crest"] >= 1.48 and m_cand["crest"] >= 1.48 and abs(c["peak_sub"] - m_cand["peak_sub"]) <= 2
                cr_ratio = max(c["crest"], m_cand["crest"]) / max(1.0, min(c["crest"], m_cand["crest"]))
                distinct_dyn = cr_ratio >= 1.70 or (
                    c["crest"] >= 1.55 and m_cand["crest"] >= 1.55 and abs(c["peak_sub"] - m_cand["peak_sub"]) >= 4
                )
                if same_hemi and (close_u or (not distinct_dyn and (cos_sim >= 0.58 or both_trans))):
                    w_tot = m_cand["h"] + c["h"]
                    m_cand["u"] = (m_cand["u"] * m_cand["h"] + c["u"] * c["h"]) / w_tot
                    m_cand["h"] = w_tot
                    m_cand["env"] = m_cand["env"] + c["env"]
                    did_merge = True
                    break
            if not did_merge:
                merged.append(c)
        merged.sort(key=lambda c: c["h"], reverse=True)
        merged = merged[:MAX_TRACKS]

        # Build track observations
        observations: List[Dict[str, Any]] = []
        max_h = merged[0]["h"] if merged else 1.0
        for c in merged:
            in_mask = sub_active & (np.abs(sub_u - c["u"]) <= 0.25)
            if mask_center:
                in_mask = in_mask & (np.abs(sub_u) >= CENTER_LIMIT)
            e_src = float(sub_energy[in_mask].sum())
            src_rms = block_rms_peak * math.sqrt(e_src / max(1e-12, sum_energy_all))
            if src_rms < 0.0026:
                continue
            band_e = np.zeros(4, dtype=np.float64)
            for q in range(4):
                q_sl = slice(q * q_len, (q + 1) * q_len if q < 3 else self.n_freq)
                band_e[q] = float(sub_energy[:, q_sl][in_mask[:, q_sl]].sum())
            e_tot_b = float(band_e.sum())
            hi_mid_frac = float((band_e[1] + band_e[2]) / e_tot_b) if e_tot_b > 1e-12 else 0.0
            t_vec = np.log(band_e + 1e-12)
            t_vec -= float(t_vec.mean())
            tn = float(np.linalg.norm(t_vec))
            if tn > 1e-9:
                t_vec /= tn
            else:
                t_vec.fill(0.0)
            rel_share = max(0.22, min(1.0, c["h"] / max(1e-12, max_h)))
            meter_norm = max(0.22, min(1.0, (20.0 * math.log10(max(1e-5, src_rms)) + 52.0) / 46.0))
            strength = max(0.20, min(1.0, meter_norm * (rel_share ** 0.45)))
            is_impulsive = (not near_field_mask) and c["crest"] >= 1.65 and src_rms >= 0.030 and hi_mid_frac >= 0.40
            cue_kind = CUE_IMPULSIVE if is_impulsive else (CUE_TRANSIENT if c["crest"] >= 1.45 else CUE_SUSTAINED)
            observations.append(
                {
                    "u_lat": float(c["u"]),
                    "strength": float(strength),
                    "rms": float(src_rms),
                    "cue_kind": int(cue_kind),
                    "t0": float(t_vec[0]),
                    "t1": float(t_vec[1]),
                    "t2": float(t_vec[2]),
                    "t3": float(t_vec[3]),
                }
            )

        out_tracks = self._associate_tracks(ts_ms, observations)
        if extract_spatial and not near_field_mask:
            self._attach_spatial_bands(n_sub, sub_el, sub_er, sub_cre, sub_cim, sub_energy, mask_center, out_tracks)
        return out_tracks

    def _expire_tracks(self, ts_ms: float) -> None:
        self._tracks = [t for t in self._tracks if (ts_ms - t["last_seen_ms"]) <= self.track_lifetime_ms]

    def _associate_tracks(self, ts_ms: float, observations: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        self._expire_tracks(ts_ms)
        used_slots = set()
        out: List[Dict[str, Any]] = []

        # Greedy minimum-cost lateral + timbre assignment
        pairs: List[Tuple[float, int, int]] = []
        for oi, obs in enumerate(observations):
            ov = np.array([obs["t0"], obs["t1"], obs["t2"], obs["t3"]], dtype=np.float64)
            for ti, tr in enumerate(self._tracks):
                if tr["u_lat"] * obs["u_lat"] <= 0:
                    continue
                du = abs(obs["u_lat"] - tr["u_lat"])
                if du > 0.38:
                    continue
                tv = np.array([tr["t0"], tr["t1"], tr["t2"], tr["t3"]], dtype=np.float64)
                sim = float(np.clip(np.dot(ov, tv), -1.0, 1.0))
                pairs.append((du + 0.12 * (1.0 - sim), oi, ti))
        pairs.sort(key=lambda x: x[0])

        matched_obs = {}
        for cost, oi, ti in pairs:
            if cost >= 0.47 or oi in matched_obs or ti in used_slots:
                continue
            matched_obs[oi] = ti
            used_slots.add(ti)

        for oi, obs in enumerate(observations):
            if oi in matched_obs:
                tr = self._tracks[matched_obs[oi]]
                tr["u_lat"] = 0.65 * obs["u_lat"] + 0.35 * tr["u_lat"]
                tr["strength"] = obs["strength"]
                tr["rms"] = obs["rms"]
                tr["cue_kind"] = obs["cue_kind"]
                tr["t0"], tr["t1"], tr["t2"], tr["t3"] = obs["t0"], obs["t1"], obs["t2"], obs["t3"]
                tr["last_seen_ms"] = ts_ms
                out.append(dict(tr, analysis_rate=self.sample_rate))
            else:
                if len(self._tracks) >= MAX_TRACKS:
                    unmatched = [i for i in range(len(self._tracks)) if i not in used_slots]
                    if unmatched:
                        victim = min(unmatched, key=lambda idx: self._tracks[idx]["strength"])
                        self._tracks.pop(victim)
                        used_slots = {idx - (1 if idx > victim else 0) for idx in used_slots}
                    else:
                        continue
                tid = self._next_tid
                self._next_tid = 1 if self._next_tid >= 1_000_000 else (self._next_tid + 1)
                new_tr = {
                    "track_id": tid,
                    "u_lat": obs["u_lat"],
                    "strength": obs["strength"],
                    "rms": obs["rms"],
                    "cue_kind": obs["cue_kind"],
                    "t0": obs["t0"],
                    "t1": obs["t1"],
                    "t2": obs["t2"],
                    "t3": obs["t3"],
                    "last_seen_ms": ts_ms,
                }
                self._tracks.append(new_tr)
                used_slots.add(len(self._tracks) - 1)
                out.append(dict(new_tr, analysis_rate=self.sample_rate))
        return out

    def _attach_spatial_bands(
        self,
        n_sub: int,
        sub_el: np.ndarray,
        sub_er: np.ndarray,
        sub_cre: np.ndarray,
        sub_cim: np.ndarray,
        sub_energy: np.ndarray,
        mask_center: bool,
        output: List[Dict[str, Any]],
    ) -> None:
        if n_sub < 3 or not (44100 <= self.sample_rate <= 96000):
            return
        live = [t for t in output if t["rms"] > 0.0]
        if len(live) <= 1:
            spatial = np.zeros((SPATIAL_BANDS, 4), dtype=np.float64)
            half_count = (n_sub - 1) // 2 if (len(live) == 1 and n_sub >= 5) else 0
            split = np.zeros((2, SPATIAL_BANDS, 4), dtype=np.float64) if half_count > 0 else None
            for f in range(self.n_freq):
                scaled_hz = (self.bin_lo + f) * self.sample_rate - 72000
                if scaled_hz < 0:
                    continue
                band = scaled_hz // (375 * FFT_N)
                if band >= SPATIAL_BANDS:
                    break
                spatial[band, 0] += float(sub_el[:, f].sum())
                spatial[band, 1] += float(sub_er[:, f].sum())
                spatial[band, 2] += float(sub_cre[:, f].sum())
                spatial[band, 3] += float(sub_cim[:, f].sum())
                if split is not None:
                    split[0, band, 0] += float(sub_el[:half_count, f].sum())
                    split[0, band, 1] += float(sub_er[:half_count, f].sum())
                    split[0, band, 2] += float(sub_cre[:half_count, f].sum())
                    split[0, band, 3] += float(sub_cim[:half_count, f].sum())
                    split[1, band, 0] += float(sub_el[n_sub - half_count :, f].sum())
                    split[1, band, 1] += float(sub_er[n_sub - half_count :, f].sum())
                    split[1, band, 2] += float(sub_cre[n_sub - half_count :, f].sum())
                    split[1, band, 3] += float(sub_cim[n_sub - half_count :, f].sum())
            if len(live) == 1:
                live[0]["bands"] = spatial
                live[0]["purity"] = 1.0
                if split is not None:
                    live[0]["split"] = split
            else:
                power_sum = float((spatial[:, 0] + spatial[:, 1]).sum())
                lo = float(spatial[10, 0] + spatial[10, 1])
                hi = float(spatial[20, 0] + spatial[20, 1])
                rim = float(spatial[21, 0] + spatial[21, 1])
                if (
                    power_sum > 1e-6
                    and lo > 0.06 * power_sum
                    and hi > 0.08 * power_sum
                    and (lo + hi + rim) > 0.31 * power_sum
                    and abs(float(spatial[10, 0] - spatial[10, 1])) < 0.42 * lo
                    and abs(float(spatial[20, 0] - spatial[20, 1])) < 0.42 * hi
                ):
                    self.center_probe = spatial
            return

        # Multi-source path (2..4 live tracks): side-aware Wiener DUET glimpse 28-band spectra
        n_live = len(live)
        multi_spatial = np.zeros((n_live, SPATIAL_BANDS, 4), dtype=np.float64)
        clean_sum = np.zeros(n_live, dtype=np.float64)
        total_sum = np.zeros(n_live, dtype=np.float64)
        min_abs_u = 0.15 if mask_center else 0.06
        tr_us = [float(t["u_lat"]) for t in live]

        for f in range(self.n_freq):
            scaled_hz = (self.bin_lo + f) * self.sample_rate - 72000
            if scaled_hz < 0:
                continue
            band = scaled_hz // (375 * FFT_N)
            if band >= SPATIAL_BANDS:
                break
            k = self.bin_lo + f
            inv_alpha = 1.0 / float(self.alpha_f[k])
            f_max_e = float(sub_energy[:, f].max())
            if f_max_e <= 1e-11:
                continue
            f_floor = f_max_e * 1e-4
            f0 = f - 1 if f > 0 else f
            f2 = f + 1 if f < self.n_freq - 1 else f
            for m in range(n_sub):
                e_tot = float(sub_energy[m, f])
                if e_tot < f_floor:
                    continue
                c_re = float(sub_cre[m, f0] + sub_cre[m, f] + sub_cre[m, f2])
                c_im = float(sub_cim[m, f0] + sub_cim[m, f] + sub_cim[m, f2])
                b_l = float(sub_el[m, f0] + sub_el[m, f] + sub_el[m, f2])
                b_r = float(sub_er[m, f0] + sub_er[m, f] + sub_er[m, f2])
                prod = b_l * b_r
                c_mag_sq = c_re * c_re + c_im * c_im
                if c_mag_sq < 0.0784 * prod:
                    continue
                coh3 = math.sqrt(c_mag_sq) / (math.sqrt(prod) + 1e-12)
                al = math.sqrt(float(sub_el[m, f]))
                ar = math.sqrt(float(sub_er[m, f]))
                raw_pan = max(-0.999999, min(0.999999, (ar - al) / (ar + al + 1e-12)))
                u = max(-1.0, min(1.0, math.atanh(raw_pan) * inv_alpha))
                if abs(u) < min_abs_u:
                    continue

                best_li = -1
                same_side_count = 0
                d1 = 1e9
                d2 = abs(u) if mask_center else 1e9
                for li, tr_u in enumerate(tr_us):
                    d = abs(u - tr_u)
                    if u * tr_u > 0.0:
                        same_side_count += 1
                        if d < d1:
                            if d1 < d2:
                                d2 = d1
                            d1 = d
                            best_li = li
                        elif d < d2:
                            d2 = d
                    elif d < d2:
                        d2 = d
                if best_li < 0:
                    continue
                tr_best_u = tr_us[best_li]
                if abs(u) < max(min_abs_u, 0.34 * abs(tr_best_u)):
                    continue
                if same_side_count == 1:
                    if abs(u) < abs(tr_best_u) and d1 > 0.56:
                        continue
                    sep = max(0.25, min(1.0, (abs(u) - 0.12) / 0.38))
                else:
                    if d1 > 0.56:
                        continue
                    sep = 1.0 if d2 >= 1e8 else max(0.0, min(1.0, (d2 - d1) / (d2 + d1 + 0.06)))
                coh_w = max(0.15, min(1.0, (coh3 - 0.26) / 0.50))
                w = (sep ** 3) * coh_w
                total_sum[best_li] += e_tot
                if sep >= 0.35:
                    clean_sum[best_li] += e_tot * sep
                if w < 0.03:
                    continue
                multi_spatial[best_li, band, 0] += w * float(sub_el[m, f])
                multi_spatial[best_li, band, 1] += w * float(sub_er[m, f])
                multi_spatial[best_li, band, 2] += w * float(sub_cre[m, f])
                multi_spatial[best_li, band, 3] += w * float(sub_cim[m, f])

        for li, tr in enumerate(live):
            purity = max(0.0, min(1.0, float(clean_sum[li] / total_sum[li]))) if total_sum[li] > 1e-12 else 0.0
            if purity >= 0.18:
                tr["bands"] = multi_spatial[li]
                tr["purity"] = purity
