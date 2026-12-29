"""Multi-source spatial arbitration and end-to-end stereo/binaural analysis pipeline."""
from __future__ import annotations

import bisect
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import wave

import numpy as np

from . import binaural, pulse_bearing
from .circular_tracker import WorldCircularTracker
from .config import load_config, wrap_deg
from .dsp import MultiBandAudioAnalyzer, StftDuetDecomposer
from .kinematics import KinematicFrontBackSolver, RingHeadingSyncBuffer


class MultiSourceSpatialLocalizer:
    """Per-track + world-frame circular Bayesian 360° spatial audio localizer.

    Fuses listener-rotation spherical kinematics, 28-band binaural HRTF & CASA glimpse
    matching, repeating harmonic pulse bearing estimation, and 72-azimuth circular
    Bayesian posterior tracking with conflict arbitration.
    """

    def __init__(self, cfg: Optional[Dict[str, Any]] = None) -> None:
        self.cfg = cfg if cfg is not None else load_config()
        self.solvers: Dict[int, Dict[str, Any]] = {}
        channel_bias = float(self.cfg["audio"].get("channel_bias_db", 0.0))
        self.profile = binaural.load_profile(
            bool(self.cfg["audio"].get("binaural_profile", True)),
            channel_bias_db=channel_bias,
        )
        self.matches = binaural.ConsecutiveMatches() if self.profile else None
        self.broadband = binaural.BroadbandCheck() if self.profile else None
        self.filtered = binaural.FilteredCheck() if self.profile else None
        k = self.cfg["kinematics"]
        min_turn = k["yaw_span_deg_aggressive" if k.get("mode") == "aggressive" else "yaw_span_deg_conservative"]
        self.pulse = (
            pulse_bearing.RepeatedPulse(min_turn)
            if self.cfg["audio"].get("repeated_pulse", True)
            else None
        )
        self.circular = WorldCircularTracker(self.cfg)

    def reset(self) -> None:
        self.solvers.clear()
        self.circular.reset()
        if self.matches:
            self.matches = binaural.ConsecutiveMatches()
            self.broadband.reset()
            self.filtered.reset()
        if self.pulse:
            self.pulse.clear()

    def pause(self, ts_ms: float, contaminated: bool = False) -> None:
        self.solvers.clear()
        if contaminated:
            self.circular.reset()
        if self.matches:
            self.matches = binaural.ConsecutiveMatches()
            self.broadband.reset()
            self.filtered.reset()
        if self.pulse:
            self.pulse.pause(ts_ms, contaminated)

    def update_tracks(
        self,
        ts_ms: float,
        tracks: List[Dict[str, Any]],
        ring: RingHeadingSyncBuffer,
        yaw_now_cw: float,
        heading_locked: bool = True,
        near_field_mask: bool = False,
        query_ts_ms: Optional[float] = None,
        center_probe: Any = None,
        ring_delay_ms: float = 0.0,
    ) -> List[Dict[str, Any]]:
        """Update per-track 360° azimuth and front/back hemisphere estimates."""
        q_ts = float(ts_ms if query_ts_ms is None else query_ts_ms)
        if not heading_locked:
            self.pause(ts_ms, near_field_mask or sum(t.get("rms", 0.0) > 0 for t in tracks) > 1)
            return []

        stale = [tid for tid, rec in self.solvers.items() if (ts_ms - rec["last_seen_ms"]) > 1800.0]
        for tid in stale:
            del self.solvers[tid]

        acoustic = pulse = broadband = filtered = None
        allowed = (not near_field_mask) and (-50.0 <= ts_ms - q_ts <= 120.0)
        ring_t = q_ts - ring_delay_ms
        q_audio = None if near_field_mask else ring.query(ring_t)

        if self.matches:
            acoustic = self.matches.update(self.profile, tracks, q_ts, ring.epoch_id, allowed)
            broadband = self.broadband.update(self.profile, tracks, q_ts, ring.epoch_id, allowed)
            if acoustic is None or (
                broadband is not None
                and abs(broadband[0]) < 40
                and 40 <= abs(acoustic[0]) <= 45
                and acoustic[0] * broadband[0] > 0
            ):
                acoustic = broadband
            filtered = self.filtered.update(self.profile, tracks, q_ts, ring.epoch_id, allowed)

        if self.pulse:
            p_yaw, p_ep = q_audio if q_audio is not None else (yaw_now_cw, ring.epoch_id)
            pulse = self.pulse.update(
                tracks,
                q_ts,
                p_yaw,
                p_ep,
                allowed and (q_audio is not None or ring_delay_ms == 0.0),
                center_probe,
            )

        listener_speed = ring.query_speed(ring_t) if hasattr(ring, "query_speed") else 0.0
        anchors: Dict[int, Tuple[float, float, str]] = {}
        per_track_direct: Dict[int, Dict[str, Any]] = {}

        out: List[Dict[str, Any]] = []
        for tr in tracks[:4]:
            tid = int(tr["track_id"])
            if tid <= 0 or not (float(tr.get("rms", 0.0)) >= 0.0026):
                continue
            if near_field_mask and abs(float(tr["u_lat"])) < 0.17:
                continue
            rec = self.solvers.get(tid)
            if rec is None:
                rec = {
                    "solver": KinematicFrontBackSolver(self.cfg),
                    "last_seen_ms": ts_ms,
                    "last_audio_ms": -1.0,
                }
                self.solvers[tid] = rec
            rec["last_seen_ms"] = ts_ms
            solver: KinematicFrontBackSolver = rec["solver"]

            if q_ts > rec["last_audio_ms"]:
                rec["last_audio_ms"] = q_ts
                if q_audio is not None:
                    q_yaw, q_ep = q_audio
                    t_vec = np.array(
                        [
                            float(tr.get("t0", 0.0)),
                            float(tr.get("t1", 0.0)),
                            float(tr.get("t2", 0.0)),
                            float(tr.get("t3", 0.0)),
                        ],
                        dtype=np.float64,
                    )
                    tn = float(np.linalg.norm(t_vec))
                    timbre = (t_vec / tn) if tn > 1e-6 else None
                    coh_proxy = 0.78 if int(tr.get("cue_kind", 0)) != 1 else 0.72
                    u_val = max(-1.0, min(1.0, float(tr["u_lat"])))
                    solver.push_and_solve(
                        q_ts,
                        q_yaw,
                        u_val,
                        q_ep,
                        weight=max(0.01, float(tr.get("rms", 0.05))),
                        coherence=coh_proxy,
                        timbre=timbre,
                        listener_speed=listener_speed,
                    )

            lbl, conf, ks, alpha_rel = solver.get_held_with_angle(float(ts_ms), current_yaw_cw=yaw_now_cw)
            anchor_kind = "kinematics" if lbl != "unknown" else ""
            tr_pulse = False
            conflicted = False
            if pulse is not None:
                alpha_rel, conf = pulse
                pulse_label = "front" if abs(alpha_rel) < 90 else "back"
                if lbl not in ("unknown", pulse_label):
                    lbl, conf, ks, alpha_rel = "unknown", 0.0, 0.0, 0.0
                    conflicted = True
                else:
                    lbl, ks = pulse_label, conf
                    tr_pulse = True
                    anchor_kind = "pulse"
            elif lbl != "unknown" and self.pulse and allowed:
                refined = self.pulse.refine(tr, q_ts, alpha_rel)
                if refined is not None:
                    alpha_rel = refined
                    tr_pulse = True
                    anchor_kind = "pulse"

            if (
                not tr_pulse
                and not conflicted
                and lbl == "front"
                and broadband is not None
                and abs(broadband[0]) <= 45
                and abs(alpha_rel) <= 45
                and alpha_rel * broadband[0] > 0
                and abs(broadband[0] - alpha_rel) > 8
            ):
                alpha_rel, conf = broadband
                ks = 0.0
                anchor_kind = "broadband"

            if not tr_pulse and not conflicted and acoustic is not None and (
                lbl == "unknown"
                or (
                    int(tr.get("cue_kind", 0)) != 1
                    and float(ts_ms) - solver.held_set_ms > 120.0
                    and abs(float(wrap_deg(acoustic[0] - alpha_rel))) > 15.0
                )
            ):
                alpha_rel, conf = acoustic
                lbl = "front" if abs(alpha_rel) < 90 else "back"
                ks = 0.0
                anchor_kind = "binaural"
            elif not tr_pulse and not conflicted and lbl == "unknown" and filtered is not None:
                alpha_rel, conf = filtered
                lbl, ks = "front", 0.0
                anchor_kind = "filtered"

            if (
                not tr_pulse
                and not conflicted
                and lbl == "unknown"
                and allowed
                and self.profile is not None
                and tr.get("bands") is not None
            ):
                if float(tr.get("purity", 1.0)) >= 0.55:
                    rear_ang = self.profile.rear_shallow(tr["bands"], float(tr["u_lat"]))
                    if rear_ang is not None:
                        anchors[tid] = (rear_ang, 0.56, "rear_shallow")

            if lbl != "unknown":
                lateral = math.sin(math.radians(alpha_rel))
                observed = float(tr["u_lat"])
                if observed * lateral < -1e-6 or (not tr_pulse and abs(observed) > 1.10 * abs(lateral) + 0.18):
                    lbl, conf, ks, alpha_rel = "unknown", 0.0, 0.0, 0.0
                    conflicted = True
                else:
                    anchors[tid] = (alpha_rel, conf, anchor_kind or "binaural")

            per_track_direct[tid] = {
                "tr": tr,
                "lbl": lbl,
                "conf": conf,
                "ks": ks,
                "alpha_rel": alpha_rel,
                "pulse": tr_pulse,
                "anchor_kind": anchor_kind,
                "conflicted": conflicted,
            }

        bay_results: Dict[int, Dict[str, Any]] = {}
        if allowed and q_audio is not None:
            q_yaw_bay, q_ep_bay = q_audio
            bay_tracks = [
                per_track_direct[tid]["tr"]
                for tid in per_track_direct
                if not per_track_direct[tid]["conflicted"]
            ]
            bay_results = self.circular.update(
                q_ts,
                bay_tracks,
                q_yaw_bay,
                q_ep_bay,
                self.profile,
                anchors,
                listener_speed=listener_speed,
            )

        for tid, d in per_track_direct.items():
            tr = d["tr"]
            lbl = d["lbl"]
            conf = d["conf"]
            ks = d["ks"]
            alpha_rel = d["alpha_rel"]
            tr_pulse = d["pulse"]
            spread_deg = 7.0 if tr_pulse else (10.0 if lbl != "unknown" else 0.0)
            multi_safe = False

            bay = None if d["conflicted"] else bay_results.get(tid)
            if lbl == "unknown" and bay is not None:
                lbl = bay["fb_label"]
                conf = bay["confidence"]
                alpha_rel = bay["alpha_rel_deg"]
                spread_deg = bay["spread_deg"]
                ks = max(ks, 0.55 * conf)
                multi_safe = True
            elif lbl != "unknown" and bay is not None:
                if bay["fb_label"] == lbl:
                    spread_deg = min(spread_deg, bay["spread_deg"])
                    multi_safe = True

            code = 1 if lbl == "front" else (2 if lbl == "back" else 0)
            out.append(
                {
                    "track_id": tid,
                    "u_lat": float(tr["u_lat"]),
                    "cue_kind": int(tr.get("cue_kind", 0)),
                    "fb_label": lbl,
                    "fb_code": code,
                    "confidence": float(conf),
                    "kin_score": float(ks),
                    "alpha_rel_deg": float(alpha_rel),
                    "audio_ms": int(q_ts),
                    "pulse": tr_pulse and code != 0,
                    "multi_safe": multi_safe or (d["anchor_kind"] == "kinematics" and code != 0),
                    "spread_deg": float(spread_deg) if code != 0 else 0.0,
                    "strength": float(tr.get("strength", 0.0)),
                }
            )
        return out


class StereoSpatialAnalyzer:
    """High-level end-to-end streaming and WAV spatial audio analyzer.

    Combines ``MultiBandAudioAnalyzer``, ``StftDuetDecomposer``, ``RingHeadingSyncBuffer``,
    and ``MultiSourceSpatialLocalizer`` into a unified pure-Python pipeline.
    """

    def __init__(
        self,
        sample_rate: int = 48000,
        cfg: Optional[Dict[str, Any]] = None,
    ) -> None:
        base_cfg = load_config(overrides={"audio": {"sample_rate": int(sample_rate)}})
        if cfg:
            for k, v in cfg.items():
                if isinstance(v, dict) and isinstance(base_cfg.get(k), dict):
                    base_cfg[k].update(v)
                else:
                    base_cfg[k] = v
        self.cfg = base_cfg
        self.sample_rate = int(self.cfg["audio"]["sample_rate"])
        self.multiband = MultiBandAudioAnalyzer(self.cfg)
        self.decomposer = StftDuetDecomposer(sample_rate=self.sample_rate)
        self.heading_buffer = RingHeadingSyncBuffer(
            max_gap_ms=float(self.cfg["kinematics"].get("max_gap_ms", 250.0))
        )
        self.localizer = MultiSourceSpatialLocalizer(self.cfg)
        self._last_yaw_cw = 0.0
        self._epoch_id = 0

    def reset(self) -> None:
        self.multiband.reset()
        self.decomposer.reset()
        self.heading_buffer.reset_epoch()
        self.localizer.reset()
        self._last_yaw_cw = 0.0

    def push_heading(
        self,
        ts_ms: float,
        yaw_cw_deg: float,
        epoch_id: Optional[int] = None,
        listener_speed: float = 0.0,
    ) -> None:
        """Record a clockwise-positive listener yaw measurement (in degrees)."""
        ep = self._epoch_id if epoch_id is None else int(epoch_id)
        self._epoch_id = ep
        self._last_yaw_cw = float(yaw_cw_deg)
        self.heading_buffer.push(ts_ms, yaw_cw_deg, epoch_id=ep, listener_speed=listener_speed)

    def process_frame(
        self,
        ts_ms: float,
        stereo_pcm: np.ndarray,
        yaw_cw_deg: Optional[float] = None,
        heading_locked: bool = True,
        listener_speed: float = 0.0,
    ) -> Dict[str, Any]:
        """Analyze one stereo PCM block ``(N, 2)`` and return broadband + per-source spatial estimates."""
        if yaw_cw_deg is not None:
            self.push_heading(ts_ms, yaw_cw_deg, listener_speed=listener_speed)
        elif not self.heading_buffer.buf and heading_locked:
            self.push_heading(ts_ms, self._last_yaw_cw, listener_speed=listener_speed)

        frame_feat = self.multiband.analyze_frame(ts_ms, stereo_pcm)
        raw_tracks = self.decomposer.process_block(
            ts_ms,
            stereo_pcm,
            near_field_mask=frame_feat.near_field_mask,
            extract_spatial=heading_locked,
        )
        localized = self.localizer.update_tracks(
            ts_ms=ts_ms,
            tracks=raw_tracks,
            ring=self.heading_buffer,
            yaw_now_cw=self._last_yaw_cw,
            heading_locked=heading_locked,
            near_field_mask=frame_feat.near_field_mask,
            query_ts_ms=ts_ms,
            center_probe=self.decomposer.center_probe,
        )
        return {
            "ts_ms": float(ts_ms),
            "yaw_cw_deg": float(self._last_yaw_cw),
            "broadband": {
                "rms_l": frame_feat.rms_l,
                "rms_r": frame_feat.rms_r,
                "pan_wide": frame_feat.pan_wide,
                "pan_dir": frame_feat.pan_dir,
                "itd_ms": frame_feat.itd_ms,
                "u_lat": frame_feat.u_lat,
                "coherence": frame_feat.coherence,
                "near_field_mask": frame_feat.near_field_mask,
                "hrtf_core_active": frame_feat.hrtf_core_active,
            },
            "sources": localized,
        }

    @classmethod
    def analyze_wav(
        cls,
        wav_path: Path | str,
        headings: Optional[Sequence[Tuple[float, float]]] = None,
        frame_ms: float = 40.0,
        cfg: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Run offline spatial localization across a 2-channel PCM WAV file.

        ``headings`` is an optional sorted sequence of ``(ts_ms, yaw_cw_deg)`` tuples.
        If omitted, a stationary listener heading ``yaw_cw_deg = 0.0`` is assumed.
        """
        with wave.open(str(wav_path), "rb") as w:
            if w.getnchannels() != 2:
                raise ValueError(f"Expected 2-channel stereo WAV, got {w.getnchannels()} channels")
            sr = w.getframerate()
            sampwidth = w.getsampwidth()
            raw = w.readframes(w.getnframes())

        if sampwidth == 2:
            pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        elif sampwidth == 4:
            pcm = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
        elif sampwidth == 1:
            pcm = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        else:
            raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")
        pcm = pcm.reshape(-1, 2)

        analyzer = cls(sample_rate=sr, cfg=cfg)
        h_ts = [float(item[0]) for item in headings] if headings else []
        h_yaws = [float(item[1]) for item in headings] if headings else []

        def interp_yaw(t_ms: float) -> float:
            if not h_ts:
                return 0.0
            idx = bisect.bisect_left(h_ts, t_ms)
            if idx <= 0:
                return h_yaws[0]
            if idx >= len(h_ts):
                return h_yaws[-1]
            t0, t1 = h_ts[idx - 1], h_ts[idx]
            a = (t_ms - t0) / max(1e-6, t1 - t0)
            return h_yaws[idx - 1] + a * (h_yaws[idx] - h_yaws[idx - 1])

        block_n = max(512, int(round((frame_ms / 1000.0) * sr)))
        frames_out: List[Dict[str, Any]] = []
        for start in range(0, len(pcm) - block_n + 1, block_n):
            t_end_ms = ((start + block_n) / float(sr)) * 1000.0
            yaw = interp_yaw(t_end_ms)
            res = analyzer.process_frame(t_end_ms, pcm[start : start + block_n], yaw_cw_deg=yaw)
            frames_out.append(res)

        resolved_count = sum(
            1 for fr in frames_out for s in fr["sources"] if s["fb_label"] in ("front", "back")
        )
        multi_frame_count = sum(1 for fr in frames_out if len(fr["sources"]) >= 2)
        return {
            "sample_rate": sr,
            "total_frames": len(frames_out),
            "multi_source_frames": multi_frame_count,
            "resolved_360_detections": resolved_count,
            "frames": frames_out,
        }
