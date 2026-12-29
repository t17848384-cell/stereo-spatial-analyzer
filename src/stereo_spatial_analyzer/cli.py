"""Command-line interface and deterministic self-test suite for stereo-spatial-analyzer."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import binaural
from .config import load_config
from .dsp import MultiBandAudioAnalyzer, StftDuetDecomposer
from .fusion import MultiSourceSpatialLocalizer, StereoSpatialAnalyzer
from .kinematics import KinematicFrontBackSolver, RingHeadingSyncBuffer


def run_selftest() -> Dict[str, Any]:
    """Run built-in deterministic DSP, binaural, kinematic, and Bayesian verification checks."""
    t0 = time.perf_counter()
    cfg = load_config()
    sr = int(cfg["audio"]["sample_rate"])

    # 1. Multi-band directional isolation under centered low-frequency masking
    aa = MultiBandAudioAnalyzer(cfg)
    t = np.arange(sr // 10) / float(sr)
    low_rumble = 0.45 * np.sin(2.0 * np.pi * 120.0 * t)
    high_cue = 0.14 * np.sin(2.0 * np.pi * 2300.0 * t)
    mix = np.stack([low_rumble, low_rumble + high_cue], axis=1).astype(np.float32)
    af = aa.analyze_frame(1000.0, mix)
    assert af.pan_wide < 0.10 and af.hrtf_core_active and af.pan_dir > 0.45, f"Multi-band isolation failed: {af}"

    # 2. Sub-sample GCC-PHAT ITD sign agreement (right channel leads -> positive ITD)
    rng = np.random.default_rng(42)
    noise_sig = rng.standard_normal(sr // 10).astype(np.float32) * 0.2
    left_delayed = np.concatenate([np.zeros(15, dtype=np.float32), noise_sig[:-15]]) * 0.4
    right_early = noise_sig * 1.0
    af_itd = aa.analyze_frame(1500.0, np.stack([left_delayed, right_early], axis=1))
    assert af_itd.pan_dir > 0.35 and af_itd.itd_ms > 0.25 and not af_itd.conflict_veto and af_itd.u_lat is not None

    # 3. Centered near-field high-energy burst suppression with 350 ms tail hold
    burst = np.stack(
        [0.32 * np.sin(2.0 * np.pi * 800.0 * t), 0.31 * np.sin(2.0 * np.pi * 800.0 * t)],
        axis=1,
    ).astype(np.float32)
    f1 = aa.analyze_frame(2000.0, burst)
    f2 = aa.analyze_frame(2200.0, np.stack([0.01 * high_cue, high_cue], axis=1).astype(np.float32))
    f3 = aa.analyze_frame(2400.0, np.stack([0.01 * high_cue, high_cue], axis=1).astype(np.float32))
    assert f1.near_field_mask and f2.near_field_mask and (not f3.near_field_mask)

    # 4. Spherical listener-rotation Front vs Back disambiguation
    ks_front = KinematicFrontBackSolver(cfg)
    lbl_front = "unknown"
    for idx, yaw_cw in enumerate([0.0, 4.0, 8.0, 12.0]):
        u_front = 0.72 * math.sin(math.radians(35.0 - yaw_cw))
        lbl_front, _, _ = ks_front.push_and_solve(3000.0 + idx * 80.0, yaw_cw, u_front, epoch_id=0)
    assert lbl_front == "front"

    ks_back = KinematicFrontBackSolver(cfg)
    lbl_back = "unknown"
    for idx, yaw_cw in enumerate([0.0, 4.0, 8.0, 12.0]):
        u_back = 0.72 * math.sin(math.radians(145.0 - yaw_cw))
        lbl_back, _, _ = ks_back.push_and_solve(4000.0 + idx * 80.0, yaw_cw, u_back, epoch_id=0)
    assert lbl_back == "back"

    # 5. Multi-source concurrent Front-Left (-35°) + Back-Right (+145°) & 145° rotation flip
    ring_mt = RingHeadingSyncBuffer(max_gap_ms=250.0)
    mgr = MultiSourceSpatialLocalizer(cfg)
    mt_res: List[Dict[str, Any]] = []
    for idx, turn_cw in enumerate([0.0, 4.0, 8.0, 12.0]):
        t_m = 5000.0 + idx * 80.0
        ring_mt.push(t_m, turn_cw, epoch_id=0)
        tr_list = [
            {
                "track_id": 101, "cue_kind": 0,
                "u_lat": 0.72 * math.sin(math.radians(-35.0 - turn_cw)),
                "strength": 0.85, "rms": 0.12, "t0": 0.6, "t1": -0.4, "t2": 0.5, "t3": -0.5,
            },
            {
                "track_id": 102, "cue_kind": 0,
                "u_lat": 0.72 * math.sin(math.radians(145.0 - turn_cw)),
                "strength": 0.80, "rms": 0.11, "t0": -0.5, "t1": 0.6, "t2": -0.4, "t3": 0.5,
            },
        ]
        mt_res = mgr.update_tracks(t_m, tr_list, ring_mt, turn_cw, heading_locked=True, near_field_mask=False)
    by_tid = {x["track_id"]: x for x in mt_res}
    assert by_tid[101]["fb_label"] == "front" and by_tid[102]["fb_label"] == "back"

    solver102 = mgr.solvers[102]["solver"]
    mt_flipped = solver102.get_held_with_angle(5460.0, 145.0)
    assert mt_flipped[0] == "front" and abs(mt_flipped[3]) < 15.0

    # 6. WorldCircularTracker continuity across volatile track-ID transitions
    hop_mgr = MultiSourceSpatialLocalizer(cfg)
    hop_ring = RingHeadingSyncBuffer()
    hop_res: List[Dict[str, Any]] = []
    for idx, turn_cw in enumerate([0.0, 3.0, 6.0, 9.0, 12.0, 15.0]):
        t_h = 8000.0 + idx * 70.0
        hop_ring.push(t_h, turn_cw, epoch_id=0, listener_speed=4.0)
        tr_hop = [
            {
                "track_id": 200 + idx, "cue_kind": 0,
                "u_lat": 0.78 * math.sin(math.radians(140.0 - turn_cw)),
                "strength": 0.82, "rms": 0.11, "t0": 0.5, "t1": 0.5, "t2": 0.5, "t3": 0.5, "purity": 1.0,
            }
        ]
        hop_res = hop_mgr.update_tracks(t_h, tr_hop, hop_ring, turn_cw)
    assert hop_res and hop_res[0]["fb_label"] == "back" and hop_res[0]["multi_safe"]

    # 7. Binaural static channel-bias compensation & zero-IPD amplitude-pan rejection
    raw_bands = np.ones((28, 4), dtype=float)
    raw_bands[:, 1] = 10.0 ** (1.0 / 10.0)
    raw_bands[:, 2] = np.sqrt(raw_bands[:, 0] * raw_bands[:, 1])
    raw_bands[:, 3] = 0.0
    f_unbiased = binaural.features(raw_bands, 1, channel_bias_db=0.0)
    f_comp = binaural.features(raw_bands, 1, channel_bias_db=1.0)
    assert abs(f_unbiased[:, 0].mean()) > 0.05 and abs(f_comp[:, 0].mean()) < 1e-9

    profile = binaural.load_profile(True)
    assert profile is not None
    # Pure zero-phase amplitude-panned stereo (Im == 0) must be rejected by the zero-IPD null test
    zero_ipd_bands = np.zeros((28, 4), dtype=float)
    zero_ipd_bands[:, 0] = 0.25
    zero_ipd_bands[:, 1] = 1.00
    zero_ipd_bands[:, 2] = 0.50
    zero_ipd_bands[:, 3] = 0.00
    assert profile.log_likelihood_72(zero_ipd_bands, lateral=0.45) is None

    # 8. STFT-DUET 2-source separation from raw stereo waveform
    decomp = StftDuetDecomposer(sample_rate=48000)
    n_blk = 1920  # 40 ms @ 48 kHz
    tb = np.arange(n_blk * 2) / 48000.0
    s_left = 0.16 * np.sin(2.0 * np.pi * 950.0 * tb)
    s_right = 0.16 * np.sin(2.0 * np.pi * 3400.0 * tb)
    duet_pcm = np.stack([1.0 * s_left + 0.18 * s_right, 0.18 * s_left + 1.0 * s_right], axis=1)
    decomp.process_block(0.0, duet_pcm[:n_blk])
    duet_tracks = decomp.process_block(40.0, duet_pcm[n_blk:])
    sides = sorted(np.sign(t["u_lat"]) for t in duet_tracks)
    assert len(duet_tracks) == 2 and sides == [-1.0, 1.0], f"DUET 2-source separation failed: {duet_tracks}"

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "ok": True,
        "multiband_directional_isolation": {
            "pan_wide": round(af.pan_wide, 4),
            "pan_dir": round(af.pan_dir, 4),
            "hrtf_core_active": af.hrtf_core_active,
        },
        "gcc_phat_itd": {
            "pan_dir": round(af_itd.pan_dir, 4),
            "itd_ms": round(af_itd.itd_ms, 4),
        },
        "spherical_kinematics": {
            "front_source_12deg_turn": lbl_front,
            "back_source_12deg_turn": lbl_back,
        },
        "multi_source_tracking": {
            "track_101_front_left": by_tid[101]["fb_label"],
            "track_102_back_right": by_tid[102]["fb_label"],
            "track_102_after_145deg_turn": mt_flipped[0],
            "track_id_hop_bayesian_continuity": hop_res[0]["fb_label"],
            "duet_separated_sources": len(duet_tracks),
        },
        "zero_ipd_non_hrtf_rejected": True,
        "elapsed_ms": round(elapsed_ms, 2),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="stereo-spatial-analyzer",
        description="Multi-source stereo/binaural spatial audio localization toolkit.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("selftest", help="Run built-in deterministic acoustic and Bayesian self-tests.")

    p_wav = sub.add_parser("analyze", help="Analyze a 2-channel stereo WAV file.")
    p_wav.add_argument("wav", type=Path, help="Path to a 2-channel PCM WAV file.")
    p_wav.add_argument(
        "--headings-json",
        type=Path,
        default=None,
        help="Optional JSON file containing [[ts_ms, yaw_cw_deg], ...] listener yaw samples.",
    )
    p_wav.add_argument("--frame-ms", type=float, default=40.0, help="Analysis frame duration in ms (default: 40).")
    p_wav.add_argument("--summary-only", action="store_true", help="Print summary statistics without per-frame list.")

    args = parser.parse_args(argv)
    if args.command == "selftest":
        report = run_selftest()
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    if args.command == "analyze":
        headings: Optional[List[Tuple[float, float]]] = None
        if args.headings_json is not None:
            raw_h = json.loads(args.headings_json.read_text(encoding="utf-8"))
            headings = [(float(item[0]), float(item[1])) for item in raw_h]
        result = StereoSpatialAnalyzer.analyze_wav(args.wav, headings=headings, frame_ms=args.frame_ms)
        if args.summary_only:
            result = {k: v for k, v in result.items() if k != "frames"}
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
