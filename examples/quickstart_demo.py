"""Quickstart example: concurrent two-source separation and 360-degree azimuth disambiguation."""
from __future__ import annotations

import json
import math
import numpy as np

from stereo_spatial_analyzer import (
    MultiSourceSpatialLocalizer,
    RingHeadingSyncBuffer,
    StereoSpatialAnalyzer,
    load_config,
)


def demo_waveform_duet_separation() -> None:
    """Separate two simultaneous stereo sources from raw 48 kHz PCM frames."""
    sr = 48000
    analyzer = StereoSpatialAnalyzer(sample_rate=sr)
    frame_samples = int(0.040 * sr)  # 40 ms blocks

    for step in range(4):
        t0 = step * frame_samples
        t = np.arange(t0, t0 + frame_samples) / float(sr)
        src_left = 0.15 * np.sin(2.0 * np.pi * 850.0 * t)
        src_right = 0.15 * np.sin(2.0 * np.pi * 3200.0 * t)
        stereo = np.stack(
            [1.00 * src_left + 0.18 * src_right, 0.18 * src_left + 1.00 * src_right],
            axis=1,
        )
        out = analyzer.process_frame(ts_ms=(step + 1) * 40.0, stereo_pcm=stereo, yaw_cw_deg=0.0)

    print("=== Waveform STFT-DUET Multi-Source Separation ===")
    print(json.dumps(out["sources"], indent=2))


def demo_kinematic_and_bayesian_360() -> None:
    """Disambiguate simultaneous Front-Left (-35°) and Back-Right (+145°) sources during a 12° head turn."""
    cfg = load_config()
    ring = RingHeadingSyncBuffer()
    localizer = MultiSourceSpatialLocalizer(cfg)

    results = []
    for idx, yaw_cw_deg in enumerate([0.0, 4.0, 8.0, 12.0]):
        ts_ms = 1000.0 + idx * 80.0
        ring.push(ts_ms, yaw_cw_deg, epoch_id=0)
        tracks = [
            {
                "track_id": 1,
                "cue_kind": 0,
                "u_lat": 0.75 * math.sin(math.radians(-35.0 - yaw_cw_deg)),
                "strength": 0.85,
                "rms": 0.12,
                "t0": 0.6, "t1": -0.4, "t2": 0.5, "t3": -0.5,
            },
            {
                "track_id": 2,
                "cue_kind": 0,
                "u_lat": 0.75 * math.sin(math.radians(145.0 - yaw_cw_deg)),
                "strength": 0.80,
                "rms": 0.11,
                "t0": -0.5, "t1": 0.6, "t2": -0.4, "t3": 0.5,
            },
        ]
        results = localizer.update_tracks(ts_ms, tracks, ring, yaw_now_cw=yaw_cw_deg)

    print("\n=== Concurrent Multi-Source 360° Front/Back Disambiguation ===")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    demo_waveform_duet_separation()
    demo_kinematic_and_bayesian_360()
