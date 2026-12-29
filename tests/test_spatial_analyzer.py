"""Comprehensive unit and integration tests for stereo-spatial-analyzer."""
from __future__ import annotations

import math
from pathlib import Path
import tempfile
import unittest
import wave

import numpy as np

from stereo_spatial_analyzer import (
    BinauralProfile,
    KinematicFrontBackSolver,
    MultiBandAudioAnalyzer,
    MultiSourceSpatialLocalizer,
    RepeatedPulse,
    RingHeadingSyncBuffer,
    StereoSpatialAnalyzer,
    StftDuetDecomposer,
    WorldCircularTracker,
    extract_28band_cross_spectrum,
    features,
    load_config,
    load_profile,
    wrap_deg,
)
from stereo_spatial_analyzer.cli import run_selftest


class TestDspAndDecomposer(unittest.TestCase):
    def test_multiband_low_frequency_mask_isolation(self) -> None:
        cfg = load_config()
        aa = MultiBandAudioAnalyzer(cfg)
        sr = 48000
        t = np.arange(sr // 10) / float(sr)
        centered_low = 0.45 * np.sin(2.0 * np.pi * 120.0 * t)
        right_mid = 0.14 * np.sin(2.0 * np.pi * 2300.0 * t)
        stereo = np.stack([centered_low, centered_low + right_mid], axis=1)
        feat = aa.analyze_frame(100.0, stereo)
        self.assertLess(abs(feat.pan_wide), 0.10)
        self.assertTrue(feat.hrtf_core_active)
        self.assertGreater(feat.pan_dir, 0.45)

    def test_gcc_phat_itd_sign_and_near_field_burst_gate(self) -> None:
        cfg = load_config()
        aa = MultiBandAudioAnalyzer(cfg)
        sr = 48000
        rng = np.random.default_rng(7)
        sig = rng.standard_normal(sr // 10) * 0.2
        left_delayed = np.concatenate([np.zeros(14), sig[:-14]]) * 0.45
        feat = aa.analyze_frame(200.0, np.stack([left_delayed, sig], axis=1))
        self.assertGreater(feat.itd_ms, 0.22)
        self.assertGreater(feat.pan_dir, 0.30)
        self.assertFalse(feat.conflict_veto)

        t = np.arange(sr // 10) / float(sr)
        loud_center = np.stack([0.32 * np.sin(2 * np.pi * 700 * t), 0.31 * np.sin(2 * np.pi * 700 * t)], axis=1)
        b1 = aa.analyze_frame(1000.0, loud_center)
        b2 = aa.analyze_frame(1200.0, np.stack([0.01 * sig, 0.2 * sig], axis=1))
        b3 = aa.analyze_frame(1400.0, np.stack([0.01 * sig, 0.2 * sig], axis=1))
        self.assertTrue(b1.near_field_mask)
        self.assertTrue(b2.near_field_mask)
        self.assertFalse(b3.near_field_mask)

    def test_stft_duet_two_source_and_antiphase_guard(self) -> None:
        decomp = StftDuetDecomposer(sample_rate=48000)
        n = 1920
        t = np.arange(2 * n) / 48000.0
        s1 = 0.16 * np.sin(2.0 * np.pi * 900.0 * t)
        s2 = 0.16 * np.sin(2.0 * np.pi * 3600.0 * t)
        mix = np.stack([s1 + 0.15 * s2, 0.15 * s1 + s2], axis=1)
        decomp.process_block(0.0, mix[:n])
        tracks = decomp.process_block(40.0, mix[n:])
        self.assertEqual(len(tracks), 2)
        self.assertLess(min(tr["u_lat"] for tr in tracks), -0.3)
        self.assertGreater(max(tr["u_lat"] for tr in tracks), 0.3)
        for tr in tracks:
            self.assertIn("bands", tr)
            self.assertEqual(tr["bands"].shape, (28, 4))

        # Centered anti-phase (< 920 Hz) diffuse signal must trigger diffuse_antiphase_mask
        decomp.reset()
        anti = 0.18 * np.sin(2.0 * np.pi * 400.0 * t)
        anti_mix = np.stack([anti, -anti], axis=1)
        decomp.process_block(100.0, anti_mix[:n])
        anti_tracks = decomp.process_block(140.0, anti_mix[n:])
        self.assertTrue(decomp.diffuse_antiphase_mask)
        self.assertEqual(len(anti_tracks), 0)

    def test_extract_28band_cross_spectrum_shape(self) -> None:
        sr = 48000
        t = np.arange(2400) / float(sr)
        pcm = np.stack([0.1 * np.sin(2 * np.pi * 1000 * t), 0.2 * np.sin(2 * np.pi * 1000 * t)], axis=1)
        bands, split = extract_28band_cross_spectrum(pcm, sample_rate=sr)
        self.assertEqual(bands.shape, (28, 4))
        self.assertIsNotNone(split)
        assert split is not None
        self.assertEqual(split.shape, (2, 28, 4))


class TestBinauralAndGlimpse(unittest.TestCase):
    def test_profile_loads_and_rejects_zero_ipd_panning(self) -> None:
        profile = load_profile(True)
        self.assertIsInstance(profile, BinauralProfile)
        assert profile is not None
        self.assertIsNotNone(profile.ext_templates)

        # Pure amplitude-panned stereo has zero imaginary cross-spectrum (IPD == 0)
        panned = np.zeros((28, 4), dtype=float)
        panned[:, 0] = 0.2
        panned[:, 1] = 0.9
        panned[:, 2] = math.sqrt(0.2 * 0.9)
        panned[:, 3] = 0.0
        self.assertIsNone(profile.log_likelihood_72(panned, lateral=0.5))

    def test_hrtf_template_self_consistency_front_and_rear(self) -> None:
        profile = load_profile(True)
        assert profile is not None and profile.ext_templates is not None and profile.ext_angles is not None

        # Synthesize a right-side (+1) 28-band cross-spectrum from a calibrated front (35°) and rear (145°) template
        for target_deg, expected_front in [(35.0, True), (145.0, False)]:
            k = int(np.argmin(np.abs(profile.ext_angles - target_deg)))
            tpl = profile.ext_templates[k]  # [level, re_norm, im_norm]
            ratio = np.exp(3.0 * tpl[:, 0])
            left = np.ones(28, dtype=float) * 0.05
            right = left * ratio
            mag = np.sqrt(left * right)
            bands = np.column_stack([left, right, tpl[:, 1] * mag, tpl[:, 2] * mag])
            lat = 0.72 * math.sin(math.radians(target_deg))
            res = profile.log_likelihood_72(bands, lateral=lat, purity=1.0, multi_source=False)
            self.assertIsNotNone(res)
            assert res is not None
            _, meta = res
            self.assertGreater(meta["best_angle"], 0.0)
            if expected_front:
                self.assertLess(abs(meta["best_angle"]), 90.0)
            else:
                self.assertGreater(abs(meta["best_angle"]), 90.0)

    def test_channel_bias_compensation(self) -> None:
        bands = np.ones((28, 4), dtype=float)
        bands[:, 1] = 10.0 ** (1.5 / 10.0)
        bands[:, 2] = np.sqrt(bands[:, 0] * bands[:, 1])
        bands[:, 3] = 0.0
        f_comp = features(bands, side=1, channel_bias_db=1.5)
        self.assertLess(abs(float(f_comp[:, 0].mean())), 1e-9)


class TestKinematicsPulseAndFusion(unittest.TestCase):
    def test_ring_buffer_interpolation_and_gap_reset(self) -> None:
        ring = RingHeadingSyncBuffer(max_gap_ms=200.0)
        ring.push(1000.0, 10.0, epoch_id=0)
        ring.push(1100.0, 20.0, epoch_id=0)
        q = ring.query(1050.0)
        self.assertIsNotNone(q)
        assert q is not None
        self.assertAlmostEqual(q[0], 15.0, places=4)

        # Gap > 200 ms increments internal epoch_id and rejects cross-gap interpolation
        ring.push(1400.0, 30.0, epoch_id=0)
        self.assertIsNone(ring.query(1250.0))

    def test_conflict_arbitration_blocks_fallback(self) -> None:
        """When pulse bearing and kinematic hemisphere conflict, output must remain unknown."""
        cfg = load_config()
        mgr = MultiSourceSpatialLocalizer(cfg)
        ring = RingHeadingSyncBuffer()
        # Establish a strong 'front' kinematic hold for track 1 (+35 deg)
        for idx, yaw in enumerate([0.0, 4.0, 8.0, 12.0]):
            ts = 1000.0 + idx * 70.0
            ring.push(ts, yaw, epoch_id=0)
            tr = [{"track_id": 1, "cue_kind": 0, "u_lat": 0.72 * math.sin(math.radians(35.0 - yaw)), "rms": 0.10, "strength": 0.8}]
            mgr.update_tracks(ts, tr, ring, yaw)
        # Force pulse solver to return a conflicting rear angle (+145 deg) while u_lat stays consistent with +35 deg
        assert mgr.pulse is not None
        mgr.pulse.update = lambda *a, **kw: (145.0, 0.80)  # type: ignore[method-assign]
        ring.push(1280.0, 12.0, epoch_id=0)
        tr_now = [{"track_id": 1, "cue_kind": 0, "u_lat": 0.72 * math.sin(math.radians(35.0 - 12.0)), "rms": 0.10, "strength": 0.8}]
        res = mgr.update_tracks(1280.0, tr_now, ring, 12.0)
        self.assertEqual(res[0]["fb_label"], "unknown")
        self.assertEqual(res[0]["fb_code"], 0)

    def test_repeated_pulse_turn_disambiguation(self) -> None:
        pulse = RepeatedPulse(min_turn=8.0)

        def make_harmonic_track(pan_deg: float) -> dict:
            pan = math.tan(math.radians(pan_deg))
            l_amp = 1.0 - pan
            r_amp = 1.0 + pan
            bands = np.zeros((28, 4), dtype=float)
            for idx, weight in [(10, 0.25), (20, 0.30), (21, 0.12), (0, 0.20)]:
                el = (l_amp ** 2) * weight
                er = (r_amp ** 2) * weight
                bands[idx] = [el, er, math.sqrt(el * er), 0.0]
            split = np.stack([bands * 0.5, bands * 0.5], axis=0)
            return {
                "track_id": 7,
                "u_lat": float(np.clip(pan, -1.0, 1.0)),
                "rms": 0.08,
                "bands": bands,
                "split": split,
                "analysis_rate": 48000,
            }

        # World beacon at +150° (rear-right): relative angle at yaw=0 is +150° (pan=+30°),
        # at yaw=+12° (turned right) relative angle is +138° (pan=+42° -> wait: 180-138 = +42°!)
        # Let's use world=+155°: yaw=0 -> rel=155° (180-155=+25°); yaw=+10° -> rel=145° (180-145=+35°)
        t1 = make_harmonic_track(25.0)
        pulse.update([t1], 1000.0, yaw=0.0, epoch=0, allowed=True)
        pulse.update([t1], 1040.0, yaw=0.0, epoch=0, allowed=True)

        t2 = make_harmonic_track(35.0)
        pulse.update([t2], 1800.0, yaw=10.0, epoch=0, allowed=True)
        est = pulse.update([t2], 1840.0, yaw=10.0, epoch=0, allowed=True)
        self.assertIsNotNone(est)
        assert est is not None
        self.assertGreater(est[0], 130.0)  # Resolved in rear-right hemisphere!

    def test_wav_end_to_end_and_cli_selftest(self) -> None:
        report = run_selftest()
        self.assertTrue(report["ok"])

        sr = 48000
        t = np.arange(sr // 2) / float(sr)
        sig = 0.2 * np.sin(2.0 * np.pi * 1800.0 * t)
        pcm = np.stack([0.2 * sig, 1.0 * sig], axis=1)
        pcm_i16 = np.clip(pcm * 32767.0, -32768, 32767).astype(np.int16)

        with tempfile.TemporaryDirectory() as tmp:
            wav_p = Path(tmp) / "sample.wav"
            with wave.open(str(wav_p), "wb") as w:
                w.setnchannels(2)
                w.setsampwidth(2)
                w.setframerate(sr)
                w.writeframes(pcm_i16.tobytes())
            summary = StereoSpatialAnalyzer.analyze_wav(
                wav_p,
                headings=[(0.0, 0.0), (500.0, 15.0)],
                frame_ms=40.0,
            )
            self.assertEqual(summary["sample_rate"], sr)
            self.assertGreater(summary["total_frames"], 8)
            self.assertEqual(wrap_deg(190.0), -170.0)


if __name__ == "__main__":
    unittest.main()
