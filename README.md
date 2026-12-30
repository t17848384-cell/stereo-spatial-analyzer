# stereo-spatial-analyzer

[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE) [![Language](https://img.shields.io/badge/language-Python-3776AB)](https://github.com/t17848384-cell/stereo-spatial-analyzer) [![Last commit](https://img.shields.io/github/last-commit/t17848384-cell/stereo-spatial-analyzer)](https://github.com/t17848384-cell/stereo-spatial-analyzer/commits) [![Website](https://img.shields.io/badge/website-yizhiqianxingzhe.me-38d6f5)](https://yizhiqianxingzhe.me)

![Illustration of a time offset between the left and right channels.](docs/stereo.svg)

[Try a front/back comparison](https://yizhiqianxingzhe.me/#notes) · [Browse the examples](examples/) · [Read the tests](tests/test_spatial_analyzer.py)

**中文简介**　用 NumPy 分离双声道里重叠的声音，结合双耳线索和听者转向，跟踪各个声源的方位。

A lightweight, pure-NumPy Python library for **multi-source stereo/binaural spatial audio decomposition and 360° azimuth localization**.

`stereo-spatial-analyzer` resolves both lateral panning and front/back cone-of-confusion ambiguity from 2-channel audio streams by combining **STFT-DUET time-frequency source separation**, **28-band HRTF cross-spectral & CASA glimpse likelihood matching**, **listener-rotation spherical kinematics**, and **72-azimuth circular Bayesian posterior tracking**.

---

## Key Capabilities

- **STFT-DUET Multi-Source Decomposition (`dsp.py`)**: 512-point Hann STFT histogram clustering with 4-quadrant adaptive noise floor, opposite-hemisphere weak-source retention, anti-phase diffuse sound suppression, and side-aware Wiener glimpse 28-band cross-spectrum extraction (up to 4 concurrent sources).
- **Multi-Band ILD + Sub-Sample GCC-PHAT ITD (`dsp.py`)**: Separates mid/high-frequency directional cues from centered low-frequency masking and suppresses near-field high-energy centered bursts.
- **28-Band Binaural Cross-Spectral & CASA Glimpse Model (`binaural.py`)**:
  - Folded near/far-ear level and normalized interaural cross-phase feature extraction with static inter-channel gain bias compensation.
  - Unbiased coherence-weighted 33-template ($10^\circ\text{–}170^\circ$) matching paired with a **zero-IPD null-hypothesis gate** that strictly rejects non-HRTF pure amplitude-panned stereo signals.
  - **CASA Robust Glimpse Fallback**: Bounded-Gaussian inlier kernel in unit-phase + soft-ILD space for resolving front/back hemisphere even when $30\%\text{–}50\%$ of frequency bands experience multi-source overlap or low-pass acoustic occlusion.
  - Small-angle frontal (`shallow`) and near-rear pinna-phase (`rear_shallow`) estimators.
- **Repeating Harmonic Beacon Solver (`pulse_bearing.py`)**: Cross-band harmonic phase corroboration and two-branch listener-turn disambiguation for periodic tonal cues.
- **Listener-Rotation Spherical Kinematics (`kinematics.py`)**: Zero-copy timestamp-interpolating orientation buffer (`RingHeadingSyncBuffer`) and 180-azimuth spherical solver fitting
  $$u_{\text{lat}}(t) \approx \gamma \sin\!\big(\alpha - \psi_{\text{cw}}(t) + \omega t\big)$$
  across natural listener head/sensor rotations $\psi_{\text{cw}}(t)$.
- **World-Frame Circular Bayesian Tracker (`circular_tracker.py`, `fusion.py`)**: Maintains 72-bin ($5^\circ$) circular posteriors in world coordinates with FFT Gaussian diffusion, surviving short-term track-ID transitions and arbitrating sensor conflicts.

---

## Architecture

```mermaid
flowchart LR
    A["2-Ch Stereo PCM"] --> B["MultiBandAudioAnalyzer\n(ILD + GCC-PHAT ITD)"]
    A --> C["StftDuetDecomposer\n(Up to 4 Masked 28-Band Spectra)"]
    D["Listener Yaw ψ(t)"] --> E["RingHeadingSyncBuffer"]
    C --> F["BinauralProfile & CASA Glimpse\n(72-Bin Log-Likelihood)"]
    C --> G["RepeatedPulse\n(Harmonic Beacon)"]
    C --> H["KinematicFrontBackSolver\n(Spherical Turn Fit)"]
    E --> G
    E --> H
    E --> I["WorldCircularTracker\n(72-Bin Circular Bayesian Posterior)"]
    F --> I
    G --> I
    H --> I
    B --> J["MultiSourceSpatialLocalizer\n(360° Azimuth, Hemisphere & Spread)"]
    I --> J
```

---

## Installation

Requires Python 3.10+ and `numpy>=1.24`:

```bash
git clone https://github.com/t17848384-cell/stereo-spatial-analyzer.git
cd stereo-spatial-analyzer
pip install -e .
```

To run the test suite:

```bash
python -m unittest discover -s tests -v
# or verify via the built-in self-test CLI:
stereo-spatial-analyzer selftest
```

---

## Quickstart

### 1. End-to-End Streaming & WAV Analysis

```python
import numpy as np
from stereo_spatial_analyzer import StereoSpatialAnalyzer

sr = 48000
analyzer = StereoSpatialAnalyzer(sample_rate=sr)

# Stream 40 ms stereo blocks alongside clockwise-positive listener yaw (degrees)
t = np.arange(int(0.040 * sr)) / float(sr)
src_left = 0.15 * np.sin(2.0 * np.pi * 850.0 * t)
src_right = 0.15 * np.sin(2.0 * np.pi * 3200.0 * t)
stereo_block = np.stack([src_left + 0.18 * src_right, 0.18 * src_left + src_right], axis=1)

for step, yaw_cw in enumerate([0.0, 3.0, 6.0, 9.0, 12.0]):
    frame = analyzer.process_frame(
        ts_ms=step * 40.0,
        stereo_pcm=stereo_block,
        yaw_cw_deg=yaw_cw,
    )

print("Broadband features:", frame["broadband"])
print("Separated sources:", frame["sources"])
```

Offline WAV file analysis with optional timestamped listener headings:

```bash
stereo-spatial-analyzer analyze path/to/recording.wav --summary-only
```

### 2. Multi-Source 360° Kinematic & Bayesian Fusion

```python
import math
from stereo_spatial_analyzer import (
    MultiSourceSpatialLocalizer,
    RingHeadingSyncBuffer,
    load_config,
)

cfg = load_config()
ring = RingHeadingSyncBuffer()
localizer = MultiSourceSpatialLocalizer(cfg)

# Concurrent Front-Left (-35°) and Back-Right (+145°) sources during a 12° clockwise listener turn
for idx, yaw_cw in enumerate([0.0, 4.0, 8.0, 12.0]):
    ts_ms = 1000.0 + idx * 80.0
    ring.push(ts_ms, yaw_cw, epoch_id=0)
    tracks = [
        {
            "track_id": 1, "cue_kind": 0,
            "u_lat": 0.75 * math.sin(math.radians(-35.0 - yaw_cw)),
            "strength": 0.85, "rms": 0.12,
            "t0": 0.6, "t1": -0.4, "t2": 0.5, "t3": -0.5,
        },
        {
            "track_id": 2, "cue_kind": 0,
            "u_lat": 0.75 * math.sin(math.radians(145.0 - yaw_cw)),
            "strength": 0.80, "rms": 0.11,
            "t0": -0.5, "t1": 0.6, "t2": -0.4, "t3": 0.5,
        },
    ]
    estimates = localizer.update_tracks(ts_ms, tracks, ring, yaw_now_cw=yaw_cw)

for est in estimates:
    print(
        f"Track {est['track_id']}: hemisphere={est['fb_label']}, "
        f"rel_azimuth={est['alpha_rel_deg']:.1f}°, spread=±{est['spread_deg']:.1f}°"
    )
```

---

## Package Structure

| Module | Description |
| :--- | :--- |
| `stereo_spatial_analyzer.dsp` | `MultiBandAudioAnalyzer`, `StftDuetDecomposer`, and `extract_28band_cross_spectrum` |
| `stereo_spatial_analyzer.binaural` | `BinauralProfile`, zero-IPD null-hypothesis gate, CASA glimpse 72-bin likelihood, `shallow` / `rear_shallow` |
| `stereo_spatial_analyzer.pulse_bearing` | `RepeatedPulse` harmonic beacon solver |
| `stereo_spatial_analyzer.kinematics` | `RingHeadingSyncBuffer`, `KinematicFrontBackSolver`, and `SingleSourceBearing` |
| `stereo_spatial_analyzer.circular_tracker` | `WorldCircularTracker` 72-bin circular Bayesian world-coordinate filter |
| `stereo_spatial_analyzer.fusion` | `MultiSourceSpatialLocalizer` and end-to-end `StereoSpatialAnalyzer` |
| `stereo_spatial_analyzer.cli` | CLI entry point (`selftest` and `analyze`) |

---

## License

Released under the [MIT License](LICENSE).
