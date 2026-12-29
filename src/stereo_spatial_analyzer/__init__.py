"""stereo-spatial-analyzer: Multi-source stereo/binaural spatial audio localization library."""
from __future__ import annotations

from .binaural import (
    BANDS,
    GRID_72_DEG,
    BinauralProfile,
    BroadbandCheck,
    ConsecutiveMatches,
    FilteredCheck,
    features,
    load_profile,
    validate_bands,
)
from .circular_tracker import WorldCircularTracker
from .config import DEFAULT_CONFIG_PATH, DEFAULT_PROFILE_PATH, load_config, wrap_deg
from .dsp import (
    CUE_IMPULSIVE,
    CUE_SUSTAINED,
    CUE_TRANSIENT,
    AudioFrameFeatures,
    MultiBandAudioAnalyzer,
    StftDuetDecomposer,
    extract_28band_cross_spectrum,
)
from .fusion import MultiSourceSpatialLocalizer, StereoSpatialAnalyzer
from .kinematics import KinematicFrontBackSolver, RingHeadingSyncBuffer, SingleSourceBearing
from .pulse_bearing import RepeatedPulse

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "BANDS",
    "GRID_72_DEG",
    "CUE_TRANSIENT",
    "CUE_SUSTAINED",
    "CUE_IMPULSIVE",
    "DEFAULT_CONFIG_PATH",
    "DEFAULT_PROFILE_PATH",
    "load_config",
    "wrap_deg",
    "AudioFrameFeatures",
    "MultiBandAudioAnalyzer",
    "StftDuetDecomposer",
    "extract_28band_cross_spectrum",
    "BinauralProfile",
    "ConsecutiveMatches",
    "BroadbandCheck",
    "FilteredCheck",
    "features",
    "load_profile",
    "validate_bands",
    "RepeatedPulse",
    "RingHeadingSyncBuffer",
    "KinematicFrontBackSolver",
    "SingleSourceBearing",
    "WorldCircularTracker",
    "MultiSourceSpatialLocalizer",
    "StereoSpatialAnalyzer",
]
