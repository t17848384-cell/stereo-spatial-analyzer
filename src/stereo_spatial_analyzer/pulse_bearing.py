"""Azimuth estimation for a repeating, amplitude-panned harmonic beacon.

Uses only the 28-band stereo cross-spectrum, its timestamp, and the listener yaw
orientation. Without listener rotation, front and rear inverse-pan branches remain
ambiguous and are withheld until disambiguated by a measured turn.
"""
from __future__ import annotations

from collections import deque
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .binaural import validate_bands
from .config import wrap_deg as wrap


def measure(bands: Any, tail: bool = False, rate: int = 48000) -> Optional[Tuple[bool, float]]:
    """Return ``(is_harmonic_attack, signed_pan_angle_deg)`` or ``None``."""
    b = validate_bands(bands)
    if b is None:
        return None
    power = b[:, 0] + b[:, 1]
    total = float(power.sum())
    if total <= 1e-9:
        return None
    # Fixed 375 Hz bands: require both ~4 kHz and ~8 kHz harmonic components
    # (accounting for Hann window leakage into adjacent band 21) to reject single tones.
    lo, hi, rim = power[10], power[20], power[21]
    attack = (
        lo > 0.06 * total
        and hi > 0.08 * total
        and 0.20 * hi < rim < hi
        and 0.40 * hi < lo < 1.95 * hi
        and lo + hi + rim > 0.31 * total
    )
    shifted = rate in (44100, 96000)
    if shifted:
        lower, upper = (0.03, 0.32) if rate == 44100 else (1.05, 2.45)
        attack = (
            lo > 0.06 * total
            and hi > 0.08 * total
            and lower * hi < rim < upper * hi
            and 0.32 * (hi + rim) < lo < 1.35 * (hi + rim)
            and lo + hi + rim > 0.31 * total
            and power[19] + power[22] < 0.12 * (hi + rim)
        )
    if not attack and power[0] < (0.37 if tail else 0.55) * total:
        return None

    def read(k: int) -> Optional[float]:
        l, r, re, im = b[k]
        left, right = math.sqrt(l), math.sqrt(r)
        pan = (right - left) / max(1e-12, right + left)
        rail = 0.72 if tail and not attack and power[0] > 0.50 * total else 0.89
        if abs(pan) < rail and (re < 0.82 * left * right or abs(im) > 0.32 * left * right):
            return None
        return math.degrees(math.atan(pan))

    u = read(20 if attack else 0)
    if u is None:
        return None
    if attack:
        v = read(10)
        if v is None or abs(u - v) > 3.0:
            return None
        if shifted:
            edge = read(21)
            if edge is None or abs(edge - u) > 3.0:
                return None
            u = float((hi * u + rim * edge) / (hi + rim))
        u = (u + v) * 0.5
    return bool(attack), float(u)


def supported_bass(bands: Any, u: float) -> bool:
    """Require corroboration from a second adjacent low-frequency band."""
    b = np.asarray(bands, dtype=float)
    power = b[:, 0] + b[:, 1]
    total = float(power.sum())
    if power[:3].sum() < 0.935 * total or power[1] < 0.025 * total or power[2] < 0.003 * total:
        return False
    l, r, real, imag = b[1]
    a, c = math.sqrt(l), math.sqrt(r)
    other = math.degrees(math.atan((c - a) / (c + a)))
    if other * u <= 0:
        return False
    if abs(u) >= 38 and abs(other) >= 26:
        return True
    return bool(abs(other - u) < 4.5 and real > 0.65 * a * c and abs(imag) < 0.40 * a * c)


def corroborated(track: Dict[str, Any], u: float, attack: bool) -> bool:
    """Verify two disjoint analysis window subsets against the full packet."""
    parts = track.get("split")
    if parts is None or np.shape(parts) != (2, 28, 4):
        return False
    rate = int(track.get("analysis_rate", 48000))
    a, b = (measure(part, True, rate) for part in parts)
    if a is None or b is None or b[0] != attack:
        return False
    if a[0] and not attack:
        return False
    pans = [a[1], b[1], u]
    if any(value * u <= 0 for value in pans) or max(pans) - min(pans) > 3.0:
        return False
    energy = np.sum(np.asarray(parts)[:, :, :2], axis=(1, 2))
    return bool(min(energy) >= 0.04 * max(energy))


def low_cluster(track: Dict[str, Any], u: float, from_center: bool) -> bool:
    """Check whether dominant low-frequency energy forms a coherent pan cluster."""
    b = np.asarray(track["bands"])
    p = b[:, :2].sum(axis=1)
    if p[0] < 0.6 * p.sum() or p[1] < 0.02 * p.sum():
        return False
    left, right = np.sqrt(b[1, :2])
    neighbor = math.degrees(math.atan((right - left) / (right + left)))
    if neighbor * u <= 0:
        return False
    if from_center and abs(u) < 15 and abs(neighbor - u) < 4:
        return bool(
            p[:3].sum() > 0.83 * p.sum()
            and b[1, 2] > 0.60 * left * right
            and b[0, 2] > 0.94 * math.sqrt(b[0, 0] * b[0, 1])
        )
    return bool(p[:3].sum() > 0.94 * p.sum() and (abs(neighbor - u) < 8 or (abs(u) > 39 and abs(neighbor) >= 15)))


def fading_pan(track: Dict[str, Any]) -> Optional[float]:
    """Confirm a recently locked source's decaying harmonics under low-band masking."""
    b = validate_bands(track.get("bands"))
    if b is None:
        return None
    power = b[:, :2].sum(axis=1)
    total = float(power.sum())
    band_idx = [0, 10, 20, 21]
    if (
        total <= 1e-9
        or power[0] < 0.06 * total
        or power[band_idx].min() < 0.0005 * total
        or power[band_idx[1:]].sum() < 0.008 * total
    ):
        return None
    left, right = np.sqrt(b[band_idx, :2]).T
    pan = np.degrees(np.arctan2(right - left, right + left))
    high = pan[1:]
    if np.any(pan * track["u_lat"] <= 0) or np.ptp(high) > 4.5:
        return None
    u = float(np.median(high))
    if abs(u) >= 39 and abs(track["u_lat"]) >= 0.85 and abs(pan[0]) >= 30:
        return u
    cross = left[1:] * right[1:]
    if (
        abs(u - pan[0]) < 4
        and (cross > 0).all()
        and np.all(b[band_idx[1:], 2] > 0.70 * cross)
        and np.all(np.abs(b[band_idx[1:], 3]) < 0.25 * cross)
    ):
        return u
    return None


def occluded_bass_tail(track: Dict[str, Any]) -> Optional[float]:
    """Confirm an already-locked source's reverberant or low-pass occluded bass decay."""
    b = validate_bands(track.get("bands"))
    if b is None:
        return None
    power = b[:, 0] + b[:, 1]
    total = float(power.sum())
    if total <= 1e-9 or power[0] < 0.55 * total:
        return None
    l, r, re, im = b[0]
    left, right = math.sqrt(l), math.sqrt(r)
    pan = (right - left) / max(1e-12, right + left)
    if pan * track["u_lat"] <= 0:
        return None
    if abs(track["u_lat"]) >= 0.90 and abs(pan) >= 0.62:
        return math.degrees(math.atan(pan))
    if abs(pan) >= 0.35 and re >= 0.50 * left * right and abs(im) <= 0.35 * left * right:
        return math.degrees(math.atan(pan))
    return None


def consistent_low_tail(track: Dict[str, Any], expected: float) -> bool:
    """Confirm an existing world bearing across disjoint low-frequency decay windows."""
    parts = track.get("split")
    if (
        parts is None
        or np.shape(parts) != (2, 28, 4)
        or abs(expected) < 12
        or expected * track["u_lat"] <= 0
    ):
        return False
    if abs(expected) >= 40 and abs(track["u_lat"]) < 0.90:
        return False
    b = np.asarray(parts, dtype=float)
    if not np.isfinite(b).all() or (b[:, :, :2] < 0).any():
        return False
    power = b[:, :, :2].sum(axis=2)
    total = power.sum(axis=1)
    if total.min() <= 0.05 * total.max():
        return False
    if (power[:, :3].sum(axis=1) < 0.94 * total).any() or (power[:, :2].min(axis=1) < 0.045 * total).any():
        return False
    l, r = np.sqrt(b[:, :2, :2]).transpose(2, 0, 1)
    pan = np.degrees(np.arctan2(r - l, r + l))
    if (pan * expected <= 0).any() or np.ptp(pan) > 6:
        return False
    if abs(expected) >= 40 and np.min(np.abs(pan)) >= 36:
        return True
    return bool(np.max(np.abs(pan - expected)) < 5 and (b[:, :2, 2] > 0.68 * l * r).all())


class RepeatedPulse:
    """World-frame bearing solver for repeating harmonic pulses under listener yaw changes."""

    def __init__(self, min_turn: float = 8.0) -> None:
        self.min_turn = max(8.0, float(min_turn))
        self.clear()

    def clear(self) -> None:
        self.epoch: Any = None
        self.last_ts = self.attack_ms = self.anchor_ms = -1e12
        self.owner: Any = None
        self.world: Optional[float] = None
        self.cached: Optional[Tuple[float, float]] = None
        self.pending: Any = None
        self.history: deque = deque(maxlen=12)
        self.paused = False
        self.last_yaw: Optional[float] = None
        self.lock_ts = -1e12
        self.interruption: Any = None
        self.crossing: Any = None
        self.bass_pair: Any = None
        self.last_linear: Any = None
        self.last_tid: Any = None
        self.short_seed: Any = None
        self.short_fix: Any = None
        self.first_split = False

    def pause(self, ts: float, contaminated: bool) -> None:
        if contaminated or self.world is None or not 0 <= ts - self.lock_ts <= 280:
            self.clear()
            return
        self.paused = True
        self.pending = self.cached = None
        self.bass_pair = None
        self.short_seed = self.short_fix = None
        self.first_split = False

    def _short_turn(self, ts: float, tid: int, yaw: float, u: float, verified: bool) -> None:
        previous = self.short_seed
        self.short_seed = self.short_fix = None
        if not verified or self.min_turn > 8 or self.world is not None or abs(u) >= 42:
            return
        self.short_seed = (ts, yaw, u)
        if previous is None:
            return
        t0, y0, u0 = previous
        dt, dy = ts - t0, float(wrap(yaw - y0))
        if not 250 <= dt <= 1150 or not 5.5 <= abs(dy) < self.min_turn or abs(dy) > 0.016 * dt or u * u0 <= 0:
            return
        df, dr = dy + u - u0, dy - u + u0
        if min(abs(df), abs(dr)) > 1.6 or max(abs(df), abs(dr)) < 10.5:
            return
        world = float(wrap(yaw + u - 0.5 * df if abs(df) < abs(dr) else yaw + 180 - u - 0.5 * dr))
        self.short_fix = (ts, tid, world)

    def _local(self, track: Dict[str, Any], ts: float, yaw: float, u: float) -> Optional[Tuple[float, float]]:
        if not self.short_fix or self.paused:
            return None
        t0, owner, world = self.short_fix
        if not 0 <= ts - t0 <= 500 or track["track_id"] != owner or self.owner != owner:
            self.short_fix = None
            return None
        angle = float(wrap(world - yaw))
        pan = math.copysign(min(45.0, abs(angle), 180 - abs(angle)), angle)
        if angle * u <= 0 or abs(pan - u) > 3.5 or abs(abs(angle) - 90) < 34:
            return None
        self.cached = (angle, 0.55)
        return self.cached

    def _clipped(self, ts: float, yaw: float, u: float) -> None:
        if self.world is not None or len(self.history) < 2:
            return
        t0, y0, f0, r0 = self.history[-2]
        t1, y1, f1, r1 = self.history[-1]
        span = abs(float(wrap(yaw - y0)))
        if (
            not self.min_turn <= span <= 0.016 * (ts - t0)
            or not 150 <= t1 - t0 <= 1250
            or not 150 <= ts - t1 <= 1250
            or abs(float(wrap(y1 - y0))) < 4
        ):
            return
        candidates = []
        for a, b in ((f0, f1), (r0, r1)):
            if abs(float(wrap(b - a))) > 4:
                continue
            world = float(wrap(a + 0.5 * float(wrap(b - a))))
            rel = float(wrap(world - yaw))
            if rel * u > 0 and 44 <= abs(rel) <= 136:
                candidates.append(world)
        if len(candidates) == 1:
            self.world, self.anchor_ms = candidates[0], t1
            self.history.clear()

    def _observe(self, ts: float, yaw: float, u: float) -> None:
        gap, crossing = self.interruption, self.crossing
        self.interruption = self.crossing = None
        if abs(u) >= 43:
            self._clipped(ts, yaw, u)
            return
        front, rear = float(wrap(yaw + u)), float(wrap(yaw + 180 - u))
        if gap is not None:
            t, previous_id, previous_world, previous_yaw = gap
            if (
                0 < ts - t <= 260
                and self.pending[1] == previous_id
                and abs(float(wrap(yaw - previous_yaw))) <= 7
                and abs(u) < 42
            ):
                compatible = [v for v in (front, rear) if abs(float(wrap(v - previous_world))) <= 4.5]
                if len(compatible) == 1:
                    self.world, self.anchor_ms = compatible[0], ts
        if crossing is not None:
            t0, y0, u0 = crossing
            if ts - t0 <= 2700 and u0 * u < 0 and abs(u) <= 22:
                self.history.append((t0, y0, float(wrap(y0 + u0)), float(wrap(y0 + 180 - u0))))
            elif ts - t0 <= 2700 and u0 * u >= 0 and abs(u) <= 11 and self.pending[1] == 0:
                self.crossing = crossing
        self.last_linear = (ts, yaw, u)
        if self.world is not None:
            err = min((float(wrap(front - self.world)), float(wrap(rear - self.world))), key=abs)
            returning = ts - self.anchor_ms > 3000
            if abs(err) <= (9.0 if returning else 6.0):
                self.world = float(wrap(self.world + (0.9 if returning else 0.45) * err))
                self.anchor_ms = ts
                return
            self.world = None
            self.history.clear()
        for t0, y0, f0, r0 in reversed(self.history):
            if ts - t0 > 2800 or ts - t0 < 150:
                continue
            if not self.min_turn <= abs(float(wrap(yaw - y0))) <= 0.016 * (ts - t0):
                continue
            df, dr = float(wrap(front - f0)), float(wrap(rear - r0))
            if min(abs(df), abs(dr)) > 4.5 or abs(abs(df) - abs(dr)) < 10:
                continue
            self.world = float(wrap(front - 0.5 * df if abs(df) < abs(dr) else rear - 0.5 * dr))
            self.anchor_ms = ts
            self.history.clear()
            return
        self.history.append((ts, yaw, front, rear))

    def refine(self, track: Dict[str, Any], ts: float, angle: float) -> Optional[float]:
        if self.paused or ts != self.last_ts or track["track_id"] != self.last_tid:
            return None
        recent = 0 <= ts - self.attack_ms <= 1000
        current = recent and self.owner == track["track_id"]
        obs = measure(track.get("bands"), rate=int(track.get("analysis_rate", 48000)))
        if not obs:
            return None
        attack, u = obs
        if abs(u) > 39 or u * angle <= 0 or u * track["u_lat"] <= 0:
            return None
        direct = u if abs(angle) < 90 else float(wrap(180 - u))
        delta = float(wrap(direct - angle))
        if not current:
            if (
                not (attack or recent)
                or not 6 <= abs(u) <= 36
                or not 6 <= abs(delta) <= 25
                or abs(abs(angle) - 90) < 25
            ):
                return None
            if not corroborated(track, u, attack):
                extra = fading_pan(track)
                if extra is None or abs(extra - u) > 3.0:
                    return None
        elif abs(delta) > 22:
            return None
        return float(wrap(angle + (0.92 if attack else 0.8) * delta))

    def _center(self, ts: float, yaw: float, bands: Any) -> None:
        self.cached = self.bass_pair = None
        if ts <= self.last_ts:
            return
        self.last_ts, self.last_tid = ts, 0
        self.short_fix = None
        prev, self.pending = self.pending, None
        if self.paused or self.interruption or self.owner not in (None, 0) or bands is None:
            return
        if isinstance(bands, dict):
            obs = measure(bands.get("bands"), rate=int(bands.get("analysis_rate", 48000)))
        else:
            obs = measure(bands)
        if not obs or not obs[0] or abs(obs[1]) > 11:
            return
        u = obs[1]
        self.pending = (ts, 0, u)
        if not prev or prev[1] != 0 or ts - prev[0] > 100 or abs(prev[2] - u) > 3:
            return
        if ts - self.attack_ms > 145:
            self._observe(ts, yaw, u)
        self.attack_ms, self.owner = ts, 0

    def update(
        self,
        tracks: List[Dict[str, Any]],
        ts: float,
        yaw: float,
        epoch: int,
        allowed: bool,
        center_probe: Any = None,
    ) -> Optional[Tuple[float, float]]:
        live = [t for t in tracks if t["track_id"] > 0 and t.get("rms", 0.0) > 0.0]
        if not allowed:
            self.clear()
            return None
        if ts < self.last_ts:
            return None
        if len(live) > 1:
            gap = None
            if (
                self.epoch == epoch
                and self.world is not None
                and not self.paused
                and len(live) == 2
                and any(t["track_id"] == self.owner for t in live)
                and 0 < ts - self.attack_ms < 850
                and ts - self.anchor_ms <= 8200
            ):
                gap = (ts, self.owner, self.world, yaw)
            elif self.interruption and self.epoch == epoch and ts == self.interruption[0]:
                gap = self.interruption
            self.clear()
            self.epoch, self.interruption = epoch, gap
            return None
        if (
            self.epoch != epoch
            or (self.owner is not None and ts - self.attack_ms > 1300)
            or (self.world is not None and ts - self.anchor_ms > 8200)
        ):
            crossing = None
            if (
                epoch == self.epoch
                and not self.paused
                and self.world is not None
                and self.last_linear
                and 0 < ts - self.last_linear[0] <= 2700
                and abs(self.last_linear[2]) <= 22
                and min(abs(float(wrap(yaw - self.world))), abs(float(wrap(yaw - self.world - 180)))) < 13
            ):
                crossing = self.last_linear
            self.clear()
            self.epoch, self.crossing = epoch, crossing
        if self.paused and (
            ts - self.lock_ts > 380 or self.last_yaw is None or abs(float(wrap(yaw - self.last_yaw))) > 7
        ):
            self.clear()
            self.epoch = epoch
        if not self.paused and ts > self.lock_ts:
            self.last_yaw, self.lock_ts = yaw, ts
        if not live:
            self._center(ts, yaw, center_probe)
            return None
        if live[0]["rms"] < 0.0026:
            self.pending = self.cached = self.bass_pair = None
            return None
        track = live[0]
        tid = int(track["track_id"])
        if ts <= self.last_ts:
            return self.cached if ts == self.last_ts and tid == self.last_tid else None
        self.last_ts, self.last_tid, self.cached = ts, tid, None
        tail = not self.paused and self.world is not None and ts - self.attack_ms <= 1000
        previous_bass, self.bass_pair = self.bass_pair, None
        local = (
            self.short_fix is not None
            and not self.paused
            and self.owner == tid
            and ts - self.short_fix[0] <= 500
        )
        observation = measure(track.get("bands"), tail or local, int(track.get("analysis_rate", 48000)))
        if observation is None and (tail or local) and self.owner == tid and ts - self.attack_ms <= 400:
            fading = fading_pan(track)
            if fading is not None:
                observation = (False, fading)
        if observation is None and tail and self.owner == tid and ts - self.attack_ms <= 650:
            occluded = occluded_bass_tail(track)
            if occluded is not None:
                observation = (False, occluded)
        if (
            tail
            and self.owner not in (None, 0)
            and tid != self.owner
            and (observation is None or not observation[0])
            and ts - self.attack_ms <= 850
            and self.world is not None
        ):
            angle = float(wrap(self.world - yaw))
            expected = math.copysign(min(45.0, abs(angle), 180 - abs(angle)), angle)
            if abs(abs(angle) - 90) >= 7 and consistent_low_tail(track, expected):
                self.pending = None
                self.cached = (angle, 0.50)
                return self.cached
        if observation is None:
            self.pending = None
            return None
        attack, u = observation
        if u * track["u_lat"] <= 0:
            self.pending = None
            return None
        if attack:
            prev = self.pending
            self.pending = (ts, tid, u)
            paired = prev and prev[1] == tid and ts - prev[0] <= 100 and abs(u - prev[2]) <= 4
            if not paired:
                self.first_split = corroborated(track, u, True)
                if self.world is None and self.first_split:
                    return self._local(track, ts, yaw, u)
                if not tail or (tid != self.owner and not self.first_split):
                    return None
                return self._project(track, yaw, u, True, provisional=True)
            if ts - self.attack_ms > 145:
                self._observe(ts, yaw, u)
                self._short_turn(ts, tid, yaw, u, self.first_split and abs(u - prev[2]) <= 1.5)
            self.attack_ms, self.owner = ts, tid
            self.paused = False
            self.last_yaw, self.lock_ts = yaw, ts
        else:
            self.pending = None
            if not tail:
                if self.world is None:
                    return self._local(track, ts, yaw, u)
                return None
            if tid != self.owner:
                strong = supported_bass(track["bands"], u)
                if strong:
                    self.bass_pair = (ts, tid, u)
                paired = (
                    strong
                    and previous_bass
                    and previous_bass[1] == tid
                    and ts - previous_bass[0] <= 85
                    and abs(u - previous_bass[2]) <= 4
                )
                if not paired and not ((strong or low_cluster(track, u, self.owner == 0)) and corroborated(track, u, False)):
                    return None
        if self.world is None:
            return self._local(track, ts, yaw, u)
        return self._project(track, yaw, u, attack)

    def _project(
        self,
        track: Dict[str, Any],
        yaw: float,
        u: float,
        attack: bool,
        provisional: bool = False,
    ) -> Optional[Tuple[float, float]]:
        if self.world is None:
            return None
        angle = float(wrap(self.world - yaw))
        if angle * u <= 0 or abs(abs(angle) - 90) < 7:
            return None
        predicted = math.copysign(min(45.0, abs(angle), 180 - abs(angle)), angle)
        tolerance = 7.5 if not attack and abs(predicted) >= 42 and abs(track["u_lat"]) >= 0.85 else 5.0
        if (
            not attack
            and self.owner == track["track_id"]
            and abs(predicted) >= 43
            and abs(track["u_lat"]) >= 0.92
        ):
            tolerance = 14.0
        if abs(predicted - u) > (4.0 if provisional else 6.0 if attack else tolerance):
            if attack and not provisional:
                self.world = None
                self.history.clear()
            return None
        if abs(u) < 42 and (attack or abs(u) < 35) and (abs(angle) < 45 or abs(angle) > 135):
            direct = u if abs(angle) < 90 else float(wrap(180 - u))
            angle = float(wrap(angle + 0.65 * float(wrap(direct - angle))))
        self.cached = (angle, 0.64 if provisional else 0.78 if attack else 0.61)
        return self.cached
