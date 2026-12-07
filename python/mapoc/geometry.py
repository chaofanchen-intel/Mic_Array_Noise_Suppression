"""Array geometry and DoA conventions.

Coordinate frame (fixed for the whole project, report §9):
  origin = array centroid, +x = array broadside / "front", +y = left, +z = up.
  azimuth  = atan2(y, x) in degrees, counter-clockwise from +x, range (-180, 180]
  elevation = angle above the x-y plane in degrees, range [-90, 90]

Arrays are described by ``configs/arrays/<id>.yaml``::

    id: smard_uca_sub6
    source: SMARD config 1011, channels ...
    channel_ids: [0, 1, 2, 3, 4, 5]      # ids in the original release
    mic_xyz_m: [[x, y, z], ...]          # same order as channel_ids
    ambiguity: none | front_back | cone   # what the geometry can resolve (linear arrays: cone)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

C_SOUND = 343.0


@dataclass
class ArrayGeometry:
    id: str
    mic_xyz_m: np.ndarray                 # [M, 3]
    channel_ids: list[int] = field(default_factory=list)
    ambiguity: str = "none"
    source: str = ""

    @property
    def num_mics(self) -> int:
        return self.mic_xyz_m.shape[0]

    @property
    def aperture_m(self) -> float:
        d = self.mic_xyz_m[:, None, :] - self.mic_xyz_m[None, :, :]
        return float(np.linalg.norm(d, axis=-1).max())

    @property
    def min_spacing_m(self) -> float:
        d = np.linalg.norm(self.mic_xyz_m[:, None, :] - self.mic_xyz_m[None, :, :], axis=-1)
        d[np.eye(self.num_mics, dtype=bool)] = np.inf
        return float(d.min())

    def spatial_alias_hz(self) -> float:
        """Frequency above which the smallest pair spacing aliases (d = lambda/2)."""
        return C_SOUND / (2 * self.min_spacing_m)

    def subset(self, idx: list[int], new_id: str) -> "ArrayGeometry":
        ch = [self.channel_ids[i] for i in idx] if self.channel_ids else list(idx)
        return ArrayGeometry(new_id, self.mic_xyz_m[idx].copy(), ch, self.ambiguity, f"{self.id}[{idx}]")

    @classmethod
    def load(cls, path: str | Path) -> "ArrayGeometry":
        d = yaml.safe_load(Path(path).read_text())
        xyz = np.asarray(d["mic_xyz_m"], dtype=float)
        return cls(d["id"], xyz, list(d.get("channel_ids", range(len(xyz)))),
                   d.get("ambiguity", "none"), d.get("source", ""))

    def to_yaml(self) -> str:
        return yaml.safe_dump({
            "id": self.id, "source": self.source, "channel_ids": list(map(int, self.channel_ids)),
            "mic_xyz_m": self.mic_xyz_m.round(6).tolist(), "ambiguity": self.ambiguity,
        }, sort_keys=False)


# ---- canonical geometries for the synthetic track -------------------------------------------

def uniform_circular(m: int, radius_m: float, id: str | None = None) -> ArrayGeometry:
    phi = 2 * np.pi * np.arange(m) / m
    xyz = np.stack([radius_m * np.cos(phi), radius_m * np.sin(phi), np.zeros(m)], 1)
    return ArrayGeometry(id or f"uca{m}_r{radius_m*100:.1f}cm", xyz, list(range(m)), "none", "synthetic")


def uniform_linear(m: int, spacing_m: float, id: str | None = None) -> ArrayGeometry:
    """ULA along the y axis (broadside = +x). Linear arrays only resolve a cone -> ambiguity='cone'."""
    y = (np.arange(m) - (m - 1) / 2) * spacing_m
    xyz = np.stack([np.zeros(m), y, np.zeros(m)], 1)
    return ArrayGeometry(id or f"ula{m}_d{spacing_m*100:.1f}cm", xyz, list(range(m)), "cone", "synthetic")


# ---- direction helpers ---------------------------------------------------------------------

def unit_vector(az_deg, el_deg=0.0) -> np.ndarray:
    az, el = np.deg2rad(az_deg), np.deg2rad(el_deg)
    return np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], -1)


def az_el(vec) -> tuple[np.ndarray, np.ndarray]:
    v = np.asarray(vec, dtype=float)
    v = v / np.linalg.norm(v, axis=-1, keepdims=True)
    return np.rad2deg(np.arctan2(v[..., 1], v[..., 0])), np.rad2deg(np.arcsin(np.clip(v[..., 2], -1, 1)))


def steering_vector(geom: ArrayGeometry, freqs_hz: np.ndarray, az_deg: float, el_deg: float = 0.0) -> np.ndarray:
    """Far-field steering vectors [F, M], phase referenced to the array origin."""
    u = unit_vector(az_deg, el_deg)
    tau = -(geom.mic_xyz_m @ u) / C_SOUND                       # arrival delay of each mic vs origin
    return np.exp(-2j * np.pi * np.outer(freqs_hz, tau))
