"""Seeded board geometry in world coordinates and environment-side validation."""

from dataclasses import asdict, dataclass
import hashlib

import numpy as np

MODES = ("flat", "ramp", "sinusoidal", "bending", "gap", "bending-gap")
# Fabric scene dimensions expressed in the UR5e base frame.
TOP = 0.0
SEAM = 0.50
X_BOUNDS = (0.0, 1.0)
Y_BOUNDS = (-0.70, 0.70)
GRID_SPACING = 0.0025
MAX_BENDING = 0.005
MAX_SLOPE = 0.20
SEAM_BLEND = 0.10
THICKNESS = 0.030


@dataclass(frozen=True)
class Wave:
    amplitude: float
    wavelength: float
    direction: float
    phase: float


@dataclass(frozen=True)
class Board:
    x_bounds: tuple[float, float]
    step: float
    waves: tuple[Wave, ...]
    ramp: float
    friction: float
    seam_blend: float = 0.0

    def height(self, x, y):
        z = TOP + self.step + self.ramp * (x - SEAM)
        if self.seam_blend:
            blend = np.clip(np.abs(x - self.seam_edge) / self.seam_blend, 0, 1)
            envelope = blend**2 * (3 - 2*blend)
        else:
            envelope = 1.0
        for wave in self.waves:
            distance = (x - SEAM) * np.cos(wave.direction) + y * np.sin(wave.direction)
            z = z + envelope * wave.amplitude * np.sin(2 * np.pi * distance / wave.wavelength + wave.phase)
        return z

    @property
    def seam_edge(self):
        return min(self.x_bounds, key=lambda x: abs(x - SEAM))

    def mesh(self):
        x = grid(self.x_bounds)
        y = grid(Y_BOUNDS)
        xx, yy = np.meshgrid(x, y, indexing="ij")
        top = np.column_stack((xx.ravel(), yy.ravel(), self.height(xx, yy).ravel()))
        bottom = top.copy()
        bottom[:, 2] -= THICKNESS
        ids = np.arange(len(top)).reshape(xx.shape)
        a, b, c, d = (part.ravel() for part in
                      (ids[:-1, :-1], ids[1:, :-1], ids[1:, 1:], ids[:-1, 1:]))
        faces = np.concatenate((np.column_stack((a, b, c)), np.column_stack((a, c, d))))
        perimeter = np.concatenate((ids[:-1, 0], ids[-1, :-1], ids[:0:-1, -1], ids[0, :0:-1]))
        nxt = np.roll(perimeter, -1)
        n = len(top)
        sides = np.concatenate((np.column_stack((perimeter, perimeter+n, nxt+n)),
                                np.column_stack((perimeter, nxt+n, nxt))))
        return (np.concatenate((top, bottom)).astype("<f4"),
                np.concatenate((faces, faces[:, ::-1]+n, sides)).astype("<i4"))


def grid(bounds):
    return np.linspace(*bounds, int(np.ceil((bounds[1] - bounds[0]) / GRID_SPACING)) + 1)


@dataclass(frozen=True)
class Surface:
    seed: int
    mode: str
    gap: float
    step: float
    stiffness: float
    damping: float
    boards: tuple[Board, Board]

    def metadata(self, meshes):
        return asdict(self) | {
            "grid_max_spacing_m": GRID_SPACING, "thickness_m": THICKNESS,
            "max_bending_m": MAX_BENDING, "max_slope": MAX_SLOPE,
            "nominal_z_m": TOP, "y_bounds_m": Y_BOUNDS, "seam_x_m": SEAM,
            "angle_units": "radians",
            "mesh_sha256": [hashlib.sha256(vertices.tobytes() + triangles.tobytes()).hexdigest()
                            for vertices, triangles in meshes],
        }


def random_waves(rng):
    count = int(rng.integers(1, 4))
    weights = rng.dirichlet(np.ones(count))
    amplitudes = weights * rng.uniform(0, MAX_BENDING)
    wavelengths = rng.uniform(0.1, 0.5, count)
    # Triangle inequality bounds the height and gradient over the entire panel.
    slope_bound = np.sum(amplitudes * (2*np.pi / wavelengths + 1.5 / SEAM_BLEND))
    if slope_bound > MAX_SLOPE:
        amplitudes *= MAX_SLOPE / slope_bound
    return tuple(Wave(*map(float, params)) for params in zip(
        amplitudes, wavelengths, rng.uniform(0, 2*np.pi, count), rng.uniform(0, 2*np.pi, count)
    ))


def generate(mode, seed, stiffness=18000.0, damping=120.0):
    if mode not in MODES or not np.isfinite([stiffness, damping]).all() or stiffness <= 0 or damping < 0:
        raise ValueError("Expected a known mode, positive stiffness and nonnegative damping")
    rng = np.random.default_rng(seed)
    use_gap = mode in ("gap", "bending-gap")
    gap = float(rng.uniform(0, 0.005)) if use_gap else 0.0
    step = float(rng.uniform(-0.003, 0.003)) if use_gap else 0.0
    boards = []
    for side, bounds in enumerate(((X_BOUNDS[0], SEAM-gap/2), (SEAM+gap/2, X_BOUNDS[1]))):
        waves = ()
        if mode in ("bending", "bending-gap"):
            waves = random_waves(rng)
        elif mode == "sinusoidal":
            waves = (Wave(0.003, 0.22, 0.0, 0.0),)
        boards.append(Board(bounds, (-0.5 if side == 0 else 0.5)*step, waves,
                            0.025 if mode == "ramp" else 0.0, float(rng.uniform(0.2, 0.6)),
                            SEAM_BLEND if mode in ("bending", "bending-gap") else 0.0))
    return Surface(seed, mode, gap, step, stiffness, damping, tuple(boards))
