# metashapes/geometry.py
# Tolerant size / gap comparisons and the periodic image search, shared by the
# generators and the analyzers so that both always reach the same verdict.

from __future__ import annotations

import math
from typing import Iterator

import torch
from shapely.affinity import translate
from shapely.geometry.base import BaseGeometry

from metashapes.lattice.basis import Lattice
from metashapes.shape.base import Shape

# Parameters are float32 by default, so a size or gap meant to equal a limit
# can miss it by a few float32 roundings. That error grows with the size of
# the shapes and their distance from the origin, not with the limit.
_SIZE_TOL = 2e-6
_POSITION_TOL = 2e-7

Infinite = tuple[bool, bool]
_FINITE: Infinite = (False, False)


# --- comparisons -----------------------------------------------------------
def infinite_axes(shape: Shape) -> Infinite:
    """Whether the shape is unbounded along x and along y."""
    (x0, y0), (x1, y1) = shape.bounds()
    return math.isinf(x0) or math.isinf(x1), math.isinf(y0) or math.isinf(y1)


def _extent(bounds, infinite: Infinite) -> float:
    """Longest finite side of a flat (x0, y0, x1, y1) box."""
    return max((bounds[k + 2] - bounds[k] for k in (0, 1) if not infinite[k]), default=0.0)


def _position(bounds, infinite: Infinite) -> float:
    """Largest finite coordinate magnitude of a flat box."""
    return max((max(abs(bounds[k]), abs(bounds[k + 2])) for k in (0, 1) if not infinite[k]),
               default=0.0)


def feature_too_small(shape: Shape, limit: float) -> bool:
    """True if the shape reports a feature size below ``limit``."""
    fs = shape.min_feature_size
    if fs is None or fs >= limit:
        return False
    (x0, y0), (x1, y1) = shape.bounds()
    return fs < limit - _SIZE_TOL * _extent((x0, y0, x1, y1), infinite_axes(shape))


def bbox_too_small(geom: BaseGeometry, limit: float, infinite: Infinite = _FINITE) -> bool:
    """True if a side of the geometry's bounding box is below ``limit``."""
    b = geom.bounds
    tol = _SIZE_TOL * _extent(b, infinite) + _POSITION_TOL * _position(b, infinite)
    return min(b[2] - b[0], b[3] - b[1]) < limit - tol


def too_close(a: BaseGeometry, b: BaseGeometry, min_gap: float,
              a_inf: Infinite = _FINITE, b_inf: Infinite = _FINITE) -> bool:
    """True if two geometries violate ``min_gap``. ``min_gap=0`` allows
    touching but not overlapping.

    ``a_inf`` / ``b_inf`` name the axes along which the geometries stand in
    for infinite shapes; those extents don't count towards the tolerance.
    """
    distance = a.distance(b)
    if min_gap > 0 and distance >= min_gap:
        return False
    boxes = ((a.bounds, a_inf), (b.bounds, b_inf))
    tol = (_SIZE_TOL * max(_extent(*box) for box in boxes)
           + _POSITION_TOL * max(_position(*box) for box in boxes))
    if min_gap > tol:
        return distance < min_gap - tol
    # The limit is within the tolerance: only a real overlap counts.
    if distance > 0 or a.touches(b):
        return False
    return a.buffer(-tol).intersects(b)


# --- periodic images -------------------------------------------------------
class PeriodicIndex:
    """Shapes placed so far, with gap queries over all lattice images."""

    def __init__(self, lattice: Lattice):
        A = lattice.matrix.detach().to(torch.float64).cpu()
        self._A = A.tolist()
        self._inv = torch.linalg.inv(A).tolist()
        # Range of lattice offsets searched along an axis on which a shape is
        # infinite: any position there is equivalent, so one period is enough.
        self._period = [abs(row[0]) + abs(row[1]) for row in self._A]
        self._placed: list[tuple[BaseGeometry, Infinite]] = []

    def insert(self, geom: BaseGeometry, infinite: Infinite) -> None:
        self._placed.append((geom, infinite))

    def conflicts(self, geom: BaseGeometry, infinite: Infinite, min_gap: float) -> bool:
        """True if ``geom`` is closer than ``min_gap`` to one of its own
        images, or to a placed shape or any image of one."""
        for ox, oy in self._self_offsets(geom, infinite, min_gap):
            if too_close(geom, translate(geom, ox, oy), min_gap, infinite, infinite):
                return True
        for other, other_inf in self._placed:
            for ox, oy in self._offsets(geom, other, infinite, other_inf, min_gap):
                if too_close(geom, translate(other, ox, oy), min_gap, infinite, other_inf):
                    return True
        return False

    def nearest(self, geom: BaseGeometry, infinite: Infinite) -> float:
        """Distance from ``geom`` to its nearest own image, placed shape or
        image of one; ``inf`` if there is none."""
        best = math.inf
        # Any one image bounds the distance; the search then only has to
        # cover the images whose bbox comes at least that close.
        (a1x, a2x), (a1y, a2y) = self._A
        own = [math.hypot(ox, oy) for ox, oy in ((a1x, a1y), (a2x, a2y))
               if not self._is_identity(ox, oy, infinite)]
        if own:
            best = min(own)
            best = min((geom.distance(translate(geom, ox, oy))
                        for ox, oy in self._self_offsets(geom, infinite, best)), default=best)
        for other, other_inf in self._placed:
            best = min(best, geom.distance(other))
            best = min((geom.distance(translate(other, ox, oy))
                        for ox, oy in self._offsets(geom, other, infinite, other_inf, best)),
                       default=best)
        return best

    def _is_identity(self, ox: float, oy: float, infinite: Infinite) -> bool:
        """Does this offset map the shape onto itself? Besides the zero
        offset, that is any shift along an axis on which it is infinite."""
        return all(inf or abs(o) < 1e-6 * p
                   for o, inf, p in zip((ox, oy), infinite, self._period))

    def _self_offsets(self, geom, infinite, pad) -> Iterator[tuple[float, float]]:
        for ox, oy in self._offsets(geom, geom, infinite, infinite, pad):
            if not self._is_identity(ox, oy, infinite):
                yield ox, oy

    def _offsets(self, a: BaseGeometry, b: BaseGeometry, a_inf, b_inf,
                 pad: float) -> Iterator[tuple[float, float]]:
        """Lattice offsets that bring ``b``'s bbox within ``pad`` of ``a``'s."""
        ab, bb = a.bounds, b.bounds
        box = []
        for k in (0, 1):
            if a_inf[k] or b_inf[k]:
                box.append((-self._period[k], self._period[k]))
            else:
                tol = pad + 1e-9 * self._period[k]
                box.append((ab[k] - bb[k + 2] - tol, ab[k + 2] - bb[k] + tol))
        (x0, x1), (y0, y1) = box
        ranges = []
        for p, q in self._inv:
            f = [p * x + q * y for x in (x0, x1) for y in (y0, y1)]
            ranges.append(range(math.floor(min(f)), math.ceil(max(f)) + 1))
        (a1x, a2x), (a1y, a2y) = self._A
        for i in ranges[0]:
            for j in ranges[1]:
                ox, oy = i * a1x + j * a2x, i * a1y + j * a2y
                if x0 <= ox <= x1 and y0 <= oy <= y1:
                    yield ox, oy
