# metashapes/generators/samplers/junctions.py
# This module defines samplers for junction shapes (Cross, TShape, LShape)

from __future__ import annotations

import numpy as np

from metashapes.lattice.basis import Lattice
from metashapes.generators.registry import register_shape_sampler
from metashapes.generators.samplers.base import ShapeSampler
from metashapes.generators.samplers.utils import (
    get_all_fixed_param,
    get_all_param_range,
    intersect_ranges,
    lattice_inner_bounds,
    resolve_pair_param,
    resolve_param,
    resolve_radius,
    sample_center_in_bounds,
)
from metashapes.shape.base import Shape
from metashapes.shape.primitives import Cross, LShape, TShape


class _JunctionSampler(ShapeSampler):
    """``length`` is drawn as one number (equal arms) or as a pair.

    A range ``(lo, hi)`` gives equal arms, a pair of ranges
    ``((lo, hi), (lo, hi))`` separate ones; without a range
    ``equal_by_default`` decides.
    """
    equal_by_default = True

    def _notch(self, lx: float, ly: float, width: float) -> float:
        """Room for one outer plus one inner corner radius."""
        raise NotImplementedError

    def _angle_range(self, lx: float, ly: float) -> tuple[float, float]:
        return (0.0, 360.0)

    def _width(self, rng, shorter, min_size, min_feature, fixed_value, user_range):
        return resolve_param(
            rng,
            fixed_value=fixed_value,
            user_range=user_range,
            default_range=intersect_ranges((min_feature, shorter), (min_size, shorter)),
        )

    def _length(self, rng, iw, ih, lo, fixed_value, user_range):
        if fixed_value is not None:
            return fixed_value
        equal = self.equal_by_default if user_range is None \
            else not isinstance(user_range[0], (list, tuple))
        if equal:
            return resolve_param(rng, fixed_value=None, user_range=user_range,
                                 default_range=intersect_ranges((lo, min(iw, ih))))
        return resolve_pair_param(rng, fixed_value=None, user_range=user_range,
                                  default_x_range=intersect_ranges((lo, iw)),
                                  default_y_range=intersect_ranges((lo, ih)))

    def sample(self, rng, lattice: Lattice, config) -> Shape:
        min_size = config.min_shape_size or 0.1
        min_feature = config.min_feature_size or 0.0

        fixed = get_all_fixed_param(config, self.shape_class)
        ranges = get_all_param_range(config, self.shape_class)

        x0, y0, x1, y1 = lattice_inner_bounds(lattice)
        iw, ih = x1 - x0, y1 - y0

        for _ in range(config.max_tries_per_shape):
            length = self._length(rng, iw, ih, max(min_size, min_feature),
                                  fixed['length'], ranges['length'])
            lx, ly = np.broadcast_to(np.asarray(length, dtype=float), (2,)).tolist()
            shorter = min(lx, ly)

            width = self._width(rng, shorter, min_size, min_feature,
                                fixed['width'], ranges['width'])
            if width is None or width >= shorter:
                continue

            angle = resolve_param(
                rng,
                fixed_value=fixed['angle'],
                user_range=ranges['angle'],
                default_range=self._angle_range(lx, ly),
            )

            # outer_corner_radius must be < width / 2
            max_ocr = width / 2.0 - 1e-6
            if max_ocr <= 0:
                continue
            outer_corner_radius = resolve_radius(
                rng,
                fixed_value=fixed['outer_corner_radius'],
                user_range=ranges['outer_corner_radius'],
                default_range=(0.0, max_ocr),
            )
            if outer_corner_radius is None:
                continue    # user range doesn't fit this draw

            # both radii share the edges next to a concave corner
            max_icr = self._notch(lx, ly, width) - outer_corner_radius
            if max_icr < 0:
                continue
            inner_corner_radius = resolve_radius(
                rng,
                fixed_value=fixed['inner_corner_radius'],
                user_range=ranges['inner_corner_radius'],
                default_range=(0.0, max_icr),
            )
            if inner_corner_radius is None:
                continue    # user range doesn't fit this draw

            hx, hy = lx / 2.0, ly / 2.0
            theta = np.deg2rad(angle)
            dx = abs(hx * np.cos(theta)) + abs(hy * np.sin(theta))
            dy = abs(hx * np.sin(theta)) + abs(hy * np.cos(theta))

            if dx > iw / 2 or dy > ih / 2:
                continue

            center = sample_center_in_bounds(
                rng,
                fixed_center=fixed['center'],
                center_range=ranges['center'],
                x_bounds=(x0 + dx, x1 - dx),
                y_bounds=(y0 + dy, y1 - dy),
            )

            try:
                return self.shape_class(
                    center=center,
                    length=length,
                    width=width,
                    angle=angle,
                    outer_corner_radius=outer_corner_radius,
                    inner_corner_radius=inner_corner_radius,
                )
            except ValueError:
                continue    # a radius doesn't fit (fixed, or rounded to float32)

        raise RuntimeError(f"{self.shape_class.__name__.lower()}_too_large_for_canvas")


@register_shape_sampler
class CrossSampler(_JunctionSampler):
    shape_class = Cross

    def _notch(self, lx, ly, width):
        return min(lx, ly) / 2.0 - width / 2.0

    def _angle_range(self, lx, ly):
        # equal arms repeat every 90 degrees, unequal ones every 180
        return (0.0, 90.0) if lx == ly else (0.0, 180.0)


@register_shape_sampler
class TShapeSampler(_JunctionSampler):
    shape_class = TShape

    def _notch(self, lx, ly, width):
        return min(lx / 2.0 - width / 2.0, ly - width)


@register_shape_sampler
class LShapeSampler(_JunctionSampler):
    shape_class = LShape
    equal_by_default = False

    def _notch(self, lx, ly, width):
        return min(lx, ly) - width

    def _width(self, rng, shorter, min_size, min_feature, fixed_value, user_range):
        # neither hair-thin arms nor a vanishing notch
        return resolve_radius(
            rng,
            fixed_value=fixed_value,
            user_range=user_range,
            default_range=(max(min_feature, 0.05 * shorter), 0.95 * shorter),
        )
