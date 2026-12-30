# metashapes/generators/samplers/rings.py
# This module defines samplers for ring-like shapes

from __future__ import annotations

from metashapes.geometry import feature_too_small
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
from metashapes.shape.primitives import EllipseFrame, Frame, RectRing, Ring

# Sampled hole size relative to the outer size, per axis: keeps default draws
# (no min_feature_size) from having a vanishing hole or wall.
_HOLE_FRACTION = (0.05, 0.95)


class _HoledSampler(ShapeSampler):
    """Draws the outer size, then a hole that fits in it. Draws whose hole
    doesn't fit, or whose wall or hole is below ``min_feature_size``, are
    redrawn."""

    def sample(self, rng, lattice: Lattice, config) -> Shape:
        min_feature = config.min_feature_size or 0.0
        # two walls and the hole must fit across the shape
        min_size = max(config.min_shape_size or 0.1, 3.0 * min_feature)

        fixed = get_all_fixed_param(config, self.shape_class)
        ranges = get_all_param_range(config, self.shape_class)

        x0, y0, x1, y1 = lattice_inner_bounds(lattice)
        iw, ih = x1 - x0, y1 - y0

        for _ in range(config.max_tries_per_shape):
            outer = resolve_pair_param(
                rng,
                fixed_value=fixed["outer_size"],
                user_range=ranges["outer_size"],
                default_x_range=intersect_ranges((min_size, iw)),
                default_y_range=intersect_ranges((min_size, ih)),
            )
            inner = self._sample_hole(rng, outer, min_feature,
                                      fixed["inner_size"], ranges["inner_size"])
            if inner is None:
                continue    # user range doesn't fit this draw

            params = {
                "outer_size": outer,
                "inner_size": inner,
                "angle": resolve_param(
                    rng,
                    fixed_value=fixed["angle"],
                    user_range=ranges["angle"],
                    default_range=(0.0, 360.0),
                ),
            }
            for name, size in (("outer_corner_radius", outer), ("inner_corner_radius", inner)):
                if name in fixed:
                    params[name] = resolve_radius(
                        rng,
                        fixed_value=fixed[name],
                        user_range=ranges[name],
                        default_range=(0.0, min(size) / 2.0),
                    )
            if any(v is None for v in params.values()):
                continue

            try:
                shape = self.shape_class(center=(0.0, 0.0), **params)
            except ValueError:
                continue    # the hole sticks out of the outer shape
            if feature_too_small(shape, min_feature):
                continue

            dx, dy = shape.bounds()[1]
            if dx > iw / 2 or dy > ih / 2:
                continue

            center = sample_center_in_bounds(
                rng,
                fixed_center=fixed["center"],
                center_range=ranges["center"],
                x_bounds=(x0 + dx, x1 - dx),
                y_bounds=(y0 + dy, y1 - dy),
            )
            return self.shape_class(center=center, **params)

        raise RuntimeError(f"{self.shape_class.__name__.lower()}_too_large_for_canvas")

    @staticmethod
    def _sample_hole(rng, outer, min_feature, fixed_value, user_range):
        if fixed_value is not None:
            return fixed_value
        if user_range is None or not isinstance(user_range[0], (list, tuple)):
            user_range = (user_range, user_range)       # same range for both axes
        lo, hi = _HOLE_FRACTION
        inner = [
            resolve_radius(
                rng,
                fixed_value=None,
                user_range=r,
                default_range=(max(min_feature, lo * s), min(s - 2.0 * min_feature, hi * s)),
            )
            for s, r in zip(outer, user_range)
        ]
        return None if None in inner else tuple(inner)


@register_shape_sampler
class RingSampler(_HoledSampler):
    shape_class = Ring


@register_shape_sampler
class RectRingSampler(_HoledSampler):
    shape_class = RectRing


@register_shape_sampler
class FrameSampler(_HoledSampler):
    shape_class = Frame


@register_shape_sampler
class EllipseFrameSampler(_HoledSampler):
    shape_class = EllipseFrame
