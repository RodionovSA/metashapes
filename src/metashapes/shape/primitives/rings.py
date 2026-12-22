# metashapes/shape/primitives/rings.py
# This module defines ring-like primitives: an ellipse or rectangle with one
# elliptical or rectangular hole.

from __future__ import annotations

import math
from typing import Callable

import torch

from metashapes.shape.base import Shape
from metashapes.shape.registry import register_shape
from metashapes.shape.utils import _to_local_coords, register
from sdflib.quads import RectangleSDF
from sdflib.rings import (
    EllipseFrameSDF,
    FrameSDF,
    RectRingSDF,
    RingSDF,
    _ellipse_distance,
    ellipse_hole_wall,
    rect_hole_wall,
)

__all__ = [
    "Ring",
    "RectRing",
    "Frame",
    "EllipseFrame",
]


class _HoledShape(Shape):
    """Common part of the ring-like shapes.

    The hole shares the outline's center and angle and lies strictly inside
    it. A rectangular outline has ``outer_corner_radius``, a rectangular hole
    has ``inner_corner_radius``.
    """
    _rect_outer: bool
    _rect_hole: bool

    def _setup(self, center, outer_size, inner_size, angle, **radii) -> None:
        register(self, "center", center)
        register(self, "outer_size", outer_size)
        register(self, "inner_size", inner_size)
        register(self, "angle", angle)
        for name, value in radii.items():
            register(self, name, value)

        if torch.any(self.outer_size <= 0):
            raise ValueError("outer_size components must be positive")
        if torch.any(self.inner_size <= 0):
            raise ValueError("inner_size components must be positive")
        for name in radii:
            if torch.any(getattr(self, name) < 0):
                raise ValueError(f"{name} must be non-negative")
        if torch.any(self.inner_size >= self.outer_size):
            raise ValueError("inner_size must be smaller than outer_size")
        if self._rect_hole and self._wall() <= 0:
            raise ValueError("the corners of the hole must lie inside the outer shape")

    def _outer_distance(self, half: torch.Tensor, scale: torch.Tensor) -> Callable:
        """Signed distance to the outline, in units of ``scale``."""
        if not self._rect_outer:
            return _ellipse_distance(half[0], half[1])
        r = self.outer_corner_radius.detach().to(half) / scale
        return RectangleSDF(half[0], half[1], torch.minimum(r, half.min()))

    def _wall(self) -> float:
        """Thinnest wall, from the parameters as they are; <= 0 if the hole
        touches or crosses the outline."""
        outer = self.outer_size.detach().to("cpu", torch.float64)
        inner = self.inner_size.detach().to(outer)
        scale = outer.max()     # work at unit scale: sdflib has absolute epsilons
        dist = self._outer_distance(0.5 * outer / scale, scale)
        h = 0.5 * inner / scale
        if self._rect_hole:
            r = torch.minimum(self.inner_corner_radius.detach().to(outer) / scale, h.min())
            wall = rect_hole_wall(dist, h[0], h[1], r)
        else:
            wall = ellipse_hole_wall(dist, h[0], h[1])
        return (wall * scale).item()

    @torch.no_grad()
    def _project(self) -> None:
        """Snap sizes and corner radii back into their valid ranges in place,
        shrinking the hole if it no longer fits inside the outline."""
        self.outer_size.clamp_(min=self._MIN_SIZE)
        self.inner_size.clamp_(min=0.5 * self._MIN_SIZE)
        self.inner_size.copy_(torch.minimum(
            self.inner_size, self.outer_size * self._MAX_RADIUS_FRACTION))
        if self._rect_outer:
            self.outer_corner_radius.clamp_(min=0.0, max=0.5 * self.outer_size.min())
        if not self._rect_hole:
            return      # an elliptical hole fits whenever its axes do
        self.inner_corner_radius.clamp_(min=0.0, max=0.5 * self.inner_size.min())

        # The corners can still stick out of a rounded outline. As a function
        # of the hole's scale t, -wall is convex, so the chord between t = 0
        # and t = 1 gives a t that is guaranteed to fit.
        scale = self.outer_size.max()
        half = 0.5 * self.outer_size / scale
        h = 0.5 * self.inner_size / scale
        r = self.inner_corner_radius / scale
        wall = rect_hole_wall(self._outer_distance(half, scale), h[0], h[1], r)
        wall0 = half.min()
        margin = (1.0 - self._MAX_RADIUS_FRACTION) * wall0
        excess = (wall0 - wall).clamp_min(margin)       # > 0 whenever wall <= 0
        t = torch.where(wall <= 0, (wall0 - margin) / excess, torch.ones_like(wall))
        self.inner_size.mul_(t)
        self.inner_corner_radius.mul_(t)

    def _local_sdf(self) -> Callable:
        raise NotImplementedError

    def sdf(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        self._project()
        x_local, y_local = _to_local_coords(x, y, self.center[0], self.center[1], self.angle)
        return self._local_sdf()(x_local, y_local)

    def bounds(self) -> tuple[tuple[float, float], tuple[float, float]]:
        self._project()
        cx, cy = self.center.detach().tolist()
        w, h = self.outer_size.detach().tolist()
        theta = math.radians(self.angle.detach().item())
        c, s = abs(math.cos(theta)), abs(math.sin(theta))
        if self._rect_outer:
            hw, hh = 0.5 * (c * w + s * h), 0.5 * (s * w + c * h)
        else:
            hw, hh = 0.5 * math.hypot(c * w, s * h), 0.5 * math.hypot(s * w, c * h)
        return (cx - hw, cy - hh), (cx + hw, cy + hh)

    @property
    def min_feature_size(self) -> float:
        """The thinnest wall or the narrowest hole dimension, whichever is smaller."""
        self._project()
        return min(self._wall(), self.inner_size.detach().min().item())


@register_shape("Ring")
class Ring(_HoledShape):
    """
    Ellipse with an elliptical hole.

    Parameters:
        center: (cx, cy), shared by the outline and the hole
        outer_size: full axes (a, b) of the outer ellipse
        inner_size: full axes (a, b) of the hole; each smaller than the outer one
        angle: counter-clockwise rotation angle in degrees
    """
    _rect_outer, _rect_hole = False, False

    def __init__(self,
                 center: torch.Tensor,
                 outer_size: torch.Tensor,
                 inner_size: torch.Tensor,
                 angle: torch.Tensor = 0.0):
        super().__init__()
        self._setup(center, outer_size, inner_size, angle)

    def _local_sdf(self) -> Callable:
        a, b = 0.5 * self.outer_size
        ha, hb = 0.5 * self.inner_size
        return RingSDF(a, b, ha, hb)


@register_shape("RectRing")
class RectRing(_HoledShape):
    """
    Rectangle with an elliptical hole.

    Parameters:
        center: (cx, cy), shared by the outline and the hole
        outer_size: (width, height) of the rectangle
        inner_size: full axes (a, b) of the hole; each smaller than the outer size
        angle: counter-clockwise rotation angle in degrees
        outer_corner_radius: corner radius of the rectangle
    """
    _rect_outer, _rect_hole = True, False

    def __init__(self,
                 center: torch.Tensor,
                 outer_size: torch.Tensor,
                 inner_size: torch.Tensor,
                 angle: torch.Tensor = 0.0,
                 outer_corner_radius: torch.Tensor = 0.0):
        super().__init__()
        self._setup(center, outer_size, inner_size, angle,
                    outer_corner_radius=outer_corner_radius)

    def _local_sdf(self) -> Callable:
        hx, hy = 0.5 * self.outer_size
        ha, hb = 0.5 * self.inner_size
        return RectRingSDF(hx, hy, self.outer_corner_radius, ha, hb)


@register_shape("Frame")
class Frame(_HoledShape):
    """
    Rectangle with a rectangular hole.

    Parameters:
        center: (cx, cy), shared by the outline and the hole
        outer_size: (width, height) of the outer rectangle
        inner_size: (width, height) of the hole; it must fit inside the outline,
            rounded corners included
        angle: counter-clockwise rotation angle in degrees
        outer_corner_radius: corner radius of the outer rectangle
        inner_corner_radius: corner radius of the hole
    """
    _rect_outer, _rect_hole = True, True

    def __init__(self,
                 center: torch.Tensor,
                 outer_size: torch.Tensor,
                 inner_size: torch.Tensor,
                 angle: torch.Tensor = 0.0,
                 outer_corner_radius: torch.Tensor = 0.0,
                 inner_corner_radius: torch.Tensor = 0.0):
        super().__init__()
        self._setup(center, outer_size, inner_size, angle,
                    outer_corner_radius=outer_corner_radius,
                    inner_corner_radius=inner_corner_radius)

    def _local_sdf(self) -> Callable:
        hx, hy = 0.5 * self.outer_size
        ihx, ihy = 0.5 * self.inner_size
        return FrameSDF(hx, hy, self.outer_corner_radius, ihx, ihy, self.inner_corner_radius)


@register_shape("EllipseFrame")
class EllipseFrame(_HoledShape):
    """
    Ellipse with a rectangular hole.

    Parameters:
        center: (cx, cy), shared by the outline and the hole
        outer_size: full axes (a, b) of the ellipse
        inner_size: (width, height) of the hole; its corners must lie inside
            the ellipse
        angle: counter-clockwise rotation angle in degrees
        inner_corner_radius: corner radius of the hole
    """
    _rect_outer, _rect_hole = False, True

    def __init__(self,
                 center: torch.Tensor,
                 outer_size: torch.Tensor,
                 inner_size: torch.Tensor,
                 angle: torch.Tensor = 0.0,
                 inner_corner_radius: torch.Tensor = 0.0):
        super().__init__()
        self._setup(center, outer_size, inner_size, angle,
                    inner_corner_radius=inner_corner_radius)

    def _local_sdf(self) -> Callable:
        a, b = 0.5 * self.outer_size
        ihx, ihy = 0.5 * self.inner_size
        return EllipseFrameSDF(a, b, ihx, ihy, self.inner_corner_radius)
