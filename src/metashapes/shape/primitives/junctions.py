# metashapes/shape/primitives/junctions.py
# This module defines shape primitives for junctions like crosses, T-shapes and L-shapes.

from __future__ import annotations

import math
from typing import Callable

import torch

from metashapes.shape.base import Shape
from metashapes.shape.registry import register_shape
from metashapes.shape.utils import _to_local_coords, register
from sdflib.junctions import CrossSDF, LShapeSDF, TShapeSDF

__all__ = [
    "Cross",
    "TShape",
    "LShape",
]


class _Junction(Shape):
    """Common part of the shapes made of a horizontal and a vertical arm of
    the same thickness.

    ``length`` is one number (equal arms, which stay equal when it is
    optimized) or a pair (horizontal, vertical). Either way it is the full
    size of the unrotated bounding box, which is centered at ``center``.
    """

    def _setup(self, center, length, width, angle,
               outer_corner_radius, inner_corner_radius) -> None:
        register(self, "center", center)
        register(self, "length", length)
        register(self, "width", width)
        register(self, "angle", angle)
        register(self, "outer_corner_radius", outer_corner_radius)
        register(self, "inner_corner_radius", inner_corner_radius)

        if self.length.shape not in ((), (2,)):
            raise ValueError("length must be one number or a (horizontal, vertical) pair")
        if torch.any(self.length <= 0):
            raise ValueError("length must be positive")
        if torch.any(self.width <= 0):
            raise ValueError("width must be positive")
        if torch.any(self.width > self.length):
            raise ValueError("width must be less than or equal to length")
        if torch.any(self.outer_corner_radius < 0):
            raise ValueError("outer_corner_radius must be non-negative")
        if torch.any(self.inner_corner_radius < 0):
            raise ValueError("inner_corner_radius must be non-negative")
        notch = self._notch()
        if torch.any(self.outer_corner_radius >= 0.5 * self.width) \
                or torch.any(self.outer_corner_radius > notch):
            raise ValueError("outer_corner_radius is too large")
        if torch.any(self.inner_corner_radius > notch - self.outer_corner_radius):
            raise ValueError("inner_corner_radius is too large")

    def _lengths(self) -> tuple[torch.Tensor, torch.Tensor]:
        """(horizontal, vertical) full lengths."""
        if self.length.ndim == 0:
            return self.length, self.length
        return self.length[0], self.length[1]

    def _notch(self) -> torch.Tensor:
        """Shortest straight edge next to a concave corner of the sharp
        shape: the room for one outer plus one inner corner radius."""
        raise NotImplementedError

    def _local_sdf(self) -> Callable:
        raise NotImplementedError

    @torch.no_grad()
    def _project(self) -> None:
        """Snap length/width/outer_corner_radius/inner_corner_radius back
        into their valid ranges in place."""
        self.length.clamp_(min=self._MIN_SIZE)
        self.width.clamp_(min=self._MIN_SIZE, max=self.length.min())
        notch = self._notch().clamp_min(0.0)
        self.outer_corner_radius.clamp_(
            min=0.0, max=torch.minimum(0.5 * self.width * self._MAX_RADIUS_FRACTION, notch))
        self.inner_corner_radius.clamp_(
            min=0.0, max=(notch - self.outer_corner_radius).clamp_min(0.0))

    def sdf(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        self._project()
        x_local, y_local = _to_local_coords(x, y, self.center[0], self.center[1], self.angle)
        return self._local_sdf()(x_local, y_local)

    def bounds(self) -> tuple[tuple[float, float], tuple[float, float]]:
        self._project()
        cx, cy = self.center.detach().tolist()
        w, h = (v.item() for v in self._lengths())
        theta = math.radians(self.angle.detach().item())
        c, s = abs(math.cos(theta)), abs(math.sin(theta))
        hw = 0.5 * (c * w + s * h)
        hh = 0.5 * (s * w + c * h)
        return (cx - hw, cy - hh), (cx + hw, cy + hh)

    @property
    def min_feature_size(self) -> float:
        self._project()
        return self.width.detach().item()


@register_shape("Cross")
class Cross(_Junction):
    """
    Symbolic cross.

    Parameters:
        center: (cx, cy)
        length: tip-to-tip length of the arms: one number, or (horizontal,
            vertical)
        width: thickness of both arms
        angle: counter-clockwise rotation angle in degrees
        outer_corner_radius: rounding radius for the 8 convex corners
        inner_corner_radius: rounding radius for the 4 concave corners
    """
    def __init__(self,
                 center: torch.Tensor,
                 length: torch.Tensor,
                 width: torch.Tensor,
                 angle: torch.Tensor = 0.0,
                 outer_corner_radius: torch.Tensor = 0.0,
                 inner_corner_radius: torch.Tensor = 0.0):
        super().__init__()
        self._setup(center, length, width, angle, outer_corner_radius, inner_corner_radius)

    def _notch(self) -> torch.Tensor:
        lx, ly = self._lengths()
        return 0.5 * (torch.minimum(lx, ly) - self.width)

    def _local_sdf(self) -> Callable:
        lx, ly = self._lengths()
        return CrossSDF(0.5 * lx, 0.5 * ly, 0.5 * self.width,
                        self.outer_corner_radius, self.inner_corner_radius)


@register_shape("TShape")
class TShape(_Junction):
    """
    Symbolic T-shape. Unrotated, the bar is at the top.

    Parameters:
        center: (cx, cy), center of the unrotated bounding box
        length: (bar length, total height), or one number for both
        width: thickness of the bar and the stem
        angle: counter-clockwise rotation angle in degrees
        outer_corner_radius: rounding radius for the convex corners
        inner_corner_radius: rounding radius for the 2 concave corners
    """
    def __init__(self,
                 center: torch.Tensor,
                 length: torch.Tensor,
                 width: torch.Tensor,
                 angle: torch.Tensor = 0.0,
                 outer_corner_radius: torch.Tensor = 0.0,
                 inner_corner_radius: torch.Tensor = 0.0):
        super().__init__()
        self._setup(center, length, width, angle, outer_corner_radius, inner_corner_radius)

    def _notch(self) -> torch.Tensor:
        lx, ly = self._lengths()
        return torch.minimum(0.5 * (lx - self.width), ly - self.width)

    def _local_sdf(self) -> Callable:
        lx, ly = self._lengths()
        return TShapeSDF(0.5 * lx, 0.5 * ly, 0.5 * self.width,
                         self.outer_corner_radius, self.inner_corner_radius)


@register_shape("LShape")
class LShape(_Junction):
    """
    Symbolic L-shape. Unrotated, the arms run along the bottom and the left
    side of the bounding box and the notch is at the top right.

    Parameters:
        center: (cx, cy), center of the unrotated bounding box. With thin
            arms this point lies in the notch, outside the material.
        length: full lengths of the arms, elbow included: one number, or
            (horizontal, vertical)
        width: thickness of both arms
        angle: counter-clockwise rotation angle in degrees
        outer_corner_radius: rounding radius for the 5 convex corners
        inner_corner_radius: rounding radius for the concave corner
    """
    def __init__(self,
                 center: torch.Tensor,
                 length: torch.Tensor,
                 width: torch.Tensor,
                 angle: torch.Tensor = 0.0,
                 outer_corner_radius: torch.Tensor = 0.0,
                 inner_corner_radius: torch.Tensor = 0.0):
        super().__init__()
        self._setup(center, length, width, angle, outer_corner_radius, inner_corner_radius)

    def _notch(self) -> torch.Tensor:
        lx, ly = self._lengths()
        return torch.minimum(lx, ly) - self.width

    def _local_sdf(self) -> Callable:
        lx, ly = self._lengths()
        return LShapeSDF(0.5 * lx, 0.5 * ly, 0.5 * self.width,
                         self.outer_corner_radius, self.inner_corner_radius)
