# sdflib/rings.py
# SDF functions for convex outlines with one concentric, aligned hole

import math
from typing import Callable

import torch

from .ovals import EllipseSDF, _ellipse_closest_point
from .quads import RectangleSDF


def _with_hole(outer: Callable, hole: Callable) -> Callable:
    """max(outer, -hole). Unlike a general difference this is as exact as its
    operands, because the hole lies strictly inside the outline and the two
    contours never meet."""
    def f(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return torch.maximum(outer(x, y), -hole(x, y))
    return f


def RingSDF(a, b, hole_a, hole_b) -> Callable:
    """Ellipse with an elliptical hole. All parameters are semi-axes."""
    return _with_hole(EllipseSDF(a, b), EllipseSDF(hole_a, hole_b))


def RectRingSDF(hx, hy, r, hole_a, hole_b) -> Callable:
    """Rectangle (half-sizes hx, hy, corner radius r) with an elliptical hole
    (semi-axes hole_a, hole_b)."""
    return _with_hole(RectangleSDF(hx, hy, r), EllipseSDF(hole_a, hole_b))


def FrameSDF(hx, hy, r, hole_hx, hole_hy, hole_r) -> Callable:
    """Rectangle with a rectangular hole: half-sizes and corner radius of each."""
    return _with_hole(RectangleSDF(hx, hy, r), RectangleSDF(hole_hx, hole_hy, hole_r))


def EllipseFrameSDF(a, b, hole_hx, hole_hy, hole_r) -> Callable:
    """Ellipse (semi-axes a, b) with a rectangular hole (half-sizes, corner radius)."""
    return _with_hole(EllipseSDF(a, b), RectangleSDF(hole_hx, hole_hy, hole_r))


# --- wall thickness ----------------------------------------------------
# Used for validation and min_feature_size, never inside a differentiated sdf().

def _ellipse_distance(a, b) -> Callable:
    """EllipseSDF without the sqrt(... + eps) gradient guard, which biases
    small distances by up to sqrt(eps)."""
    def f(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        px, py = torch.abs(x), torch.abs(y)
        rx, ry = _ellipse_closest_point(px, py, a, b)
        return torch.sign((px / a) ** 2 + (py / b) ** 2 - 1.0) * torch.hypot(rx - px, ry - py)
    return f


def rect_hole_wall(outer: Callable, hx, hy, r) -> torch.Tensor:
    """Thinnest wall between a convex outline and a rounded rectangular hole;
    negative if the hole sticks out.

    ``outer`` is the outline's signed distance. It is convex, so over the hole
    it peaks on a corner arc, where the peak is its value at the arc's centre
    plus the radius.
    """
    return -(outer(hx - r, hy - r) + r)


def ellipse_hole_wall(outer: Callable, a, b) -> torch.Tensor:
    """Thinnest wall between an outline and an elliptical hole (semi-axes a, b).

    The thinnest spot need not be on an axis and has no closed form: scan a
    quarter of the hole's contour, then zoom in on the best sample.
    """
    lo, hi, n = 0.0, 0.5 * math.pi, 129
    for _ in range(4):
        t = torch.linspace(lo, hi, n, dtype=a.dtype, device=a.device)
        wall = -outer(a * torch.cos(t), b * torch.sin(t))
        best, step = t[wall.argmin()].item(), (hi - lo) / (n - 1)
        lo, hi = max(0.0, best - step), min(0.5 * math.pi, best + step)
    return wall.min()
