# sdflib/junctions.py
# SDF functions for junctions

import torch
from typing import Callable

from .ovals import CircleSDF
from .quads import RectangleSDF


def _JunctionSDF(outline: Callable, arms: Callable, r_in) -> Callable:
    """
    Exact SDF near one concave corner between two arms.

    Parameters:
        outline: SDF of the junction's rounded bounding box
        arms:    SDF of the union of the two rounded arms
        r_in:    rounding radius of the concave corner

    Returns f(x, y, qx, qy), where (qx, qy) is the point relative to the
    unrounded concave corner, with the notch at qx, qy > 0.

    Up to the ends of the fillet the nearest boundary is the box outline or
    the fillet arc; past them it is that of the arms. Both agree on the seam.
    Taking min(arms, fillet patch) everywhere instead would put a false zero
    on the patch's edges inside the shape.
    """
    disk = CircleSDF(r_in)

    def f(x: torch.Tensor, y: torch.Tensor,
          qx: torch.Tensor, qy: torch.Tensor) -> torch.Tensor:
        corner = torch.maximum(outline(x, y), -disk(qx - r_in, qy - r_in))
        return torch.where((qx < r_in) & (qy < r_in), corner, arms(x, y))
    return f


def CrossSDF(hx, hy, hw, r_out, r_in) -> Callable:
    """
    SDF for a cross, centered at the origin.

    Parameters:
        hx, hy: half of the tip-to-tip lengths of the horizontal and the
                vertical arm
        hw:     half of the arm thickness
        r_out:  rounding radius for the 8 convex corners
        r_in:   rounding radius for the 4 concave corners

    Precondition: r_out < hw, r_out + r_in <= min(hx, hy) - hw.
    """
    horizontal = RectangleSDF(hx, hw, r_out)
    vertical = RectangleSDF(hw, hy, r_out)
    junction = _JunctionSDF(
        RectangleSDF(hx, hy, r_out),
        lambda x, y: torch.minimum(horizontal(x, y), vertical(x, y)), r_in)

    def f(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        # symmetric in both axes: solve the quadrant x, y >= 0
        return junction(x, y, torch.abs(x) - hw, torch.abs(y) - hw)
    return f


def TShapeSDF(hx, hy, hw, r_out, r_in) -> Callable:
    """
    SDF for a T-shape whose bounding box is centered at the origin, with the
    bar at the top.

    Parameters:
        hx:    half of the bar length
        hy:    half of the total height
        hw:    half of the bar/stem thickness
        r_out: rounding radius for the convex corners
        r_in:  rounding radius for the 2 concave corners

    Precondition: r_out < hw, r_out + r_in <= min(hx - hw, 2*(hy - hw)).
    """
    bar = RectangleSDF(hx, hw, r_out)
    stem = RectangleSDF(hw, hy, r_out)
    junction = _JunctionSDF(
        RectangleSDF(hx, hy, r_out),
        lambda x, y: torch.minimum(bar(x, y - (hy - hw)), stem(x, y)), r_in)

    def f(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        # symmetric in x: solve the half x >= 0
        return junction(x, y, torch.abs(x) - hw, hy - 2.0 * hw - y)
    return f


def LShapeSDF(hx, hy, hw, r_out, r_in) -> Callable:
    """
    SDF for an L-shape whose bounding box is centered at the origin. The
    arms run along the bottom and the left side of the box, the notch is at
    the top right.

    Parameters:
        hx, hy: half-sizes of the bounding box
        hw:     half of the arm thickness
        r_out:  rounding radius for the 5 convex corners
        r_in:   rounding radius for the concave corner

    Precondition: r_out < hw, r_out + r_in <= 2*(min(hx, hy) - hw).
    """
    bottom = RectangleSDF(hx, hw, r_out)
    left = RectangleSDF(hw, hy, r_out)
    junction = _JunctionSDF(
        RectangleSDF(hx, hy, r_out),
        lambda x, y: torch.minimum(bottom(x, y + hy - hw), left(x + hx - hw, y)), r_in)

    def f(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return junction(x, y, x + hx - 2.0 * hw, y + hy - 2.0 * hw)
    return f
