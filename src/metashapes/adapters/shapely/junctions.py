# metashapes/adapters/shapely/junctions.py
# This file contains functions for converting junction shapes to Shapely geometries.

from __future__ import annotations

from shapely.affinity import rotate as shp_rotate
from shapely.affinity import translate as shp_translate
from shapely.geometry import Point, box
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

import metashapes.shape.primitives as prim
from .helpers import arc_quad_segs, as_float, as_list


def _rounded_box(hx: float, hy: float, rr: float) -> BaseGeometry:
    if rr == 0:
        return box(-hx, -hy, hx, hy)
    return box(-(hx - rr), -(hy - rr), hx - rr, hy - rr).buffer(
        rr, quad_segs=arc_quad_segs(rr, 16), join_style=1)


def _params(shape) -> tuple[float, float, float, float, float]:
    """(half length x, half length y, half width, outer radius, inner radius)"""
    lx, ly = (as_float(v) for v in shape._lengths())
    return (0.5 * lx, 0.5 * ly, 0.5 * as_float(shape.width),
            as_float(shape.outer_corner_radius), as_float(shape.inner_corner_radius))


def _fillet(qx: float, qy: float, sx: int, sy: int, ri: float, hw: float) -> BaseGeometry:
    """Material filling the concave corner (qx, qy), whose notch opens
    towards (sx, sy). It reaches ``hw`` into both arms, so that the union
    has no seam along the fillet."""
    cx, cy = qx + sx * ri, qy + sy * ri
    ax, ay = qx - sx * hw, qy - sy * hw
    patch = box(min(ax, cx), min(ay, cy), max(ax, cx), max(ay, cy))
    return patch.difference(
        Point(cx, cy).buffer(ri, quad_segs=arc_quad_segs(ri, 16, fillet=False)))


def _place(parts: list, shape) -> BaseGeometry:
    cx, cy = as_list(shape.center)
    geom = unary_union(parts)
    angle = as_float(shape.angle)
    if angle != 0:
        geom = shp_rotate(geom, angle, origin=(0.0, 0.0))
    return shp_translate(geom, xoff=cx, yoff=cy)


def cross_to_shapely(shape: prim.Cross) -> BaseGeometry:
    hx, hy, hw, ro, ri = _params(shape)
    parts = [_rounded_box(hx, hw, ro), _rounded_box(hw, hy, ro)]
    if ri > 0:
        parts += [_fillet(sx * hw, sy * hw, sx, sy, ri, hw) for sx in (-1, 1) for sy in (-1, 1)]
    return _place(parts, shape)


def tshape_to_shapely(shape: prim.TShape) -> BaseGeometry:
    hx, hy, hw, ro, ri = _params(shape)
    bar = shp_translate(_rounded_box(hx, hw, ro), yoff=hy - hw)
    parts = [bar, _rounded_box(hw, hy, ro)]
    if ri > 0:
        parts += [_fillet(sx * hw, hy - 2.0 * hw, sx, -1, ri, hw) for sx in (-1, 1)]
    return _place(parts, shape)


def lshape_to_shapely(shape: prim.LShape) -> BaseGeometry:
    hx, hy, hw, ro, ri = _params(shape)
    bottom = shp_translate(_rounded_box(hx, hw, ro), yoff=hw - hy)
    left = shp_translate(_rounded_box(hw, hy, ro), xoff=hw - hx)
    # take the elbow corner from the left arm only: the two arcs may be split
    # into different segments, and their union would then zigzag between them
    bottom = bottom.intersection(box(hw - hx, -hy, hx, 2.0 * hw - hy))
    parts = [bottom, left]
    if ri > 0:
        parts.append(_fillet(2.0 * hw - hx, 2.0 * hw - hy, 1, 1, ri, hw))
    return _place(parts, shape)
