# metashapes/adapters/shapely/rings.py
# This file contains the adapter function to convert ring-like shapes to Shapely geometries.

from __future__ import annotations

from shapely.geometry.base import BaseGeometry

import metashapes.shape.primitives as prim
from metashapes.shape.primitives.rings import _HoledShape
from .ovals import ellipse_to_shapely
from .quads import rectangle_to_shapely


def _contour(shape: _HoledShape, size, corner_radius) -> BaseGeometry:
    center, angle, size = shape.center.detach(), shape.angle.detach(), size.detach()
    if corner_radius is None:
        return ellipse_to_shapely(prim.Ellipse(center, size, angle))
    return rectangle_to_shapely(prim.Rectangle(center, size, angle, corner_radius.detach()))


def holed_to_shapely(shape: _HoledShape) -> BaseGeometry:
    """Ring, RectRing, Frame, EllipseFrame -> polygon with one hole."""
    outer = _contour(shape, shape.outer_size, getattr(shape, "outer_corner_radius", None))
    hole = _contour(shape, shape.inner_size, getattr(shape, "inner_corner_radius", None))
    return outer.difference(hole)
