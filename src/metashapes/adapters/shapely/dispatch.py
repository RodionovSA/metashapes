# metashapes/adapters/shapely/dispatch.py
# This module defines the main dispatch function for converting Metashapes Shape objects into Shapely geometries.

from __future__ import annotations

from shapely.geometry.base import BaseGeometry

import metashapes.shape.primitives as prim
from metashapes.shape.base import Shape
from metashapes.shape.boolean import Union, Intersection, Difference
from metashapes.shape.transforms import Translate, Rotate, Scale
from metashapes.shape.shapeset import ShapeSet

from .quads import (
    convex_quad_to_shapely,
    rectangle_to_shapely,
    isosceles_trapezoid_to_shapely,
)
from .polygons import regular_polygon_to_shapely, triangle_to_shapely, star_to_shapely
from .ovals import ellipse_to_shapely, egg_to_shapely, stadium_to_shapely
from .junctions import cross_to_shapely, lshape_to_shapely, tshape_to_shapely
from .stripes import bar_to_shapely
from .rings import holed_to_shapely
from .booleans import (
    union_to_shapely,
    intersection_to_shapely,
    difference_to_shapely,
)
from .helpers import tolerance_scope
from .transforms import (
    translate_to_shapely,
    rotate_to_shapely,
    scale_to_shapely,
)

def shape_to_shapely(shape: Shape, *, tolerance: float | None = None) -> BaseGeometry:
    """Convert a Shape tree to a Shapely geometry.

    ``tolerance`` is the largest allowed distance between a polygon edge
    and the true curved outline (same units as the shape). ``None`` uses
    the enclosing :func:`tolerance_scope` if there is one, otherwise the
    converters' fixed segment counts.

    The converters read raw parameters, so the tree is projected first: an
    optimizer step can leave e.g. a size slightly negative until the next
    ``sdf()``, which would otherwise make the conversion fail or disagree
    with the SDF.
    """
    shape.project_tree()
    if tolerance is None:           # inherit an enclosing tolerance_scope, if any
        return _convert(shape)
    with tolerance_scope(tolerance):
        return _convert(shape)


def _convert(shape: Shape) -> BaseGeometry:
    if isinstance(shape, prim.ConvexQuad):
        return convex_quad_to_shapely(shape)

    if isinstance(shape, prim.Rectangle):
        return rectangle_to_shapely(shape)

    if isinstance(shape, prim.Ellipse):
        return ellipse_to_shapely(shape)

    if isinstance(shape, prim.Egg):
        return egg_to_shapely(shape)

    if isinstance(shape, prim.Stadium):
        return stadium_to_shapely(shape)

    if isinstance(shape, prim.Triangle):
        return triangle_to_shapely(shape)

    if isinstance(shape, prim.Star):
        return star_to_shapely(shape)

    if isinstance(shape, prim.RegularPolygon):
        return regular_polygon_to_shapely(shape)

    if isinstance(shape, prim.IsoscelesTrapezoid):
        return isosceles_trapezoid_to_shapely(shape)

    if isinstance(shape, prim.Cross):
        return cross_to_shapely(shape)

    if isinstance(shape, prim.TShape):
        return tshape_to_shapely(shape)

    if isinstance(shape, prim.LShape):
        return lshape_to_shapely(shape)

    if isinstance(shape, prim.Bar):
        return bar_to_shapely(shape)

    if isinstance(shape, (prim.Ring, prim.RectRing, prim.Frame, prim.EllipseFrame)):
        return holed_to_shapely(shape)

    if isinstance(shape, Union):
        return union_to_shapely(shape, _convert)

    if isinstance(shape, Intersection):
        return intersection_to_shapely(shape, _convert)

    if isinstance(shape, Difference):
        return difference_to_shapely(shape, _convert)

    if isinstance(shape, Translate):
        return translate_to_shapely(shape, _convert)

    if isinstance(shape, Rotate):
        return rotate_to_shapely(shape, _convert)

    if isinstance(shape, Scale):
        return scale_to_shapely(shape, _convert)

    if isinstance(shape, ShapeSet):
        from shapely.ops import unary_union
        return unary_union([_convert(s) for s in shape.shapes])

    raise TypeError(f"Unsupported shape type: {type(shape).__name__}")