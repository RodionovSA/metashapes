# metashapes/generators/placement.py
# Steps shared by LayoutGenerator and UnitCellGenerator: draw an atom for a
# site, put it there, and check the constraints that don't depend on the
# surroundings.

from __future__ import annotations

from shapely.geometry.base import BaseGeometry

from metashapes.adapters.shapely import remove_holes, shape_to_shapely
from metashapes.generators.sources import AtomSource
from metashapes.geometry import bbox_too_small, feature_too_small, infinite_axes
from metashapes.shape.base import Shape, is_empty_bounds
from metashapes.shape.transforms import Translate


class Rejected(Exception):
    """A candidate was turned down; the message is the reason."""


def place(atom: Shape, x: float, y: float) -> Shape:
    """Translate an origin-centred atom to (x, y), folding a top-level
    Translate into one node instead of nesting two."""
    if isinstance(atom, Translate):
        return Translate(atom.shape, atom.dx.item() + x, atom.dy.item() + y)
    return Translate(atom, x, y)


def draw_atom(source: AtomSource, x: float, y: float, rng) -> Shape:
    """The source's non-empty atom for the site, still centred at the origin."""
    try:
        atom = source.atom(x, y, rng)
    except (RuntimeError, ValueError) as e:
        raise Rejected(str(e) or type(e).__name__) from e
    if atom is None:
        raise Rejected("no_source")
    if is_empty_bounds(atom.bounds()):
        raise Rejected("empty_atom")
    return atom


def check_feature_size(shape: Shape, min_feature_size: float | None) -> None:
    if min_feature_size is not None and feature_too_small(shape, min_feature_size):
        raise Rejected("feature_too_small")


def solid_geometry(shape: Shape, min_shape_size: float | None) -> tuple[BaseGeometry, float]:
    """(geometry without holes, material area), after the bbox-size check.

    Gap and containment checks ignore holes, hence the filled geometry.
    """
    raw = shape_to_shapely(shape)
    geom = remove_holes(raw)
    if min_shape_size is not None and bbox_too_small(geom, min_shape_size, infinite_axes(shape)):
        raise Rejected("shape_too_small")
    return geom, raw.area
