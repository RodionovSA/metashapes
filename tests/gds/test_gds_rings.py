# tests/gds/test_gds_rings.py
# Shapes with a hole through GDSAssembly. Everything is checked on the
# in-memory gdstk library: no .gds file is written.

import numpy as np
import pytest
import shapely
from shapely.affinity import translate
from shapely.geometry import Polygon

gdstk = pytest.importorskip("gdstk")

from metashapes import Lattice
from metashapes.adapters.shapely import shape_to_shapely
from metashapes.gds import GDSAssembly
from metashapes.lattice.unit_cell import UnitCell
from metashapes.layout import Layout
from metashapes.shape import EllipseFrame, Frame, Rectangle, RectRing, Ring, ShapeSet, Translate

RINGS = [Ring, RectRing, Frame, EllipseFrame]
S = 1e-3        # model in nm, GDS in µm


def atom(cls):
    return cls(center=(0.0, 0.0), outer_size=(200.0, 140.0), inner_size=(100.0, 60.0), angle=20.0)


def exported(chip):
    """Flattened polygons of the top cell, in model units."""
    top = next(c for c in chip.to_library().cells if c.name == chip.name)
    flat = top.copy("flat").flatten()
    return [Polygon(np.asarray(p.points) / S) for p in flat.polygons]


def assert_matches(polys, want, grid):
    """Same geometry, up to snapping to the GDS database grid (model units)."""
    # exported polygons reach a hole through a zero-width cut; buffer(0) heals it
    got = shapely.union_all([p.buffer(0) for p in polys])
    assert sum(p.area for p in polys) == pytest.approx(want.area, abs=grid * want.length)
    assert got.symmetric_difference(want).within(want.boundary.buffer(grid))
    assert sum(len(p.interiors) for p in getattr(got, "geoms", [got])) == \
        sum(len(p.interiors) for p in getattr(want, "geoms", [want]))


@pytest.mark.parametrize("cls", RINGS)
@pytest.mark.parametrize("precision", [1e-9, 1e-12])      # 1 nm, 1 pm grid
def test_unit_cell_array(cls, precision):
    cell = UnitCell(Lattice.rectangular(300.0, 250.0), atom(cls))
    chip = GDSAssembly(coord_unit=1e-9, precision=precision, tolerance=0.5)
    chip.place_array(cell, at=(0.0, 0.0), repeats=(3, 2), anchor="origin")
    one = shape_to_shapely(atom(cls), tolerance=chip.tolerance)
    polys = exported(chip)
    assert len(polys) == 6
    assert_matches(polys, shapely.union_all(
        [translate(one, 300.0 * i, 250.0 * j) for i in range(3) for j in range(2)]),
        grid=precision / 1e-9)


@pytest.mark.parametrize("clip", [False, True])
def test_layout_all_shapes(clip):
    # the domain edge x = 0 cuts through the first atom and its hole
    atoms = [Translate(atom(cls), 300.0 * i, 0.0) for i, cls in enumerate(RINGS)]
    domain = Rectangle(center=(600.0, 0.0), size=(1200.0, 400.0))
    chip = GDSAssembly(coord_unit=1e-9)
    chip.place(Layout(domain, ShapeSet(atoms), clip=clip), at=(50.0, -30.0))
    want = shapely.union_all([shape_to_shapely(a, tolerance=chip.tolerance) for a in atoms])
    if clip:
        want = want.intersection(shape_to_shapely(domain))
    assert_matches(exported(chip), translate(want, 50.0, -30.0), grid=1.0)
