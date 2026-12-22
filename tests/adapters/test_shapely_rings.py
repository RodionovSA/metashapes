# tests/adapters/test_shapely_rings.py
# Shapely conversion, analysis and GDS export of shapes with a hole

import math

import pytest

from metashapes.adapters.shapely import shape_to_shapely
from metashapes.adapters.yaml import load_unit_cells, save_unit_cells
from metashapes.analysis import UnitCellAnalyzer
from metashapes.lattice import Lattice, UnitCell
from metashapes.layout import Layout, LayoutAnalyzer
from metashapes.shape import EllipseFrame, Frame, Rectangle, RectRing, Ring, ShapeSet

E = math.pi / 4     # ellipse area / bounding box area
CASES = [
    (Ring, E * 6000 - E * 1000),
    (RectRing, 6000 - E * 1000),
    (Frame, 6000 - 1000),
    (EllipseFrame, E * 6000 - 1000),
]


def make(cls):
    return cls(center=(60.0, 50.0), outer_size=(100.0, 60.0), inner_size=(50.0, 20.0), angle=10.0)


@pytest.mark.parametrize("cls, area", CASES)
def test_polygon_with_one_hole(cls, area):
    g = shape_to_shapely(make(cls), tolerance=1e-3)
    assert g.geom_type == "Polygon" and g.is_valid and len(g.interiors) == 1
    assert g.area == pytest.approx(area, rel=1e-3)


@pytest.mark.parametrize("cls, area", CASES)
def test_unit_cell_metrics_exclude_hole(cls, area):
    cell = UnitCell(Lattice.rectangular(200.0, 200.0), make(cls))
    m = UnitCellAnalyzer().metrics(cell)
    assert m.shape_areas[0] == pytest.approx(area, rel=0.01)
    assert m.fill_fraction == pytest.approx(area / 200**2, rel=0.05)


@pytest.mark.parametrize("cls, area", CASES)
def test_layout_fill_excludes_hole(cls, area):
    lay = Layout(Rectangle(center=(60.0, 50.0), size=(200.0, 200.0)), ShapeSet([make(cls)]))
    assert LayoutAnalyzer().metrics(lay).fill_fraction == pytest.approx(area / 200**2, rel=0.01)


@pytest.mark.parametrize("cls, area", CASES)
def test_yaml_round_trip(cls, area, tmp_path):
    cell = UnitCell(Lattice.rectangular(200.0, 200.0), make(cls))
    save_unit_cells(tmp_path / "c.yaml", cell)
    assert load_unit_cells(tmp_path / "c.yaml")[0].to_parametric() == cell.to_parametric()


@pytest.mark.parametrize("cls, area", CASES)
def test_gds_keeps_hole(cls, area):
    pytest.importorskip("gdstk")
    from metashapes.gds.cells import shape_to_gdstk
    polys = shape_to_gdstk(make(cls))
    ref = shape_to_gdstk(Rectangle(center=(0.0, 0.0), size=(100.0, 60.0)))
    ratio = sum(p.area() for p in polys) / sum(p.area() for p in ref)
    assert ratio == pytest.approx(area / 6000, rel=0.01)
