# tests/generators/test_lshape_sampler.py
# LShape through its sampler, both generators and GDS (in memory, no files)

import itertools
import random

import numpy as np
import pytest
from shapely.geometry import Polygon

from metashapes.adapters.shapely import shape_to_shapely
from metashapes.generators import SamplerConfig, UnitCellConfig, UnitCellGenerator
from metashapes.generators.registry import SHAPE_SAMPLER_REGISTRY
from metashapes.lattice import Lattice
from metashapes.layout import LayoutConfig, LayoutGenerator, RandomSites, SamplerSource
from metashapes.shape import LShape, Rectangle

LATTICES = {
    "unit": Lattice.rectangular(1.0, 1.0),
    "rect": Lattice.rectangular(400.0, 250.0),
    "hex": Lattice.hexagonal(300.0),
}


def draw(lattice, n=100, **cfg):
    rng = random.Random(0)
    return [SHAPE_SAMPLER_REGISTRY["LShape"].sample(rng, lattice, SamplerConfig(**cfg))
            for _ in range(n)]


@pytest.mark.parametrize("lat", LATTICES)
def test_default_draws_fit(lat):
    a1, a2 = LATTICES[lat].a1.numpy(), LATTICES[lat].a2.numpy()
    corners = np.array([0 * a1, a1, a2, a1 + a2])
    eps = 1e-4 * corners.max()
    for s in draw(LATTICES[lat]):
        assert isinstance(s, LShape)
        lo, hi = np.array(s.bounds())
        assert (lo >= corners.min(0) - eps).all() and (hi <= corners.max(0) + eps).all()


def test_min_feature_size_and_seed():
    a, b = (draw(LATTICES["rect"], min_feature_size=25.0) for _ in range(2))
    assert all(s.min_feature_size >= 25.0 for s in a)
    assert [s.to_parametric() for s in a] == [s.to_parametric() for s in b]


def test_ranges_and_fixed():
    for s in draw(LATTICES["rect"], fixed_shape_params={"LShape": {"length": (150.0, 100.0)}},
                  shape_param_ranges={"LShape": {"width": (20.0, 30.0),
                                                 "inner_corner_radius": (5.0, 10.0)}}):
        assert s.length.tolist() == [150.0, 100.0]
        assert 20 <= s.width <= 30 and 5 <= s.inner_corner_radius <= 10


def test_impossible_width_raises():
    with pytest.raises(RuntimeError, match="lshape_too_large_for_canvas"):
        draw(LATTICES["rect"], n=1,
             fixed_shape_params={"LShape": {"length": (50.0, 50.0), "width": 60.0}})


def _generate(kind):
    source = SamplerSource(SamplerConfig(allowed_shapes=("LShape",), min_feature_size=15.0),
                           atom_box=(150.0, 150.0))
    kw = dict(seed=0, target_num_shapes=8, min_gap=12.0, min_feature_size=15.0)
    if kind == "unit_cell":
        return UnitCellGenerator(UnitCellConfig(**kw), RandomSites(), source).generate(
            Lattice.rectangular(800.0, 800.0)).unit_cells[0]
    return LayoutGenerator(LayoutConfig(**kw), RandomSites(), source).generate(
        Rectangle(center=(0.0, 0.0), size=(800.0, 800.0))).layouts[0]


@pytest.mark.parametrize("kind", ["unit_cell", "layout"])
def test_generators_and_gds(kind):
    gdstk = pytest.importorskip("gdstk")
    from metashapes.gds import GDSAssembly
    item = _generate(kind)
    scene = item.scene
    geoms = list(shape_to_shapely(scene, tolerance=1.0).geoms)
    assert len(geoms) == 8
    assert all(a.distance(b) >= 12.0 - 1e-9 for a, b in itertools.combinations(geoms, 2))

    chip = GDSAssembly(coord_unit=1e-9)
    if kind == "unit_cell":
        chip.place_array(item, repeats=(2, 2), anchor="origin")
    else:
        chip.place(item)
    top = next(c for c in chip.to_library().cells if c.name == chip.name)
    polys = [Polygon(np.asarray(p.points) * 1e3) for p in top.copy("flat").flatten().polygons]
    copies = 4 if kind == "unit_cell" else 1
    assert len(polys) == 8 * copies
    assert sum(p.area for p in polys) == pytest.approx(copies * sum(g.area for g in geoms), rel=1e-3)
