# tests/generators/test_ring_samplers.py

import itertools
import random

import pytest
from shapely.affinity import translate

from metashapes.adapters.shapely import shape_to_shapely
from metashapes.analysis import _leaf_shapes
from metashapes.generators import SamplerConfig, UnitCellConfig, UnitCellGenerator
from metashapes.generators.registry import SHAPE_SAMPLER_REGISTRY
from metashapes.generators.samplers.utils import lattice_inner_bounds
from metashapes.lattice import Lattice
from metashapes.layout import (
    LayoutAnalyzer, LayoutConfig, LayoutGenerator, RandomSites, SamplerSource,
)
from metashapes.shape import Rectangle

NAMES = ["Ring", "RectRing", "Frame", "EllipseFrame"]
LATTICES = {
    "unit": Lattice.rectangular(1.0, 1.0),
    "rect": Lattice.rectangular(400.0, 250.0),
    "hex": Lattice.hexagonal(300.0),
}


def draw(name, lattice, n=60, **cfg):
    rng = random.Random(0)
    config = SamplerConfig(allowed_shapes=(name,), **cfg)
    return [SHAPE_SAMPLER_REGISTRY[name].sample(rng, lattice, config) for _ in range(n)]


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("lat", LATTICES)
def test_default_draws_fit(name, lat):
    x0, y0, x1, y1 = lattice_inner_bounds(LATTICES[lat])
    eps = 1e-4 * (x1 - x0)
    for s in draw(name, LATTICES[lat]):
        assert type(s).__name__ == name
        assert s.min_feature_size > 0
        (a0, b0), (a1, b1) = s.bounds()
        assert a0 >= x0 - eps and b0 >= y0 - eps and a1 <= x1 + eps and b1 <= y1 + eps


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("mf", [10.0, 30.0])
def test_min_feature_size(name, mf):
    assert all(s.min_feature_size >= mf for s in draw(name, LATTICES["rect"], min_feature_size=mf))


@pytest.mark.parametrize("name", NAMES)
def test_deterministic(name):
    a, b = (draw(name, LATTICES["rect"], n=5) for _ in range(2))
    assert [s.to_parametric() for s in a] == [s.to_parametric() for s in b]


@pytest.mark.parametrize("name", NAMES)
def test_ranges_and_fixed(name):
    shapes = draw(
        name, LATTICES["rect"],
        fixed_shape_params={name: {"outer_size": (150.0, 120.0), "angle": 0.0}},
        shape_param_ranges={name: {"inner_size": ((40.0, 60.0), (20.0, 30.0))}},
    )
    for s in shapes:
        assert s.outer_size.tolist() == [150.0, 120.0] and s.angle.item() == 0.0
        w, h = s.inner_size.tolist()
        assert 40 <= w <= 60 and 20 <= h <= 30


@pytest.mark.parametrize("name", NAMES)
def test_scalar_range_applies_to_both_axes(name):
    for s in draw(name, LATTICES["rect"], shape_param_ranges={name: {"inner_size": (30.0, 40.0)}}):
        assert 30 <= s.inner_size.min() and s.inner_size.max() <= 40


@pytest.mark.parametrize("name", NAMES)
def test_impossible_hole_raises(name):
    with pytest.raises(RuntimeError, match="too_large_for_canvas"):
        draw(name, LATTICES["rect"], n=1, fixed_shape_params={
            name: {"outer_size": (50.0, 50.0), "inner_size": (60.0, 10.0)}})


# --- through the generators, all four shapes mixed -------------------------
def _source():
    return SamplerSource(SamplerConfig(allowed_shapes=tuple(NAMES), min_feature_size=15.0),
                         atom_box=(150.0, 150.0))


def _check(atoms, gap):
    """Every atom has its hole and a wide enough wall, and no two are closer
    than ``gap``."""
    assert all(a.min_feature_size >= 15.0 for a in atoms)
    geoms = [shape_to_shapely(a) for a in atoms]
    assert all(len(g.interiors) == 1 for g in geoms)
    assert all(a.distance(b) >= gap - 1e-9 for a, b in itertools.combinations(geoms, 2))
    return geoms


def test_unit_cell_generator():
    cfg = UnitCellConfig(seed=0, target_count=3, target_num_shapes=8, min_gap=12.0,
                         min_feature_size=15.0)
    batch = UnitCellGenerator(cfg, RandomSites(), _source()).generate(
        Lattice.rectangular(800.0, 800.0))
    assert batch.report.generated == 3
    assert {type(a.shape).__name__ for c in batch.unit_cells
            for a in _leaf_shapes(c.scene)} == set(NAMES)
    for cell, meta in zip(batch.unit_cells, batch.report.metadata["unit_cells"]):
        geoms = _check(list(_leaf_shapes(cell.scene)), 12.0)
        assert len(geoms) == 8
        # periodic images too, and the reported fill leaves the holes out
        images = [translate(g, 800.0 * i, 800.0 * j) for g in geoms
                  for i in (-1, 0, 1) for j in (-1, 0, 1) if (i, j) != (0, 0)]
        assert min(g.distance(h) for g in geoms for h in images) >= 12.0 - 1e-9
        fill = sum(g.area for g in geoms) / 800.0**2
        assert meta["fill_fraction"] == pytest.approx(fill, rel=1e-6)
        assert cell.mask(400, 400).mean().item() == pytest.approx(fill, rel=0.02)


def test_layout_generator():
    domain = Rectangle(center=(0.0, 0.0), size=(1000.0, 800.0))
    cfg = LayoutConfig(seed=0, target_num_shapes=20, min_gap=12.0, min_feature_size=15.0,
                       edge_margin=20.0)
    layout = LayoutGenerator(cfg, RandomSites(), _source()).generate(domain).layouts[0]
    geoms = _check(list(layout.shapes), 12.0)
    assert len(geoms) == 20
    assert {type(a.shape).__name__ for a in layout.shapes} == set(NAMES)
    inner = shape_to_shapely(domain).buffer(-20.0)
    assert all(inner.contains(g) for g in geoms)
    fill = LayoutAnalyzer().metrics(layout).fill_fraction
    assert fill == pytest.approx(sum(g.area for g in geoms) / 800_000, rel=1e-6)
