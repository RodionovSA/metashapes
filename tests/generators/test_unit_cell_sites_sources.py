# tests/generators/test_unit_cell_sites_sources.py
# UnitCellGenerator beyond plain random cells: deterministic setups, periodic
# gaps, infinite shapes, targets and sublattices.

import itertools

import pytest
import torch
from shapely.affinity import translate

from metashapes import Lattice
from metashapes.adapters.shapely import shape_to_shapely
from metashapes.analysis import _leaf_shapes
from metashapes.generators import (
    ExplicitSites, LatticeSites, ParametricSource, RandomSites, Regions, SamplerConfig,
    SamplerSource, UnitCellConfig, UnitCellGenerator,
)
from metashapes.layout import LayoutConfig, LayoutGenerator
from metashapes.shape import Ellipse, Rectangle
from metashapes.shape.primitives import Bar

CENTRE = ExplicitSites([(0.5, 0.5)], fractional=True)
SQUARE = Lattice.rectangular(400.0, 400.0)
LATTICES = {
    "square": SQUARE,
    "hexagonal": Lattice.hexagonal(400.0),
    # strongly skewed: nearest images are not among the 8 index neighbours
    "skewed": Lattice(a1=[400.0, 0.0], a2=[1150.0, 380.0]),
}


def _rect(w, h, **kw):
    return ParametricSource(Rectangle, {"size": (w, h), **kw})


def _run(source, sites=CENTRE, lattice=SQUARE, **cfg):
    return UnitCellGenerator(UnitCellConfig(**cfg), sites, source).generate(lattice)


def _true_min_gap(cell, ring=8):
    """Smallest distance between any two shapes or images, by brute force."""
    geoms = [shape_to_shapely(s) for s in _leaf_shapes(cell.scene)]
    gaps = []
    for (m, a), (n, b) in itertools.combinations_with_replacement(enumerate(geoms), 2):
        for i, j in itertools.product(range(-ring, ring + 1), repeat=2):
            if m == n and i == j == 0:
                continue
            ox, oy = cell.lattice.offset(i, j).tolist()
            gaps.append(a.distance(translate(b, ox, oy)))
    return min(gaps)


class TestDeterministic:
    def test_same_cell_without_seed(self):
        a, b = (_run(_rect(200.0, 100.0)).unit_cells[0] for _ in range(2))
        assert a.to_parametric() == b.to_parametric()
        assert a.scene.bounds() == ((100.0, 150.0), (300.0, 250.0))

    def test_failure_is_tried_once(self):
        r = _run(_rect(380.0, 100.0), min_gap=40.0).report
        assert (r.generated, r.total_attempts, r.failure_reasons) == (0, 1, {"gap_violation": 1})

    def test_random_source_is_retried(self):
        src = SamplerSource(SamplerConfig(allowed_shapes=("Rectangle",)))
        r = _run(src, min_gap=399.0, max_tries_per_cell=3).report
        assert r.total_attempts == 3

    def test_unfilled_site_fails_the_cell(self):
        sites = ExplicitSites([(100.0, 100.0), (120.0, 100.0)])
        r = _run(_rect(50.0, 50.0), sites, min_gap=10.0).report
        assert r.failure_reasons == {"gap_violation": 1}

    def test_site_left_empty_by_source_is_fine(self):
        left = Rectangle(center=(100.0, 200.0), size=(200.0, 400.0))
        sites = ExplicitSites([(0.25, 0.5), (0.75, 0.5)], fractional=True)
        r = _run(Regions([(left, _rect(50.0, 50.0))]), sites)
        assert r.report.metadata["unit_cells"][0]["n_shapes"] == 1

    def test_field_driven_sizes(self):
        src = ParametricSource(Ellipse, {"axes": lambda x, y: (x / 2, 40.0)})
        cell = _run(src, ExplicitSites([(100.0, 100.0), (300.0, 300.0)])).unit_cells[0]
        widths = [s.bounds()[1][0] - s.bounds()[0][0] for s in _leaf_shapes(cell.scene)]
        assert widths == pytest.approx([50.0, 150.0])

    def test_invalid_shape_parameters_are_reported(self):
        src = ParametricSource(Bar, {"width": -1.0}, allow_infinite=True)
        assert _run(src).report.failure_reasons == {"Bar width must be positive": 1}

    def test_generate_one(self):
        gen = UnitCellGenerator(UnitCellConfig(min_gap=40.0), CENTRE, _rect(380.0, 100.0))
        with pytest.raises(RuntimeError, match="gap_violation"):
            gen.generate_one(SQUARE)
        assert gen.generate_one(Lattice.rectangular(500.0, 500.0)).scene.bounds()[0][0] == 60.0

    @pytest.mark.parametrize("cfg, tight, loose", [
        (dict(min_feature_size=50.0), 40.0, 60.0),
        (dict(min_shape_size=50.0), 40.0, 60.0),
    ])
    def test_size_limits(self, cfg, tight, loose):
        assert _run(_rect(tight, 100.0), **cfg).report.generated == 0
        assert _run(_rect(loose, 100.0), **cfg).report.generated == 1


class TestPeriodicGap:
    @pytest.mark.parametrize("name", list(LATTICES))
    def test_random_cells_match_brute_force(self, name):
        src = SamplerSource(SamplerConfig(allowed_shapes=("Rectangle", "Ellipse", "Cross")),
                            atom_box=(250.0, 250.0))
        cells = _run(src, RandomSites(), LATTICES[name], seed=1, target_count=4,
                     num_shapes_range=(2, 3), min_gap=15.0).unit_cells
        assert len(cells) == 4
        assert all(_true_min_gap(c) >= 15.0 - 1e-6 for c in cells)

    @pytest.mark.parametrize("name", list(LATTICES))
    def test_threshold_matches_brute_force(self, name):
        cell = _run(_rect(300.0, 30.0), lattice=LATTICES[name]).unit_cells[0]
        gap = _true_min_gap(cell)
        for min_gap, ok in ((gap - 0.01, 1), (gap + 0.01, 0)):
            r = _run(_rect(300.0, 30.0), lattice=LATTICES[name], min_gap=min_gap)
            assert r.report.generated == ok

    def test_shape_may_cross_the_boundary(self):
        corner = ExplicitSites([(0.0, 0.0)])
        cell = _run(_rect(200.0, 100.0), corner, min_gap=10.0).unit_cells[0]
        assert cell.to_shapely().area == pytest.approx(200.0 * 100.0)

    def test_gap_across_the_boundary(self):
        sites = ExplicitSites([(30.0, 200.0), (370.0, 200.0)])     # 10 apart when wrapped
        assert _run(_rect(50.0, 50.0), sites, min_gap=9.0).report.generated == 1
        assert _run(_rect(50.0, 50.0), sites, min_gap=11.0).report.generated == 0

    def test_min_gap_none_overlaps_zero_touches(self):
        assert _run(_rect(400.0, 100.0), min_gap=0.0).report.generated == 1
        assert _run(_rect(410.0, 100.0), min_gap=0.0).report.generated == 0
        r = _run(_rect(410.0, 100.0))
        assert r.report.parameter_ranges["fill_fraction"][0] == pytest.approx(0.25)


class TestBar:
    def test_needs_opt_in(self):
        with pytest.raises(ValueError, match="allow_infinite"):
            ParametricSource(Bar, {"width": 10.0})
        with pytest.raises(ValueError, match="allow_infinite"):
            SamplerSource(SamplerConfig(allowed_shapes=("Bar",)))
        assert "Bar" not in SamplerSource(SamplerConfig()).names
        assert "Bar" in SamplerSource(SamplerConfig(), allow_infinite=True).names

    @pytest.mark.parametrize("axis", ["x", "y"])
    def test_gap_to_own_images(self, axis):
        src = ParametricSource(Bar, {"width": 300.0, "axis": axis}, allow_infinite=True)
        r = _run(src, min_gap=99.0)
        assert r.report.parameter_ranges["fill_fraction"][0] == pytest.approx(0.75)
        assert _run(src, min_gap=101.0).report.generated == 0

    def test_gap_to_other_shapes(self):
        bar = ParametricSource(Bar, {"width": 100.0}, allow_infinite=True)
        low = Rectangle(center=(200.0, 100.0), size=(400.0, 200.0))
        src = Regions([(low, bar)], default=_rect(100.0, 100.0))
        sites = ExplicitSites([(200.0, 50.0), (200.0, 300.0)])     # wrapped gap 50
        assert _run(src, sites, min_gap=49.0).report.generated == 1
        assert _run(src, sites, min_gap=51.0).report.generated == 0

    def test_sampled_bars_land_on_the_site(self):
        src = SamplerSource(SamplerConfig(allowed_shapes=("Bar",),
                                          fixed_shape_params={"Bar": {"axis": "x"}}),
                            allow_infinite=True)
        (_, y0), (_, y1) = _run(src, seed=0).unit_cells[0].scene.bounds()
        assert (y0 + y1) / 2 == pytest.approx(200.0)


class TestTargets:
    def test_random_sites_without_a_stop_condition(self):
        with pytest.raises(ValueError, match="never stops"):
            UnitCellGenerator(UnitCellConfig(), RandomSites(), _rect(10.0, 10.0))

    def test_target_not_reached(self):
        r = _run(_rect(300.0, 300.0), RandomSites(), seed=0, target_num_shapes=2, min_gap=0.0,
                 max_tries_per_cell=2, max_consecutive_failures=20).report
        assert r.failure_reasons == {"target_not_reached": 2}

    def test_shape_count_range(self):
        r = _run(_rect(20.0, 20.0), RandomSites(), seed=0, target_count=20,
                 num_shapes_range=(1, 3))
        assert r.report.parameter_ranges["num_shapes"] == (1, 3)

    @pytest.mark.parametrize("min_gap", [None, 5.0])
    def test_fill_fraction(self, min_gap):
        r = _run(_rect(60.0, 60.0), RandomSites(), seed=0, target_fill_fraction=0.2,
                 min_gap=min_gap)
        fill = r.unit_cells[0].to_shapely().area / 400.0 ** 2
        assert 0.2 <= fill <= 0.2 + 60.0 ** 2 / 400.0 ** 2 + 1e-6
        assert r.report.parameter_ranges["fill_fraction"][0] == pytest.approx(fill, rel=1e-4)

    def test_pack_to_saturation(self):
        r = _run(_rect(100.0, 100.0), RandomSites(), seed=0, min_gap=10.0)
        assert r.report.metadata["unit_cells"][0]["n_shapes"] > 1

    @pytest.mark.parametrize("bad", [
        dict(target_num_shapes=0), dict(num_shapes_range=(0, 2)), dict(num_shapes_range=(3, 2)),
        dict(target_num_shapes=1, num_shapes_range=(1, 2)), dict(target_fill_fraction=1.5),
        dict(min_gap=-1.0), dict(fixed_lattice_L=0.0), dict(lattice_L_range=(2.0, 1.0)),
    ])
    def test_config_validation(self, bad):
        with pytest.raises(ValueError):
            UnitCellConfig(**bad)


class TestSites:
    @pytest.mark.parametrize("cell, sub, n", [
        (SQUARE, Lattice.rectangular(200.0, 100.0), 8),
        (Lattice.hexagonal(300.0), Lattice.hexagonal(100.0), 9),
        # rectangular cell of a hexagonal lattice holds two sites
        (Lattice.rectangular(100.0, 100.0 * 3 ** 0.5), Lattice.hexagonal(100.0), 2),
    ])
    def test_sublattice_counts(self, cell, sub, n):
        pts = LatticeSites(sub, origin=(7.0, 3.0)).cell_points(cell)
        assert len(pts) == n
        f = torch.stack(cell.to_fractional(*torch.tensor(pts).T)) % 1.0
        assert len({(round(a, 3) % 1.0, round(b, 3) % 1.0) for a, b in f.T.tolist()}) == n

    def test_incommensurate_sublattice(self):
        with pytest.raises(ValueError, match="do not repeat"):
            _run(_rect(10.0, 10.0), LatticeSites(Lattice.rectangular(150.0, 150.0)))

    def test_fractional_follows_the_sampled_lattice(self):
        r = _run(_rect(10.0, 10.0), seed=0, target_count=5, lattice_L_range=(300.0, 500.0))
        for c in r.unit_cells:
            x = c.scene.dx.item()
            assert x == pytest.approx(c.lattice.a1[0].item() / 2)

    def test_layout_only_errors(self):
        domain = Rectangle(center=(0.0, 0.0), size=(400.0, 400.0))
        with pytest.raises(ValueError, match="fractional"):
            LayoutGenerator(LayoutConfig(), CENTRE, _rect(10.0, 10.0)).generate(domain)
        with pytest.raises(TypeError, match="atom_box"):
            LayoutGenerator(LayoutConfig(), ExplicitSites([(0.0, 0.0)]),
                            SamplerSource(SamplerConfig())).generate(domain)
