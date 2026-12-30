# tests/test_geometry.py
# Size and gap limits: generators and analyzers must agree, including when a
# value equals its limit up to float32 rounding.

import math

import pytest

from metashapes.analysis import UnitCellAnalyzer
from metashapes.generators import (
    ExplicitSites, ParametricSource, SamplerConfig, SamplerSource, UnitCellConfig,
    UnitCellGenerator,
)
from metashapes.geometry import feature_too_small
from metashapes.lattice.basis import Lattice
from metashapes.lattice.unit_cell import UnitCell
from metashapes.layout import (
    Layout, LayoutAnalyzer, LayoutConfig, LayoutGenerator,
)
from metashapes.shape import (
    Bar, Difference, Ellipse, Rectangle, RectRing, Ring, ShapeSet, Triangle,
)

O = (0.0, 0.0)


def _generator_accepts(shape_cls, params, lattice, **limits):
    source = ParametricSource(shape_cls, params, allow_infinite=shape_cls is Bar)
    gen = UnitCellGenerator(UnitCellConfig(**limits), ExplicitSites([(0.0, 0.0)]), source)
    return gen.generate(lattice).report.generated == 1


def _both(shape_cls, params, lattice, **limits):
    """Verdict of the generator and the analyzer, which must be the same."""
    cell = UnitCell(lattice, ParametricSource(shape_cls, params, allow_infinite=True)
                    .atom(0.0, 0.0, None))
    ok = UnitCellAnalyzer(**limits).check(cell) == []
    assert ok == _generator_accepts(shape_cls, params, lattice, **limits)
    return ok


SQUARE = Lattice.rectangular(400.0, 400.0)


class TestFeatureLimit:
    @pytest.mark.parametrize("cls, params, limit", [
        (Ring, dict(outer_size=(150.0, 150.0), inner_size=(50.0, 50.0)), 50.0),
        (RectRing, dict(outer_size=(320.7, 320.7), inner_size=(280.1, 280.1)), 20.3),
        (Rectangle, dict(size=(50.1, 90.0)), 50.1),
        (Bar, dict(width=50.1), 50.1),
    ])
    def test_equal_is_allowed_smaller_is_not(self, cls, params, limit):
        assert _both(cls, params, SQUARE, min_feature_size=limit)
        assert not _both(cls, params, SQUARE, min_feature_size=limit * 1.001)

    def test_works_at_any_unit(self):
        assert not feature_too_small(Rectangle(O, (0.7, 0.9)), 0.7)
        assert feature_too_small(Rectangle(O, (0.699, 0.9)), 0.7)
        assert not feature_too_small(Rectangle(O, (7e-3, 9e-3)), 7e-3)
        assert feature_too_small(Rectangle(O, (6.99e-3, 9e-3)), 7e-3)

    def test_shape_size(self):
        assert _both(Rectangle, dict(size=(50.1, 90.0)), SQUARE, min_shape_size=50.1)
        assert not _both(Rectangle, dict(size=(50.1, 90.0)), SQUARE, min_shape_size=50.2)
        # the bar's stand-in length must not widen the tolerance
        assert not _both(Bar, dict(width=50.0), SQUARE, min_shape_size=50.1)

    def test_fixed_ring_at_the_limit_can_be_sampled(self):
        config = SamplerConfig(allowed_shapes=("Ring",), min_feature_size=50.0,
                               fixed_shape_params={"Ring": {"outer_size": (150.0, 150.0),
                                                            "inner_size": (50.0, 50.0)}})
        gen = UnitCellGenerator(UnitCellConfig(seed=0, min_feature_size=50.0),
                                ExplicitSites([(200.0, 200.0)]), SamplerSource(config))
        assert gen.generate(SQUARE).report.generated == 1


class TestGapLimit:
    @pytest.mark.parametrize("gap", [25.0, 5.0, 1.0, 0.1])
    @pytest.mark.parametrize("base", [113.0, 225.0, 297.3])
    def test_triangle_from_angles(self, gap, base):
        alpha = math.degrees(math.atan2(400.0 - gap, base / 2.0))
        params = dict(base=base, alpha=alpha, beta=alpha)
        assert _both(Triangle, params, SQUARE, min_gap=gap)
        assert not _both(Triangle, params, SQUARE, min_gap=gap + 0.01)

    def test_equal_gap(self):
        lattice = Lattice.rectangular(200.0, 200.0)
        assert _both(Rectangle, dict(size=(175.0, 175.0)), lattice, min_gap=25.0)
        assert not _both(Rectangle, dict(size=(175.0, 175.0)), lattice, min_gap=25.01)

    @pytest.mark.parametrize("min_gap", [0.0, 1e-7])
    def test_touching_is_not_overlap(self, min_gap):
        # 1e-7 is below the tolerance: overlap must still be found
        lattice = Lattice.rectangular(0.7, 0.7)
        if min_gap == 0.0:
            assert _both(Rectangle, dict(size=(0.7, 0.3)), lattice, min_gap=min_gap)
        assert not _both(Rectangle, dict(size=(0.71, 0.3)), lattice, min_gap=min_gap)

    @pytest.mark.parametrize("axis", ["x", "y"])
    def test_bar(self, axis):
        params = dict(width=300.0, axis=axis)
        assert _both(Bar, params, SQUARE, min_gap=100.0)
        assert not _both(Bar, params, SQUARE, min_gap=100.01)

    def test_layout(self):
        domain = Rectangle((50.0, 50.0), (100.0, 100.0))
        source = ParametricSource(Rectangle, {"size": (10.1, 10.1)})
        for dx, min_gap, ok in ((15.4, 5.3, True), (15.4, 5.31, False),
                                (10.1, 0.0, True), (10.0, 0.0, False)):
            points = [(20.3, 50.0), (20.3 + dx, 50.0)]
            scene = ShapeSet([Rectangle(p, (10.1, 10.1)) for p in points])
            assert (LayoutAnalyzer(min_gap=min_gap).check(Layout(domain, scene)) == []) == ok
            gen = LayoutGenerator(LayoutConfig(min_gap=min_gap), ExplicitSites(points), source)
            assert len(gen.generate(domain).layouts[0].shapes) == (2 if ok else 1)


class TestFarCopies:
    def test_long_shape_on_hexagonal_lattice(self):
        # The copy 2*a2 - a1 is 346 away in y, so shapes 375 long overlap it.
        lattice, params = Lattice.hexagonal(200.0), dict(size=(50.0, 375.0))
        assert UnitCellAnalyzer().metrics(
            UnitCell(lattice, Rectangle(O, (50.0, 375.0)))).min_gap == 0.0
        assert not _both(Rectangle, params, lattice, min_gap=0.0)
        assert not _both(Rectangle, params, lattice, min_gap=5.0)

    def test_shapes_many_cells_apart(self):
        # 3 cells and 60 apart, so the nearest image is 60 - 20 away
        cell = UnitCell(Lattice.rectangular(100.0, 100.0),
                        Rectangle(O, (20.0, 20.0)) | Rectangle((340.0, 0.0), (20.0, 20.0)))
        assert UnitCellAnalyzer().metrics(cell).min_gap == pytest.approx(20.0)

    def test_empty_shape_is_ignored(self):
        nothing = Difference(Rectangle(O, (5.0, 5.0)), Rectangle(O, (9.0, 9.0)))
        cell = UnitCell(Lattice.rectangular(100.0, 100.0), Ellipse(O, (20.0, 20.0)) | nothing)
        assert UnitCellAnalyzer().metrics(cell).min_gap == pytest.approx(80.0, abs=1e-3)


def test_generator_rejects_bar_on_hexagonal_lattice():
    source = ParametricSource(Bar, {"width": 50.0}, allow_infinite=True)
    report = UnitCellGenerator(UnitCellConfig(), ExplicitSites([(0.0, 0.0)]), source) \
        .generate(Lattice.hexagonal(200.0)).report
    assert report.failure_reasons == {"infinite_shape_needs_rectangular_lattice": 1}
