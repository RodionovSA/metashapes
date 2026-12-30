# tests/layout/test_reference_layouts.py
# Seeded layouts must stay the same across refactors. The reference file was
# written before sites and sources became shared with unit cells; the
# "random_all_shapes" case was redone when RegularPolygonSampler began to draw
# down to the true width limit.

import json
import math
from pathlib import Path

import pytest

from metashapes import Lattice
from metashapes.layout import (
    ExplicitSites, LatticeSites, LayoutConfig, LayoutGenerator, ParametricSource,
    RandomSites, Regions, SamplerConfig, SamplerSource,
)
from metashapes.shape import Ellipse, Rectangle

REFERENCE = json.loads((Path(__file__).parent / "data" / "reference_layouts.json").read_text())


def _sampler(**kw):
    return SamplerSource(SamplerConfig(min_feature_size=20.0, **kw), atom_box=(100.0, 100.0))


# every finite shape registered when the reference was written, in registry order;
# pinned so that adding a primitive does not change the random draws
ALL_SHAPES = (
    "Rectangle", "IsoscelesTrapezoid", "ConvexQuad", "Ellipse",
    "Egg", "Stadium", "RegularPolygon", "Triangle",
    "Star", "Cross", "TShape",
)
MIX = _sampler(allowed_shapes=("Rectangle", "Ellipse", "Cross"), shape_weights={"Cross": 3.0})
FIELD = ParametricSource(Ellipse, {"axes": lambda x, y: (40 + x / 20, 50.0), "angle": 30.0})

CASES = {
    "random": (dict(seed=3, target_num_shapes=25, min_gap=10.0, min_feature_size=22.0,
                    target_count=2), RandomSites(), MIX),
    "random_all_shapes": (dict(seed=4, target_fill_fraction=0.2, min_gap=5.0, edge_margin=10.0),
                          RandomSites(), _sampler(allowed_shapes=ALL_SHAPES)),
    "saturated": (dict(seed=5, min_gap=20.0, max_consecutive_failures=30, min_shape_size=30.0),
                  RandomSites(batch=64), MIX),
    "jitter": (dict(seed=6, min_gap=8.0), LatticeSites(Lattice.hexagonal(110.0), jitter=9.0), MIX),
    "parametric": (dict(seed=7, min_gap=5.0),
                   LatticeSites(Lattice.rectangular(70.0, 60.0), origin=(5.0, 5.0)), FIELD),
    "regions": (dict(seed=8), LatticeSites(Lattice.rectangular(120.0, 120.0)),
                Regions([(Rectangle(center=(-150.0, 0.0), size=(300.0, 500.0)), FIELD)],
                        default=MIX)),
    "explicit_overlap": (dict(seed=9), ExplicitSites([(0, 0), (20, 0), (290, 0), (100, 100)]),
                         FIELD),
}


def _assert_same(a, b, path=""):
    if isinstance(b, dict):
        assert set(a) == set(b), path
        for k in b:
            _assert_same(a[k], b[k], f"{path}.{k}")
    elif isinstance(b, list):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _assert_same(x, y, f"{path}[{i}]")
    elif isinstance(b, float):
        assert math.isclose(a, b, rel_tol=1e-4, abs_tol=1e-3), path
    else:
        assert a == b, path


@pytest.mark.parametrize("name", list(CASES))
def test_matches_reference(name):
    cfg, sites, source = CASES[name]
    domain = Rectangle(center=(0.0, 0.0), size=(600.0, 500.0))
    batch = LayoutGenerator(LayoutConfig(**cfg), sites, source).generate(domain)
    ref = REFERENCE[name]
    _assert_same([lay.to_parametric() for lay in batch.layouts], ref["layouts"])
    _assert_same(batch.report.metadata["layouts"], ref["meta"]["layouts"])
    _assert_same(batch.report.metadata["site_rejections"], ref["meta"]["site_rejections"])
    assert batch.report.total_attempts == ref["attempts"]
