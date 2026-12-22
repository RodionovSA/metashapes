# tests/shape/test_lshape.py

import numpy as np
import pytest
import shapely
import torch

from metashapes.adapters.shapely import shape_to_shapely
from metashapes.shape import LShape, Shape, make_learnable

CASES = {
    "sharp": dict(length=(100.0, 60.0), width=20.0),
    "tall": dict(length=(50.0, 110.0), width=15.0, outer_corner_radius=5.0),
    "inner": dict(length=(80.0, 80.0), width=20.0, inner_corner_radius=30.0),
    "both": dict(length=(100.0, 70.0), width=24.0, outer_corner_radius=8.0, inner_corner_radius=12.0),
    # radii use up the whole shorter arm
    "full": dict(length=(100.0, 60.0), width=30.0, outer_corner_radius=14.0, inner_corner_radius=16.0),
    "thick": dict(length=(100.0, 60.0), width=50.0, outer_corner_radius=2.0),
}


def make(name):
    return LShape(center=(3.0, -2.0), angle=25.0, **CASES[name]).to(torch.float64)


@pytest.fixture(params=list(CASES))
def shape(request):
    return make(request.param)


def test_orientation():
    s = LShape(center=(0.0, 0.0), length=(100.0, 60.0), width=20.0)
    x = torch.tensor([-40.0, 40.0, -40.0, 40.0, 0.0])
    y = torch.tensor([-20.0, -20.0, 20.0, 20.0, 0.0])
    assert (s.sdf(x, y) < 0).tolist() == [True, True, True, False, False]


def test_sdf_is_exact_distance(shape):
    poly = shape_to_shapely(shape, tolerance=1e-4)
    pts = np.random.default_rng(0).uniform(-80, 80, (4000, 2))
    p = shapely.points(pts)
    want = shapely.distance(poly.boundary, p) * np.where(shapely.contains(poly, p), -1, 1)
    got = shape.sdf(torch.tensor(pts[:, 0]), torch.tensor(pts[:, 1])).numpy()
    np.testing.assert_allclose(got, want, atol=1e-3)


@pytest.mark.parametrize("name, area", [
    ("sharp", 100 * 20 + 40 * 20),
    ("both", 100 * 24 + 46 * 24 + (1 - np.pi / 4) * (12**2 - 5 * 8**2)),
])
def test_shapely_area(name, area):
    g = shape_to_shapely(make(name), tolerance=1e-4)
    assert g.geom_type == "Polygon" and g.is_valid and not g.interiors
    assert g.area == pytest.approx(area, rel=1e-4)


def test_bounds_and_feature_size(shape):
    (x0, y0), (x1, y1) = shape.bounds()
    assert shapely.box(x0, y0, x1, y1).buffer(1e-9).contains(shape_to_shapely(shape))
    assert shape.min_feature_size == shape.width.item()
    s = LShape(center=(1.0, 2.0), length=(10.0, 6.0), width=2.0, angle=90.0)
    np.testing.assert_allclose(np.ravel(s.bounds()), [-2, -3, 4, 7], atol=1e-5)


@pytest.mark.parametrize("params, match", [
    (dict(length=(10.0, 0.0), width=1.0), "length"),
    (dict(length=(10.0, 5.0), width=0.0), "width"),
    (dict(length=(10.0, 5.0), width=6.0), "width"),
    (dict(length=(10.0, 5.0), width=2.0, outer_corner_radius=-1.0), "outer_corner_radius"),
    (dict(length=(10.0, 5.0), width=2.0, outer_corner_radius=1.0), "outer_corner_radius"),
    (dict(length=(10.0, 5.0), width=4.5, outer_corner_radius=1.0), "outer_corner_radius"),
    (dict(length=(10.0, 5.0), width=2.0, inner_corner_radius=-1.0), "inner_corner_radius"),
    (dict(length=(10.0, 5.0), width=2.0, inner_corner_radius=3.5), "inner_corner_radius"),
])
def test_invalid_params(params, match):
    with pytest.raises(ValueError, match=match):
        LShape(center=(0.0, 0.0), **params)


@pytest.mark.parametrize("drift", [
    dict(length=(30.0, 100.0)), dict(length=(-1.0, 100.0)), dict(width=500.0), dict(width=-3.0),
    dict(outer_corner_radius=99.0), dict(inner_corner_radius=99.0), dict(inner_corner_radius=-1.0)])
def test_projection_restores_valid_params(drift):
    s = make("both")
    for n, v in drift.items():
        getattr(s, n).copy_(torch.tensor(v))
    s._project()
    s._project()
    LShape(**{n: b for n, b in s.named_buffers()})      # the constructor accepts them
    assert torch.isfinite(s.sdf(torch.linspace(-50, 50, 11), torch.zeros(11))).all()


def test_projection_leaves_valid_shapes_alone(shape):
    before = {n: b.clone() for n, b in shape.named_buffers()}
    shape._project()
    assert all(torch.equal(b, before[n]) for n, b in shape.named_buffers())


def test_gradients(shape):
    make_learnable(shape)
    x, y = torch.meshgrid(*[torch.linspace(-60, 60, 41, dtype=torch.float64)] * 2, indexing="ij")
    (torch.sigmoid(-shape.sdf(x, y)) + torch.sigmoid(-shape.sdf(x + 100, y))).sum().backward()
    for n, p in shape.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), n
    assert shape.width.grad.abs() > 0 and (shape.length.grad.abs() > 0).all()


def test_parametric_round_trip(shape):
    back = Shape.from_parametric(shape.to_parametric())
    assert type(back) is LShape and back.to_parametric() == shape.float().to_parametric()
