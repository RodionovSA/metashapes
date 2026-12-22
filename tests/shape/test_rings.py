# tests/shape/test_rings.py
# Ring, RectRing, Frame, EllipseFrame

import numpy as np
import pytest
import torch
from shapely.geometry import Point, Polygon

from metashapes.adapters.shapely import shape_to_shapely
from metashapes.shape import EllipseFrame, Frame, RectRing, Ring, Shape, make_learnable

CASES = {
    "ring": (Ring, dict(outer_size=(100.0, 60.0), inner_size=(50.0, 40.0))),
    # thinnest wall is off-axis: the outer tip is sharper than the hole's
    "ring_sharp": (Ring, dict(outer_size=(100.0, 30.0), inner_size=(90.0, 20.0))),
    "ring_circle": (Ring, dict(outer_size=(80.0, 80.0), inner_size=(50.0, 50.0))),
    "rect_ring": (RectRing, dict(outer_size=(100.0, 60.0), inner_size=(50.0, 50.0))),
    "rect_ring_round": (RectRing, dict(outer_size=(80.0, 80.0), inner_size=(76.0, 70.0),
                                       outer_corner_radius=38.0)),
    "frame": (Frame, dict(outer_size=(100.0, 60.0), inner_size=(70.0, 20.0))),
    # thinnest wall is at the corners
    "frame_round": (Frame, dict(outer_size=(100.0, 80.0), inner_size=(78.0, 58.0),
                                outer_corner_radius=35.0, inner_corner_radius=4.0)),
    "ellipse_frame": (EllipseFrame, dict(outer_size=(100.0, 60.0), inner_size=(60.0, 30.0))),
    "ellipse_frame_round": (EllipseFrame, dict(outer_size=(100.0, 60.0), inner_size=(70.0, 40.0),
                                               inner_corner_radius=15.0)),
}
PLACED = dict(center=(3.0, -2.0), angle=25.0)


def make(name, **override):
    cls, params = CASES[name]
    return cls(**{**PLACED, **params, **override})


@pytest.fixture(params=list(CASES))
def shape(request):
    return make(request.param).to(torch.float64)


def test_sdf_is_exact_distance(shape):
    poly = shape_to_shapely(shape, tolerance=1e-4)
    rng = np.random.default_rng(0)
    pts = rng.uniform(-70, 70, (400, 2))
    want = [poly.boundary.distance(Point(p)) * (-1 if poly.contains(Point(p)) else 1) for p in pts]
    got = shape.sdf(torch.tensor(pts[:, 0]), torch.tensor(pts[:, 1])).numpy()
    np.testing.assert_allclose(got, want, atol=1e-3)


def test_min_feature_size_matches_geometry(shape):
    poly = shape_to_shapely(shape, tolerance=1e-4)
    wall = Polygon(poly.interiors[0]).exterior.distance(poly.exterior)
    hole = shape.inner_size.min().item()
    assert shape.min_feature_size == pytest.approx(min(wall, hole), abs=1e-3)


def test_wall_off_axis():
    s = make("ring_sharp")
    assert s.min_feature_size < 5.0 - 0.1       # both on-axis walls are 5


def test_min_feature_size_limited_by_hole():
    s = Frame(center=(0.0, 0.0), outer_size=(100.0, 100.0), inner_size=(3.0, 20.0))
    assert s.min_feature_size == pytest.approx(3.0)


@pytest.mark.parametrize("scale", [1e-3, 1e3])
def test_min_feature_size_scales(shape, scale):
    big = type(shape)(**{n: (b if n in ("center", "angle") else b * scale)
                         for n, b in shape.named_buffers()})
    assert big.min_feature_size == pytest.approx(shape.min_feature_size * scale, rel=1e-6)


def test_bounds_match_outline(shape):
    (x0, y0), (x1, y1) = shape.bounds()
    got = shape_to_shapely(shape, tolerance=1e-3).bounds
    if hasattr(shape, "outer_corner_radius") and shape.outer_corner_radius > 0:
        assert x0 <= got[0] and y0 <= got[1] and x1 >= got[2] and y1 >= got[3]
    else:
        np.testing.assert_allclose((x0, y0, x1, y1), got, atol=5e-3)


@pytest.mark.parametrize("cls, params, match", [
    (Ring, dict(outer_size=(10.0, 0.0), inner_size=(5.0, 5.0)), "outer_size"),
    (Ring, dict(outer_size=(10.0, 10.0), inner_size=(5.0, -5.0)), "inner_size"),
    (RectRing, dict(outer_size=(10.0, 10.0), inner_size=(5.0, 10.0)), "smaller"),
    (Frame, dict(outer_size=(10.0, 10.0), inner_size=(5.0, 5.0), inner_corner_radius=-1.0),
     "inner_corner_radius"),
    (Frame, dict(outer_size=(10.0, 10.0), inner_size=(9.0, 9.0), outer_corner_radius=5.0), "corners"),
    (EllipseFrame, dict(outer_size=(10.0, 10.0), inner_size=(8.0, 8.0)), "corners"),
])
def test_invalid_params(cls, params, match):
    with pytest.raises(ValueError, match=match):
        cls(center=(0.0, 0.0), **params)


def test_projection_leaves_valid_shapes_alone(shape):
    before = {n: b.clone() for n, b in shape.named_buffers()}
    shape._project()
    for n, b in shape.named_buffers():
        assert torch.equal(b, before[n]), n


@pytest.mark.parametrize("name", list(CASES))
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("drift", [
    (95.0, 55.0), (500.0, 10.0), (500.0, 500.0), (-5.0, 10.0), (99.999, 29.999)])
def test_projection_restores_containment(name, dtype, drift):
    s = make(name).to(dtype)
    s.inner_size.copy_(torch.tensor(drift))
    s._project()
    assert (s.inner_size > 0).all() and s._wall() > 0
    once = s.inner_size.clone()
    s._project()
    assert torch.equal(s.inner_size, once)


def test_gradients_finite_and_optimizer_step(shape):
    make_learnable(shape)
    x, y = torch.meshgrid(*[torch.linspace(-60, 60, 41, dtype=torch.float64)] * 2, indexing="ij")
    opt = torch.optim.SGD(shape.parameters(), lr=1e-3)
    # two evaluations in one graph, as UnitCell does for periodic copies
    loss = (torch.sigmoid(-shape.sdf(x, y)) + torch.sigmoid(-shape.sdf(x + 100, y))).sum()
    loss.backward()
    for n, p in shape.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), n
    assert shape.outer_size.grad.abs().sum() > 0 and shape.inner_size.grad.abs().sum() > 0
    opt.step()
    assert torch.isfinite(shape.sdf(x, y)).all()


def test_parametric_round_trip(shape):
    back = Shape.from_parametric(shape.to_parametric())
    assert type(back) is type(shape)
    for (n, a), (m, b) in zip(shape.named_buffers(), back.named_buffers()):
        assert n == m
        torch.testing.assert_close(a, b, check_dtype=False)
