# tests/shape/test_junction_lengths.py
# Cross, TShape, LShape: one length or a pair, and exact SDFs

import random

import numpy as np
import pytest
import shapely
import torch
from shapely.geometry import box

from metashapes.adapters.shapely import shape_to_shapely
from metashapes.generators import SamplerConfig
from metashapes.generators.registry import SHAPE_SAMPLER_REGISTRY
from metashapes.lattice import Lattice
from metashapes.shape import Cross, LShape, Shape, ShapeSet, TShape, make_learnable

JUNCTIONS = [Cross, TShape, LShape]


def outline(cls, lx, ly, w, ro, ri):
    """The shape built without metashapes: sharp boxes, corners rounded by
    generic buffering."""
    x, y, h = lx / 2, ly / 2, w / 2
    g = {
        Cross: box(-x, -h, x, h) | box(-h, -y, h, y),
        TShape: box(-x, y - w, x, y) | box(-h, -y, h, y),
        LShape: box(-x, -y, x, w - y) | box(-x, -y, w - x, y),
    }[cls]
    if ri:
        g = g.buffer(ri, join_style="mitre", mitre_limit=10).buffer(-ri, quad_segs=256)
    if ro:
        g = g.buffer(-ro, join_style="mitre", mitre_limit=10).buffer(ro, quad_segs=256)
    return g


def room(cls, lx, ly, w):
    return {Cross: (min(lx, ly) - w) / 2, TShape: min((lx - w) / 2, ly - w),
            LShape: min(lx, ly) - w}[cls]


def random_params(cls, rng, equal):
    lx = rng.uniform(60, 120)
    ly = lx if equal else rng.uniform(60, 120)
    w = rng.uniform(0.1, 0.8) * min(lx, ly)
    r = room(cls, lx, ly, w)
    ro = rng.choice([0.0, rng.uniform(0, 0.99 * min(w / 2, r))])
    ri = rng.choice([0.0, rng.uniform(0, 0.99 * (r - ro))])
    return lx, ly, w, ro, ri


@pytest.mark.parametrize("cls", JUNCTIONS)
@pytest.mark.parametrize("equal", [True, False])
def test_sdf_and_polygon_match_independent_outline(cls, equal):
    rng, gen = random.Random(0), np.random.default_rng(0)
    for _ in range(25):
        lx, ly, w, ro, ri = random_params(cls, rng, equal)
        s = cls(center=(0.0, 0.0), length=lx if equal else (lx, ly), width=w,
                outer_corner_radius=ro, inner_corner_radius=ri).to(torch.float64)
        ref = outline(cls, lx, ly, w, ro, ri)
        poly = shape_to_shapely(s, tolerance=1e-3)
        assert poly.is_valid and poly.symmetric_difference(ref).area < 1e-3 * ref.area

        pts = gen.uniform(-80, 80, (1500, 2))
        p = shapely.points(pts)
        want = shapely.distance(ref.boundary, p) * np.where(shapely.contains(ref, p), -1, 1)
        got = s.sdf(torch.tensor(pts[:, 0]), torch.tensor(pts[:, 1])).numpy()
        np.testing.assert_allclose(got, want, atol=2e-3)


@pytest.mark.parametrize("cls", JUNCTIONS)
def test_one_length_equals_equal_pair(cls):
    kw = dict(center=(1.0, 2.0), width=20.0, angle=15.0, outer_corner_radius=4.0,
              inner_corner_radius=10.0)
    a, b = cls(length=90.0, **kw), cls(length=(90.0, 90.0), **kw)
    x, y = torch.meshgrid(*[torch.linspace(-70, 70, 41)] * 2, indexing="ij")
    assert torch.equal(a.sdf(x, y), b.sdf(x, y))
    assert a.bounds() == b.bounds()


@pytest.mark.parametrize("cls", JUNCTIONS)
def test_optimizing_one_length_keeps_arms_equal(cls):
    x, y = torch.meshgrid(*[torch.linspace(-60, 60, 41)] * 2, indexing="ij")
    for length, shape in ((90.0, ()), ((90.0, 90.0), (2,))):
        s = cls(center=(0.0, 0.0), length=length, width=20.0, inner_corner_radius=5.0)
        make_learnable(s)
        # two evaluations in one graph; the loss pulls on the horizontal arm only
        loss = torch.sigmoid(-s.sdf(x, 0.2 * y)).sum() + torch.sigmoid(-s.sdf(x + 100, y)).sum()
        loss.backward()
        torch.optim.SGD(s.parameters(), lr=1e-2).step()
        assert s.length.shape == shape and torch.isfinite(s.length).all()
        lx, ly = s._lengths()
        assert (lx == ly) == (shape == ())


@pytest.mark.parametrize("cls", JUNCTIONS)
def test_invalid_length(cls):
    kw = dict(center=(0.0, 0.0), width=20.0)
    with pytest.raises(ValueError, match="pair"):
        cls(length=(50.0, 60.0, 70.0), **kw)
    with pytest.raises(ValueError, match="width"):
        cls(length=(50.0, 10.0), **kw)


@pytest.mark.parametrize("cls", JUNCTIONS)
def test_projection_fits_radii_to_the_shorter_arm(cls):
    s = cls(center=(0.0, 0.0), length=(100.0, 100.0), width=20.0, outer_corner_radius=9.0,
            inner_corner_radius=20.0)
    s.length.copy_(torch.tensor([100.0, 24.0]))
    s._project()
    s._project()
    cls(**dict(s.named_buffers()))          # the constructor accepts the result


@pytest.mark.parametrize("cls", JUNCTIONS)
def test_mixed_lengths_round_trip(cls, tmp_path):
    from metashapes.adapters.npz import load_layouts_npz, save_layouts_npz
    from metashapes.layout import Layout
    from metashapes.shape import Rectangle
    atoms = [cls(center=(0.0, 0.0), length=90.0, width=20.0),
             cls(center=(150.0, 0.0), length=(90.0, 60.0), width=20.0)]
    lay = Layout(Rectangle(center=(0.0, 0.0), size=(500.0, 500.0)), ShapeSet(atoms))
    save_layouts_npz(tmp_path / "l.npz", lay)
    back = load_layouts_npz(tmp_path / "l.npz")[0]
    assert back.to_parametric() == lay.to_parametric()
    assert Shape.from_parametric(atoms[1].to_parametric()).length.tolist() == [90.0, 60.0]


@pytest.mark.parametrize("cls", JUNCTIONS)
def test_sampler_length_forms(cls):
    name = cls.__name__
    lat = Lattice.rectangular(400.0, 300.0)

    def draw(**cfg):
        rng = random.Random(0)
        return [SHAPE_SAMPLER_REGISTRY[name].sample(rng, lat, SamplerConfig(**cfg))
                for _ in range(50)]

    default_ndim = 1 if cls is LShape else 0
    assert all(s.length.ndim == default_ndim for s in draw())
    for s in draw(shape_param_ranges={name: {"length": (50.0, 90.0)}}):
        assert s.length.ndim == 0 and 50 <= s.length <= 90
    angles = []
    for s in draw(shape_param_ranges={name: {"length": ((100.0, 140.0), (50.0, 90.0))}}):
        lx, ly = s.length.tolist()
        assert 100 <= lx <= 140 and 50 <= ly <= 90
        angles.append(s.angle.item())
    assert max(angles) > 90         # unequal arms: a quarter turn is a different shape
    for s in draw(fixed_shape_params={name: {"length": (120.0, 80.0)}}):
        assert s.length.tolist() == [120.0, 80.0]
