# tests/shape/test_gradients.py
# Gradient values of the junctions and the shapes with a hole: autograd
# against central differences, and finite values at the singular points.

import itertools

import pytest
import torch

from metashapes.lattice import Lattice, UnitCell
from metashapes.shape import (Cross, Egg, Ellipse, EllipseFrame, Frame, LShape, RectRing, Ring, TShape,
                              make_learnable)

_J = dict(width=20.0, outer_corner_radius=6.0, inner_corner_radius=9.0)
_H = dict(outer_size=(100.0, 70.0), inner_size=(56.0, 34.0))
CASES = {
    **{f"{c.__name__}-{k}": (c, dict(length=v, **_J)) for c in (Cross, TShape, LShape)
       for k, v in (("one", 90.0), ("pair", (100.0, 64.0)))},
    "Ring": (Ring, _H),
    "Ring-circle": (Ring, dict(outer_size=(80.0, 80.0), inner_size=(40.0, 40.0))),
    "RectRing": (RectRing, dict(**_H, outer_corner_radius=15.0)),
    "Frame": (Frame, dict(**_H, outer_corner_radius=15.0, inner_corner_radius=8.0)),
    "EllipseFrame": (EllipseFrame, dict(**_H, inner_corner_radius=8.0)),
}


def make(name, dtype=torch.float64, angle=25.0, center=(3.0, -2.0), **override):
    cls, params = CASES[name]
    s = cls(center=center, angle=angle, **{**params, **override}).to(dtype)
    make_learnable(s)
    return s


def central_differences(shape, f, h):
    """{param: d f() / d param}, shape (*f().shape, param.numel())."""
    out = {}
    for name, p in shape.named_parameters():
        flat, cols = p.data.view(-1), []
        for i in range(flat.numel()):
            v = flat[i].item()
            vals = []
            for d in (h, -h):
                flat[i] = v + d
                with torch.no_grad():
                    vals.append(f().clone())
            flat[i] = v
            cols.append((vals[0] - vals[1]) / (2 * h))
        out[name] = torch.stack(cols, -1)
    return out


@pytest.mark.parametrize("name", list(CASES))
def test_sdf_gradients_match_finite_differences(name):
    s = make(name)
    gen = torch.Generator().manual_seed(0)
    x, y = (torch.rand(2, 300, dtype=torch.float64, generator=gen) - 0.5) * 150
    x.requires_grad_(), y.requires_grad_()

    def f():
        return s.sdf(x, y)

    # one-sided slopes differ where the nearest boundary point jumps: skip
    # the few points whose difference quotient depends on the step
    fine, coarse = (central_differences(s, f, h) for h in (1e-5, 1e-3))
    ok = torch.stack([((fine[n] - coarse[n]).abs() < 1e-3).all(-1) for n in fine]).all(0)
    assert ok.float().mean() > 0.95

    params = dict(s.named_parameters())
    used = {n: False for n in params}
    d = f()
    for i in ok.nonzero()[:, 0].tolist():
        grads = torch.autograd.grad(d[i], [x, y, *params.values()], retain_graph=True)
        for n, g in zip(params, grads[2:]):
            torch.testing.assert_close(g.reshape(-1), fine[n][i], rtol=0, atol=1e-4,
                                       msg=lambda m: f"{n} at point {i}: {m}")
            used[n] |= bool(g.abs().max() > 1e-3)
        # a true distance has unit slope
        assert torch.hypot(grads[0][i], grads[1][i]).item() == pytest.approx(1.0, abs=1e-3)
    if name == "Ring-circle":
        assert not used.pop("angle")        # rotating a circle does nothing
    assert all(used.values()), used


@pytest.mark.parametrize("name", list(CASES))
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("sharp", [False, True])
def test_gradients_finite_at_singular_points(name, dtype, sharp):
    override = {k: 0.0 for k in CASES[name][1] if "radius" in k} if sharp else {}
    s = make(name, dtype, angle=0.0, center=(0.0, 0.0), **override)
    p = {n: v.detach() for n, v in s.named_parameters()}
    # box edges, corners, arc centers, fillet ends and the shape's own center
    coords = [{0.0}, {0.0}]
    for axis in (0, 1):
        for size in ("length", "outer_size", "inner_size"):
            if size in p:
                half = 0.5 * p[size].expand(2)[axis].item()
                offsets = [0.0]
                if "width" in p:
                    offsets += [0.5 * p["width"].item(), p["width"].item()]
                radii = [0.0] + [p[r].item() for r in p if "radius" in r]
                coords[axis] |= {half - o + sg * r for o in offsets for r in radii
                                 for sg in (-1, 1)}
        if "width" in p:
            hw = 0.5 * p["width"].item()
            coords[axis] |= {hw, hw + p["inner_corner_radius"].item()}
        coords[axis] |= {-c for c in coords[axis]}
    pts = torch.tensor(list(itertools.product(*map(sorted, coords))), dtype=dtype)
    x, y = pts[:, 0].clone().requires_grad_(), pts[:, 1].clone().requires_grad_()
    s.sdf(x, y).sum().backward()
    for n, g in [("x", x.grad), ("y", y.grad), *((n, q.grad) for n, q in s.named_parameters())]:
        assert torch.isfinite(g).all(), n


@pytest.mark.parametrize("name", list(CASES))
def test_soft_mask_gradients_match_finite_differences(name):
    # the way an optimizer sees it; the shape crosses the cell boundary
    s = make(name, center=(10.0, 40.0))
    cell = UnitCell(Lattice.rectangular(140.0, 130.0).to(torch.float64), s)
    target = torch.linspace(0, 1, 48 * 48, dtype=torch.float64).reshape(48, 48)

    def loss():
        return ((cell.mask(48, 48, soft=True, softness=4.0) - target) ** 2).sum()

    want = central_differences(s, loss, 1e-4)
    loss().backward()
    for n, p in s.named_parameters():
        torch.testing.assert_close(p.grad.reshape(-1), want[n], rtol=1e-3, atol=1e-4,
                                   msg=lambda m: f"{n}: {m}")


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("b", [80.0, 80.004, 80.02])        # either side of the circle branch
def test_circle_can_become_elliptical(dtype, b):
    """d sdf / d (a, b) of a circle depends on the direction. Finite
    differences can't check this: small steps stay in the circle branch."""
    s = Ellipse(center=(0.0, 0.0), axes=(80.0, b)).to(dtype)
    make_learnable(s)
    for r in (20.0, 39.0, 41.0, 70.0):
        for phi in torch.linspace(0, 3, 13, dtype=dtype):
            g, = torch.autograd.grad(s.sdf(r * phi.cos(), r * phi.sin()), s.axes)
            want = -0.5 * torch.stack([phi.cos() ** 2, phi.sin() ** 2])
            torch.testing.assert_close(g, want, rtol=0, atol=5e-3)


@pytest.mark.parametrize("shape, name", [
    (Ellipse(center=(0.0, 0.0), axes=(80.0, 80.0)), "axes"),
    (Ring(center=(0.0, 0.0), outer_size=(80.0, 80.0), inner_size=(40.0, 40.0)), "outer_size"),
    (Ring(center=(0.0, 0.0), outer_size=(80.0, 80.0), inner_size=(40.0, 40.0)), "inner_size"),
    (Egg(center=(0.0, 0.0), width=80.0, height=80.0), "width"),
])
def test_circle_axis_gradient_is_directional(shape, name):
    # on the x axis only the x size matters, on the y axis only the y size
    make_learnable(shape)
    r = 21.0 if name == "inner_size" else 41.0
    sign = 1.0 if name == "inner_size" else -1.0
    p = getattr(shape, name)
    for x, y, want in ((r, 0.0, (1.0, 0.0)), (0.0, r, (0.0, 1.0))):
        g, = torch.autograd.grad(shape.sdf(torch.tensor(x), torch.tensor(y)), p)
        want = sign * 0.5 * torch.tensor(want)
        torch.testing.assert_close(g.reshape(-1), want[:p.numel()], rtol=0, atol=5e-3)
