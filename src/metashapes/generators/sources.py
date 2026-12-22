# metashapes/generators/sources.py
# Atom sources: *what* shape goes at a site, in a layout or a unit cell.

from __future__ import annotations

import copy
import inspect
import math
from abc import ABC, abstractmethod
from typing import Any, Callable, Sequence

from metashapes.generators.config import SamplerConfig
from metashapes.generators.registry import SHAPE_SAMPLER_REGISTRY
import metashapes.generators.samplers  # noqa: F401  (registers the samplers)
from metashapes.lattice.basis import Lattice
from metashapes.shape.base import Shape, is_empty_bounds
from metashapes.shape.primitives import Bar
from metashapes.shape.registry import SHAPE_REGISTRY
from metashapes.shape.transforms import Translate

__all__ = ["AtomSource", "SamplerSource", "ParametricSource", "Regions"]

# Primitives with infinite extent: usable in unit cells, not as layout atoms.
_INFINITE = (Bar,)


class AtomSource(ABC):
    """Produces the atom for a site.

    ``atom(x, y, rng)`` returns a shape centred at the origin (the generator
    translates it to the site), or ``None`` to leave the site empty.
    Infeasible samples may raise ``RuntimeError``/``ValueError``; the
    generator records the message as a rejection reason.

    ``deterministic`` sources return the same atom for the same site, so
    the generator doesn't retry a rejected site with them.
    """
    deterministic: bool = False

    @abstractmethod
    def atom(self, x: float, y: float, rng) -> Shape | None:
        raise NotImplementedError

    def for_lattice(self, lattice: Lattice) -> "AtomSource":
        """The source to use in a unit cell with this lattice."""
        return self


def _check_finite(shape_cls: type[Shape], allow_infinite: bool) -> None:
    if issubclass(shape_cls, _INFINITE) and not allow_infinite:
        raise ValueError(
            f"{shape_cls.__name__} has infinite extent and cannot be a layout atom "
            f"(for unit cells, pass allow_infinite=True)")


def _recentre(shape: Shape, allow_infinite: bool = False) -> Shape:
    b = shape.bounds()
    if is_empty_bounds(b):
        return shape
    (x0, y0), (x1, y1) = b
    if not allow_infinite and not all(math.isfinite(v) for v in (x0, y0, x1, y1)):
        raise ValueError("infinite_extent")

    def shift(lo, hi):      # nothing to centre along an infinite axis
        return -0.5 * (lo + hi) if math.isfinite(lo) and math.isfinite(hi) else 0.0
    return Translate(shape, shift(x0, x1), shift(y0, y1))


class SamplerSource(AtomSource):
    """Random atoms from the per-primitive samplers.

    Each sampler is called with a small rectangular *reference box*
    (``atom_box``, the meta-atom scale), which sets its default size ranges.
    Layouts require it; in a unit cell it defaults to the cell itself. The
    result is recentred on its bbox centre, so a sampled ``center`` (or a
    ``Bar``'s ``offset``) has no effect: the site decides the position.

    With an empty ``allowed_shapes`` every registered primitive is used.
    ``Bar`` (infinite extent) only takes part with ``allow_infinite=True``,
    which is for unit cells.
    """

    def __init__(self, atom_config: SamplerConfig, atom_box: tuple[float, float] | None = None,
                 *, allow_infinite: bool = False):
        self.config = atom_config
        self.atom_box = None
        self.lattice = None
        self.allow_infinite = bool(allow_infinite)
        if atom_box is not None:
            w, h = float(atom_box[0]), float(atom_box[1])
            if not (w > 0 and h > 0):
                raise ValueError("atom_box must be positive")
            self.atom_box = (w, h)
            self.lattice = Lattice.rectangular(w, h)
        allowed = list(atom_config.allowed_shapes)
        for name in allowed:
            if name not in SHAPE_SAMPLER_REGISTRY:
                raise ValueError(f"No sampler registered for shape '{name}'")
            _check_finite(SHAPE_SAMPLER_REGISTRY[name].shape_class, self.allow_infinite)
        if not allowed:
            allowed = [n for n, s in SHAPE_SAMPLER_REGISTRY.items()
                       if self.allow_infinite or not issubclass(s.shape_class, _INFINITE)]
        self.names = allowed
        weights = [atom_config.shape_weights.get(n, 1.0) for n in allowed]
        if atom_config.shape_weights and all(wt == 0 for wt in weights):
            raise ValueError("At least one shape weight must be > 0")
        self.weights = weights if atom_config.shape_weights else None

    def for_lattice(self, lattice):
        if self.atom_box is not None:
            return self
        bound = copy.copy(self)
        bound.lattice = lattice
        return bound

    def atom(self, x, y, rng):
        if self.lattice is None:
            raise TypeError("SamplerSource needs atom_box=(w, h) in a layout")
        if self.weights is None:
            name = rng.choice(self.names)
        else:
            name = rng.choices(self.names, weights=self.weights, k=1)[0]
        shape = SHAPE_SAMPLER_REGISTRY[name].sample(rng, self.lattice, self.config)
        return _recentre(shape, self.allow_infinite)


class ParametricSource(AtomSource):
    """Field-driven atoms: shape parameters as functions of position.

    ``params`` maps constructor arguments to constants or to callables
    ``f(x, y)`` evaluated at the site, e.g.
    ``ParametricSource(Ellipse, {"axes": lambda x, y: (r(x, y),) * 2})``.
    If the shape takes a ``center`` (or a ``Bar`` its ``offset``) and none is
    given, it is zero, so the site lands on the shape's own centre. ``Bar``
    needs ``allow_infinite=True``, which is for unit cells.
    """

    def __init__(self, shape_cls: type[Shape] | str, params: dict[str, Any],
                 *, deterministic: bool = True, allow_infinite: bool = False):
        if isinstance(shape_cls, str):
            try:
                shape_cls = SHAPE_REGISTRY[shape_cls]
            except KeyError as e:
                raise ValueError(f"Unknown shape type: {shape_cls}") from e
        _check_finite(shape_cls, allow_infinite)
        self.shape_cls = shape_cls
        self.params = dict(params)
        self.deterministic = bool(deterministic)
        sig = inspect.signature(shape_cls.__init__).parameters
        self._needs_center = "center" in sig and "center" not in self.params
        self._needs_offset = issubclass(shape_cls, Bar) and "offset" not in self.params

    def atom(self, x, y, rng):
        kw = {k: (v(x, y) if callable(v) else v) for k, v in self.params.items()}
        if self._needs_center:
            kw["center"] = (0.0, 0.0)
        if self._needs_offset:
            kw["offset"] = 0.0
        return self.shape_cls(**kw)


class Regions(AtomSource):
    """Different sources in different sub-areas of the domain or unit cell.

    ``regions`` is a list of ``(region, source)``; the first region with
    ``region.sdf(x, y) <= 0`` decides. Sites in no region use ``default``,
    or stay empty if it is ``None``.
    """

    def __init__(self, regions: Sequence[tuple[Shape, AtomSource]],
                 default: AtomSource | None = None):
        self.regions = list(regions)
        self.default = default
        sources = [s for _, s in self.regions] + ([default] if default is not None else [])
        self.deterministic = all(s.deterministic for s in sources)

    def for_lattice(self, lattice):
        return Regions([(r, s.for_lattice(lattice)) for r, s in self.regions],
                       None if self.default is None else self.default.for_lattice(lattice))

    def source_at(self, x: float, y: float) -> AtomSource | None:
        import torch
        for region, source in self.regions:
            with torch.no_grad():
                d = region.sdf(torch.tensor(float(x)), torch.tensor(float(y)))
            if d.item() <= 0:
                return source
        return self.default

    def atom(self, x, y, rng):
        source = self.source_at(x, y)
        return None if source is None else source.atom(x, y, rng)
