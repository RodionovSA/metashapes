# metashapes/generators/config.py
# SamplerConfig: how random shapes are drawn. UnitCellConfig: how unit cells are built.

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

__all__ = ["SamplerConfig", "UnitCellConfig"]


def _check_non_negative(obj, *names: str) -> None:
    for name in names:
        v = getattr(obj, name)
        if v is not None and v < 0:
            raise ValueError(f"{name} must be >= 0")


@dataclass(slots=True)
class SamplerConfig:
    """Settings for the random shapes drawn by ``SamplerSource``.

    ``allowed_shapes`` are primitive names (empty: every registered one),
    picked with ``shape_weights`` (missing names weigh 1). Per shape name,
    ``fixed_shape_params`` pins constructor arguments and
    ``shape_param_ranges`` narrows their sampling ranges.
    ``min_shape_size`` and ``min_feature_size`` bound the sampled sizes
    from below.
    """
    allowed_shapes: tuple[str, ...] = ()
    shape_weights: dict[str, float] = field(default_factory=dict)
    fixed_shape_params: dict[str, dict[str, object]] = field(default_factory=dict)
    shape_param_ranges: dict[str, dict[str, tuple[float, float]]] = field(default_factory=dict)
    min_shape_size: float | None = None
    min_feature_size: float | None = None
    max_tries_per_shape: int = 100

    def __post_init__(self) -> None:
        if self.max_tries_per_shape < 1:
            raise ValueError("max_tries_per_shape must be >= 1")
        if any(v < 0 for v in self.shape_weights.values()):
            raise ValueError("shape_weights values must be >= 0")
        _check_non_negative(self, "min_shape_size", "min_feature_size")


@dataclass(slots=True)
class UnitCellConfig:
    """Settings for :class:`~metashapes.generators.UnitCellGenerator`.

    The periodic counterpart of ``LayoutConfig``; fields with the same name
    mean the same thing.

    Number of shapes:
        ``target_num_shapes`` (exact) or ``num_shapes_range`` (inclusive,
        drawn per cell), and/or ``target_fill_fraction``. A cell that cannot
        reach its target is rejected. With no target, every site of an
        exhaustible ``Sites`` must be filled, and random sites are packed
        until ``max_consecutive_failures`` candidates in a row are rejected
        (this needs ``min_gap``).

    Constraints on every shape:
        ``min_gap`` to the other shapes and to all periodic images, its own
        included (``None``: shapes may overlap and merge; ``0.0``: touching
        allowed, overlap not), ``min_feature_size`` and ``min_shape_size``
        (bbox side). Shapes may cross the cell boundary: they wrap around.

    Lattice size (applied to the lattice passed to ``generate()``):
        ``fixed_lattice_L`` / ``lattice_L_range`` scale both vectors
        together, preserving the lattice shape. ``fixed_lattice_Lx/Ly`` /
        ``lattice_Lx/Ly_range`` scale each vector on its own (rectangular
        lattices). The uniform fields take priority.
    """
    seed: int | None = None
    target_count: int = 1                       # unit cells per batch

    # number of shapes
    target_num_shapes: int | None = None
    num_shapes_range: tuple[int, int] | None = None
    target_fill_fraction: float | None = None

    # retries
    max_consecutive_failures: int = 100
    max_tries_per_site: int = 10
    max_tries_per_cell: int = 100

    # constraints
    min_gap: float | None = None
    min_feature_size: float | None = None
    min_shape_size: float | None = None

    # lattice size
    fixed_lattice_L: float | None = None
    lattice_L_range: tuple[float, float] | None = None
    fixed_lattice_Lx: float | None = None
    fixed_lattice_Ly: float | None = None
    lattice_Lx_range: tuple[float, float] | None = None
    lattice_Ly_range: tuple[float, float] | None = None

    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("target_count", "max_consecutive_failures",
                     "max_tries_per_site", "max_tries_per_cell"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1")
        if self.target_num_shapes is not None and self.target_num_shapes < 1:
            raise ValueError("target_num_shapes must be >= 1")
        if self.num_shapes_range is not None:
            if self.target_num_shapes is not None:
                raise ValueError("set target_num_shapes or num_shapes_range, not both")
            lo, hi = self.num_shapes_range
            if not 1 <= lo <= hi:
                raise ValueError("num_shapes_range must be (lo, hi) with 1 <= lo <= hi")
        if self.target_fill_fraction is not None and not 0 < self.target_fill_fraction <= 1:
            raise ValueError("target_fill_fraction must be in (0, 1]")
        _check_non_negative(self, "min_gap", "min_feature_size", "min_shape_size")
        for name in ("fixed_lattice_L", "fixed_lattice_Lx", "fixed_lattice_Ly"):
            v = getattr(self, name)
            if v is not None and v <= 0:
                raise ValueError(f"{name} must be > 0")
        for name in ("lattice_L_range", "lattice_Lx_range", "lattice_Ly_range"):
            r = getattr(self, name)
            if r is not None and not 0 < r[0] <= r[1]:
                raise ValueError(f"{name} must be (lo, hi) with 0 < lo <= hi")
