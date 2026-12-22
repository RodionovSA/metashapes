# metashapes/generators/unit_cell.py
# UnitCellGenerator: sites (where) x sources (what) x constraints, periodic.

from __future__ import annotations

import math
import random
from dataclasses import asdict
from datetime import datetime
from typing import Iterator

import torch
from shapely.affinity import translate
from shapely.geometry.base import BaseGeometry

from metashapes.lattice.basis import Lattice
from metashapes.lattice.unit_cell import UnitCell
from metashapes.shape.base import Shape

from .config import UnitCellConfig
from .placement import (
    Rejected, check_feature_size, draw_atom, place, solid_geometry, too_close,
)
from .report import GenerationBatchResult, GenerationReport
from .sites import Sites
from .sources import AtomSource, SamplerSource
from .validator import UnitCellValidator

__all__ = ["UnitCellGenerator"]


class _PeriodicIndex:
    """Shapes placed so far, with min-gap queries over all lattice images."""

    def __init__(self, lattice: Lattice):
        A = lattice.matrix.detach().to(torch.float64).cpu()
        self._A = A.tolist()
        self._inv = torch.linalg.inv(A).tolist()
        # Range of lattice offsets searched along an axis on which a shape is
        # infinite: any position there is equivalent, so one period is enough.
        self._period = [abs(row[0]) + abs(row[1]) for row in self._A]
        self._placed: list[tuple[BaseGeometry, tuple[bool, bool]]] = []

    def insert(self, geom: BaseGeometry, infinite: tuple[bool, bool]) -> None:
        self._placed.append((geom, infinite))

    def conflicts(self, geom: BaseGeometry, infinite: tuple[bool, bool], min_gap: float) -> bool:
        """True if ``geom`` is closer than ``min_gap`` to one of its own
        images, or to a placed shape or any image of one."""
        for ox, oy in self._offsets(geom, geom, infinite, infinite, min_gap):
            if self._is_identity(ox, oy, infinite):
                continue
            if too_close(geom, translate(geom, ox, oy), min_gap):
                return True
        for other, other_inf in self._placed:
            for ox, oy in self._offsets(geom, other, infinite, other_inf, min_gap):
                if too_close(geom, translate(other, ox, oy), min_gap):
                    return True
        return False

    def _is_identity(self, ox: float, oy: float, infinite: tuple[bool, bool]) -> bool:
        """Does this offset map the shape onto itself? Besides the zero
        offset, that is any shift along an axis on which it is infinite."""
        return all(inf or abs(o) < 1e-6 * p
                   for o, inf, p in zip((ox, oy), infinite, self._period))

    def _offsets(self, a: BaseGeometry, b: BaseGeometry, a_inf, b_inf,
                 pad: float) -> Iterator[tuple[float, float]]:
        """Lattice offsets that bring ``b``'s bbox within ``pad`` of ``a``'s."""
        ab, bb = a.bounds, b.bounds
        box = []
        for k in (0, 1):
            if a_inf[k] or b_inf[k]:
                box.append((-self._period[k], self._period[k]))
            else:
                tol = pad + 1e-9 * self._period[k]
                box.append((ab[k] - bb[k + 2] - tol, ab[k + 2] - bb[k] + tol))
        (x0, x1), (y0, y1) = box
        ranges = []
        for p, q in self._inv:
            f = [p * x + q * y for x in (x0, x1) for y in (y0, y1)]
            ranges.append(range(math.floor(min(f)), math.ceil(max(f)) + 1))
        (a1x, a2x), (a1y, a2y) = self._A
        for i in ranges[0]:
            for j in ranges[1]:
                ox, oy = i * a1x + j * a2x, i * a1y + j * a2y
                if x0 <= ox <= x1 and y0 <= oy <= y1:
                    yield ox, oy


def _combine(shapes: list[Shape]) -> Shape:
    scene = shapes[0]
    for other in shapes[1:]:
        scene = scene.union(other)
    return scene


class UnitCellGenerator:
    """Builds periodic unit cells by offering atoms from ``source`` at ``sites``.

    The periodic counterpart of ``LayoutGenerator``, taking the same sites
    and sources. For every candidate site the source produces an atom, which
    is moved to the site and checked against the constraints in ``config``.
    Shapes may cross the cell boundary, since they wrap around, and
    ``min_gap`` is measured to all periodic images.

    Random cells::

        UnitCellGenerator(UnitCellConfig(num_shapes_range=(1, 3), min_gap=10.0),
                          RandomSites(), SamplerSource(SamplerConfig()))

    A deterministic cell::

        UnitCellGenerator(UnitCellConfig(),
                          ExplicitSites([(0.5, 0.5)], fractional=True),
                          ParametricSource(Rectangle, {"size": (200.0, 100.0)}))

    A cell that misses its target, or has an unfilled site when no target is
    set, is rejected and retried up to ``max_tries_per_cell`` times. If
    nothing in the setup is random it is tried only once, as a retry would
    fail the same way. One ``random.Random(config.seed)`` drives the lattice
    size, shape count, sites and source in a fixed order, so the same seed
    reproduces the same batch.

    Parameters
    ----------
    config : UnitCellConfig
    sites : Sites
        Where candidates go (``RandomSites``, ``ExplicitSites``, ...).
    source : AtomSource
        What goes there (``SamplerSource``, ``ParametricSource``, ...).
    validator : UnitCellValidator, optional
        Whole-cell acceptance test, run last.
    """

    def __init__(self, config: UnitCellConfig, sites: Sites, source: AtomSource,
                 validator: UnitCellValidator | None = None):
        if (not sites.exhaustible and config.min_gap is None
                and config.target_num_shapes is None and config.num_shapes_range is None
                and config.target_fill_fraction is None):
            raise ValueError(
                "random sites need target_num_shapes, num_shapes_range, "
                "target_fill_fraction or min_gap, otherwise generation never stops")
        self.config = config
        self.sites = sites
        self.source = source
        self.validator = validator
        self._rng = random.Random(config.seed)

    # --- public API ---------------------------------------------------------
    def generate(self, lattice: Lattice) -> GenerationBatchResult:
        cfg = self.config
        cells: list[UnitCell] = []
        stats: list[dict] = []
        failure_reasons: dict[str, int] = {}
        site_rejections: dict[str, int] = {}
        attempts = 0
        for _ in range(cfg.target_count):
            for _ in range(self._max_tries()):
                attempts += 1
                cell, reason, st = self._attempt(lattice)
                for k, v in st["rejections"].items():
                    site_rejections[k] = site_rejections.get(k, 0) + v
                if reason is None:
                    cells.append(cell)
                    stats.append(st)
                    break
                failure_reasons[reason] = failure_reasons.get(reason, 0) + 1

        ranges: dict[str, tuple[float, float]] = {}
        if stats:
            n = [s["n_shapes"] for s in stats]
            f = [s["fill_fraction"] for s in stats]
            ranges = {"num_shapes": (min(n), max(n)), "fill_fraction": (min(f), max(f))}
        metadata = {
            "generator": type(self).__name__,
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "sites": type(self.sites).__name__,
            "source": type(self.source).__name__,
            "lattice": {"a1": lattice.a1.tolist(), "a2": lattice.a2.tolist()},
            "config": asdict(cfg),
            "site_rejections": site_rejections,
            "unit_cells": stats,
        }
        if isinstance(self.source, SamplerSource):
            metadata["sampler_config"] = asdict(self.source.config)
        report = GenerationReport(
            requested=cfg.target_count,
            generated=len(cells),
            failed=cfg.target_count - len(cells),
            total_attempts=attempts,
            failure_reasons=failure_reasons,
            parameter_ranges=ranges,
            metadata=metadata,
        )
        return GenerationBatchResult(unit_cells=cells, report=report)

    def generate_one(self, lattice: Lattice) -> UnitCell:
        """One unit cell, retried up to ``max_tries_per_cell`` times.

        Raises ``RuntimeError`` listing the reasons if every attempt fails.
        """
        reasons: dict[str, int] = {}
        for _ in range(self._max_tries()):
            cell, reason, _ = self._attempt(lattice)
            if reason is None:
                return cell
            reasons[reason] = reasons.get(reason, 0) + 1
        raise RuntimeError(f"unit cell generation failed: {reasons}")

    # --- one cell -----------------------------------------------------------
    def _max_tries(self) -> int:
        cfg = self.config
        random_lattice = any((cfg.lattice_L_range, cfg.lattice_Lx_range, cfg.lattice_Ly_range))
        if (self.sites.deterministic and self.source.deterministic
                and cfg.num_shapes_range is None and not random_lattice):
            return 1
        return cfg.max_tries_per_cell

    def _attempt(self, base_lattice: Lattice) -> tuple[UnitCell | None, str | None, dict]:
        cfg = self.config
        lattice = self._sample_lattice(base_lattice)
        cell_area = lattice.cell_area.item()
        source = self.source.for_lattice(lattice)
        target_n = cfg.target_num_shapes
        if cfg.num_shapes_range is not None:
            target_n = self._rng.randint(*cfg.num_shapes_range)
        has_target = target_n is not None or cfg.target_fill_fraction is not None

        index = _PeriodicIndex(lattice)
        placed: list[Shape] = []
        area = 0.0
        # Summed areas are the fill only for finite shapes that don't overlap.
        summable = cfg.min_gap is not None
        rejections: dict[str, int] = {}
        sites_tried = 0
        consecutive = 0
        exhaustible = self.sites.exhaustible
        tries = 1 if (source.deterministic or not exhaustible) else cfg.max_tries_per_site

        def fill() -> float:
            if not placed:
                return 0.0
            if summable:
                return area / cell_area
            return UnitCell(lattice, _combine(placed)).to_shapely().area / cell_area

        def failed(reason: str):
            return None, reason, {"rejections": rejections}

        reached = False
        for x, y in self.sites.cell_candidates(lattice, self._rng):
            sites_tried += 1
            reason = None
            for _ in range(tries):
                try:
                    atom, geom, atom_area, infinite = self._candidate(source, x, y, index)
                except Rejected as r:
                    reason = str(r)
                    rejections[reason] = rejections.get(reason, 0) + 1
                    continue
                placed.append(atom)
                index.insert(geom, infinite)
                area += atom_area
                summable = summable and not any(infinite)
                reason = None
                break
            if reason is None:
                consecutive = 0
                # the first target reached ends the cell, as in LayoutGenerator
                if ((target_n is not None and len(placed) >= target_n)
                        or (cfg.target_fill_fraction is not None
                            and fill() >= cfg.target_fill_fraction)):
                    reached = True
                    break
                continue
            # A source may leave a site empty on purpose ("no_source");
            # any other unfilled site makes a target-less cell incomplete.
            if exhaustible and not has_target and reason != "no_source":
                return failed(reason)
            consecutive += 1
            if not exhaustible and consecutive >= cfg.max_consecutive_failures:
                break

        if has_target and not reached:
            return failed("target_not_reached")
        if not placed:
            return failed("empty")
        cell = UnitCell(lattice, _combine(placed))
        if self.validator is not None:
            reason = self.validator.validate(cell)
            if reason is not None:
                return failed(reason)
        return cell, None, {
            "n_shapes": len(placed),
            "fill_fraction": float(fill()),
            "sites_tried": sites_tried,
            "rejections": rejections,
        }

    def _candidate(self, source: AtomSource, x: float, y: float, index: _PeriodicIndex):
        cfg = self.config
        placed = place(draw_atom(source, x, y, self._rng), x, y)
        (x0, y0), (x1, y1) = placed.bounds()
        infinite = (math.isinf(x0) or math.isinf(x1), math.isinf(y0) or math.isinf(y1))
        check_feature_size(placed, cfg.min_feature_size)
        geom, area = solid_geometry(placed, cfg.min_shape_size)
        if cfg.min_gap is not None and index.conflicts(geom, infinite, cfg.min_gap):
            raise Rejected("gap_violation")
        return placed, geom, area, infinite

    def _sample_lattice(self, lattice: Lattice) -> Lattice:
        """The lattice rescaled as set by the config's lattice size fields."""
        cfg = self.config

        def size(fixed, rng_range):
            if fixed is not None:
                return fixed
            if rng_range is not None:
                return self._rng.uniform(*rng_range)
            return None

        L = size(cfg.fixed_lattice_L, cfg.lattice_L_range)
        if L is not None:
            scale = L / lattice.a1.norm().item()
            return Lattice(lattice.a1 * scale, lattice.a2 * scale)
        Lx = size(cfg.fixed_lattice_Lx, cfg.lattice_Lx_range)
        Ly = size(cfg.fixed_lattice_Ly, cfg.lattice_Ly_range)
        if Lx is None and Ly is None:
            return lattice
        a1 = lattice.a1 if Lx is None else lattice.a1 * (Lx / lattice.a1.norm().item())
        a2 = lattice.a2 if Ly is None else lattice.a2 * (Ly / lattice.a2.norm().item())
        return Lattice(a1, a2)
