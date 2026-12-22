# metashapes/generators/sweep.py
# sweep(): run a generator once per parameter set, for unit cells or layouts.

from __future__ import annotations

import itertools
from typing import Any, Callable, Iterable, Mapping, Sequence

__all__ = ["sweep"]


def _plain(value):
    """NumPy / torch values as plain Python ones, so reports serialize."""
    return value.tolist() if hasattr(value, "tolist") else value


def sweep(fn: Callable[[dict[str, Any]], Any],
          params: Mapping[str, Sequence] | Iterable[Mapping[str, Any]]):
    """Call ``fn(p)`` for every parameter set ``p`` and merge the results.

    Parameters
    ----------
    fn : callable
        Takes one parameter dict and returns a batch result, normally
        ``some_generator.generate(...)``. Unit-cell and layout generators
        both work, but not mixed in one sweep.
    params : dict or iterable of dicts
        ``{"L": [400, 500], "w": [100, 150, 200]}`` runs the full grid, the
        last name varying fastest. An iterable of dicts runs exactly those
        sets, in order.

    Returns
    -------
    The merged batch result (same type as ``fn`` returns).
    ``report.metadata["sweep"]`` has one entry per parameter set: its
    ``params``, the ``indices`` of its items in the merged list (empty if it
    failed) and its ``failure_reasons``.

    Example::

        def cell(p):
            gen = UnitCellGenerator(
                UnitCellConfig(min_gap=40.0),
                ExplicitSites([(0.5, 0.5)], fractional=True),
                ParametricSource(Rectangle, {"size": (p["w"], p["h"])}))
            return gen.generate(Lattice.rectangular(p["L"], p["L"]))

        batch = sweep(cell, {"L": [400, 500], "w": [100, 200], "h": [100, 200]})
    """
    if isinstance(params, Mapping):
        names = list(params)
        points = [dict(zip(names, values))
                  for values in itertools.product(*(list(params[n]) for n in names))]
    else:
        points = [dict(p) for p in params]
    if not points:
        raise ValueError("sweep needs at least one parameter set")

    results, entries, start = [], [], 0
    for p in points:
        result = fn(dict(p))
        results.append(result)
        n = result.report.generated
        entries.append({
            "params": {k: _plain(v) for k, v in p.items()},
            "indices": list(range(start, start + n)),
            "failure_reasons": dict(result.report.failure_reasons),
        })
        start += n
    merged = type(results[0]).merge(*results)
    merged.report.metadata = {**merged.report.metadata, "sweep": entries}
    return merged
