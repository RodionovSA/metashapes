# tests/generators/test_sweep.py

import numpy as np
import pytest

from metashapes import Lattice
from metashapes.adapters.yaml import load_batch_result, save_batch_result
from metashapes.generators import (
    ExplicitSites, ParametricSource, UnitCellConfig, UnitCellGenerator, sweep,
)
from metashapes.layout import LatticeSites, LayoutBatchResult, LayoutConfig, LayoutGenerator
from metashapes.shape import Rectangle


def _cell(p):
    gen = UnitCellGenerator(UnitCellConfig(min_gap=40.0),
                            ExplicitSites([(0.5, 0.5)], fractional=True),
                            ParametricSource(Rectangle, {"size": (p["w"], p["h"])}))
    return gen.generate(Lattice.rectangular(p["L"], p["L"]))


def _size(cell):
    (x0, y0), (x1, y1) = cell.scene.bounds()
    return x1 - x0, y1 - y0


def test_grid_order_and_bookkeeping():
    batch = sweep(_cell, {"L": [400.0, 500.0], "w": [100.0, 380.0], "h": [100.0, 200.0]})
    entries = batch.report.metadata["sweep"]
    assert [tuple(e["params"].values()) for e in entries[:3]] == [
        (400.0, 100.0, 100.0), (400.0, 100.0, 200.0), (400.0, 380.0, 100.0)]
    assert (batch.report.requested, batch.report.generated, batch.report.failed) == (8, 6, 2)
    for e in entries:
        p = e["params"]
        if p["L"] == 400.0 and p["w"] == 380.0:
            assert e["indices"] == [] and e["failure_reasons"] == {"gap_violation": 1}
        else:
            (i,) = e["indices"]
            assert _size(batch.unit_cells[i]) == pytest.approx((p["w"], p["h"]))


def test_explicit_parameter_sets():
    sets = [{"L": 400.0, "w": 100.0, "h": 50.0}, {"L": 600.0, "w": 90.0, "h": 80.0}]
    batch = sweep(_cell, sets)
    assert [e["params"] for e in batch.report.metadata["sweep"]] == sets
    assert len(batch.unit_cells) == 2


def test_single_set_and_empty():
    assert len(sweep(_cell, [{"L": 400.0, "w": 9.0, "h": 9.0}]).report.metadata["sweep"]) == 1
    with pytest.raises(ValueError):
        sweep(_cell, [])


def test_numpy_values_survive_yaml(tmp_path):
    batch = sweep(_cell, {"L": [400], "w": np.linspace(100, 200, 3), "h": np.array([50, 60])})
    save_batch_result(tmp_path / "s.yaml", batch)
    loaded = load_batch_result(tmp_path / "s.yaml")
    assert len(loaded.unit_cells) == 6
    assert loaded.report.metadata["sweep"] == batch.report.metadata["sweep"]
    assert batch.unit_cells[0].mask(16, 16).sum() > 0


def test_layouts():
    domain = Rectangle(center=(0.0, 0.0), size=(400.0, 400.0))

    def run(p):
        return LayoutGenerator(LayoutConfig(), LatticeSites(Lattice.rectangular(p["pitch"], 100.0)),
                               ParametricSource(Rectangle, {"size": (20.0, 20.0)})).generate(domain)
    batch = sweep(run, {"pitch": [50.0, 100.0]})
    assert isinstance(batch, LayoutBatchResult)
    assert len(batch.layouts[0].shapes) > len(batch.layouts[1].shapes)
    assert [e["indices"] for e in batch.report.metadata["sweep"]] == [[0], [1]]
