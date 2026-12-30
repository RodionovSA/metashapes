# MetaShapes

**MetaShapes** is a Python library for working with 2D periodic geometries in the context of metasurface design.
It is built on a **Shape + Lattice = UnitCell** model: shapes are defined analytically via Signed Distance Functions (SDFs), making them differentiable and composable via boolean operations. A `UnitCell` pairs a `Lattice` (periodicity) with any `Shape` tree to produce a periodic structure.

The library supports simulation workflows, inverse design, geometry analysis, and fabrication-ready layout generation.

## Features

- **SDF-based primitives** backed by `nn.Module` — differentiable by default, ready for PyTorch-based inverse design
- **Boolean operations** (`|` Union, `&` Intersection, `-` Difference) and transforms (Translate, Rotate, Scale)
- **Rectangular and hexagonal lattices** via `Lattice.rectangular` / `Lattice.hexagonal`
- **Random and deterministic generators** for unit cells and non-periodic layouts, with geometric constraints (min gap, min feature size, fill fraction) and parameter sweeps
- **Analysis**: fill fraction, min gap, min feature size via `UnitCellAnalyzer`
- **Serialization**: YAML save/load; Shapely export; GDS export (via `transform.shapely_to_gdstk`, full adapter coming soon)

## Installation

```bash
pip install git+https://github.com/RodionovSA/Metashapes
```

## Quick Start

```python
from metashapes import UnitCell, Lattice
from metashapes.shape import Rectangle

lattice = Lattice.rectangular(400, 400)
rect = Rectangle(center=(0, 0), size=(100, 60), angle=0.0)
cell = UnitCell(lattice=lattice, scene=rect)

mask = cell.mask(nx=128, ny=128)  # binary mask as torch.Tensor
sdf  = cell.rasterize(nx=128, ny=128)  # signed-distance grid
```

Available primitives: `Rectangle`, `ConvexQuad`, `IsoscelesTrapezoid`, `Ellipse`, `RegularPolygon`, `Cross`, `TShape`, `LShape`, `Bar`, and shapes with a hole: `Ring` (ellipse, elliptical hole), `RectRing` (rectangle, elliptical hole), `Frame` (rectangle, rectangular hole), `EllipseFrame` (ellipse, rectangular hole).

## Boolean Operations

Shapes compose with Python operators:

```python
from metashapes.shape import Ellipse, Rectangle

big  = Ellipse(center=(0, 0), axes=(150, 100))
hole = Rectangle(center=(0, 0), size=(60, 40))
ring = big - hole        # Difference
# also: big | hole  (Union),  big & hole  (Intersection)

cell = UnitCell(lattice=lattice, scene=ring)
```

## Generating Unit Cells

`UnitCellGenerator` combines **sites** (where shapes go), a **source** (which shape goes there) and constraints from `UnitCellConfig`. `LayoutGenerator` in `metashapes.layout` uses the same sites and sources to fill a finite, non-periodic domain.

Random cells:

```python
from metashapes import Lattice
from metashapes.generators import (
    UnitCellGenerator, UnitCellConfig, RandomSites, SamplerSource, SamplerConfig,
)

gen = UnitCellGenerator(
    UnitCellConfig(seed=42, target_count=100, num_shapes_range=(1, 2),
                   min_gap=10.0, lattice_L_range=(300.0, 500.0)),
    sites=RandomSites(),
    source=SamplerSource(SamplerConfig(allowed_shapes=("Rectangle", "Ellipse", "Cross"),
                                       min_feature_size=30.0)),
)
batch = gen.generate(Lattice.rectangular(400, 400))
cells = batch.unit_cells  # list[UnitCell]
```

`min_gap` also applies to periodic images. `None` (the default) lets shapes overlap and merge; `0.0` allows touching only. To use the infinite `Bar`, pass `allow_infinite=True` to the source; it needs a rectangular lattice.

Deterministic cells, here swept over a parameter grid:

```python
from metashapes.generators import ExplicitSites, ParametricSource, sweep
from metashapes.shape import Rectangle

def meta_atom(p):
    gen = UnitCellGenerator(
        UnitCellConfig(min_gap=40.0),
        sites=ExplicitSites([(0.5, 0.5)], fractional=True),  # cell centre
        source=ParametricSource(Rectangle, {"size": (p["w"], p["h"])}),
    )
    return gen.generate(Lattice.rectangular(p["L"], p["L"]))

library = sweep(meta_atom, {"L": [400, 500], "w": [100, 200, 380], "h": [100, 200]})
library.report.metadata["sweep"]  # per parameter set: params, indices of its cells, failure reasons
```

`sweep` also accepts a list of parameter dicts, and works with layout generators.

## Analysis

```python
from metashapes import UnitCellAnalyzer

analyzer = UnitCellAnalyzer(min_gap=10.0, min_feature_size=20.0)
metrics  = analyzer.metrics(cell)
print(metrics.fill_fraction, metrics.min_gap, metrics.min_feature_size)

failures = analyzer.check(cell)   # list of violated constraint strings
```

## YAML Serialization

```python
from metashapes.adapters.yaml import save_unit_cells, load_unit_cells

save_unit_cells("cells.yaml", batch.unit_cells)
cells = load_unit_cells("cells.yaml")
```

## Requirements

- Python 3.9+
- NumPy >= 1.26
- PyTorch >= 2.0
- Shapely >= 2.0
- PyYAML >= 6.0
- gdstk *(optional, for GDS export)*

## License

MIT License. See [LICENSE](LICENSE) for details.
