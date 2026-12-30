# Metashapes — Developer Guide

## Overview

Python library for 2D shape management in metasurface design workflows. Core idea: shapes are defined analytically via **Signed Distance Functions (SDF)**, making them differentiable (PyTorch-backed) and composable via boolean operations. Shapes live in a `UnitCell` with a `Lattice` defining periodicity.

## Running Tests

```bash
source .venv/bin/activate
pytest tests/
```
> Uses uv for environment management. See pyproject.toml for setup.


## Repository Structure

```
src/metashapes/          # src-layout; imported as `metashapes`
  shape/
    base.py          # Shape base class (SDF, bounds, boolean operators)
    boolean.py       # Union, Intersection, Difference
    transforms.py    # Translate, Rotate, Scale
    shapeset.py      # ShapeSet — flat, spatially indexed union of many atoms (layout scenes)
    spatial.py       # SpatialHash — torch-side uniform grid index used by ShapeSet
    learnable.py     # make_learnable() — post-hoc buffer -> nn.Parameter conversion
    registry.py      # register_shape() — name registry for serialization
    utils.py         # register() param helper, _to_local_coords()
    primitives/
      quads.py       # Rectangle, ConvexQuad, IsoscelesTrapezoid
      ovals.py       # Ellipse, Egg, Stadium
      polygons.py    # RegularPolygon, Triangle, Star
      junctions.py   # Cross, TShape, LShape
      stripes.py     # Bar — 1D-infinite, spans the cell along one axis
      rings.py       # Ring, RectRing, Frame, EllipseFrame — outline with one concentric hole

src/sdflib/              # ALL SDF math lives here (one file per primitives file)
  quads.py ovals.py polygons.py junctions.py stripes.py rings.py
                     # <Name>SDF(params) -> f(x, y), in the shape's local (unrotated, centered) frame

src/metashapes/
  lattice/
    basis.py         # Lattice — 2D periodic basis vectors
    unit_cell.py     # UnitCell — lattice + shape, periodic SDF sampling
    grid.py          # fractional_grid(), cartesian_grid()

  generators/
                     # sites (where) x source (what) x constraints; shared with layout/
    unit_cell.py     # UnitCellGenerator — periodic; counterpart of LayoutGenerator
    config.py        # UnitCellConfig, SamplerConfig (random shape settings for SamplerSource)
    sites.py         # LatticeSites, RandomSites, ExplicitSites — where candidates go
    sources.py       # SamplerSource, ParametricSource, Regions — what atom goes there
    placement.py     # Placement steps shared by UnitCellGenerator and LayoutGenerator
    sweep.py         # sweep() — run a generator per parameter set, merge the results
    validator.py     # UnitCellValidator (gap/feature size checks)
    report.py        # GenerationBatchResult, GenerationReport
    registry.py      # register_shape_sampler() — sampler registry
    samplers/        # One file per primitive family
      base.py        # ShapeSampler ABC
      utils.py       # lattice_inner_bounds(), resolve_param()

  adapters/
    shapely/
      dispatch.py    # shape_to_shapely() — isinstance dispatch entry point
      quads.py ovals.py polygons.py junctions.py stripes.py rings.py   # per-primitive converters
      booleans.py transforms.py    # recursive converters for composite nodes
      helpers.py     # as_float(), round_corners(), remove_holes()
      raster.py      # shapely_to_numpy()
    yaml.py          # YAML serialization / deserialization (unit cells and layouts)
    npz.py           # Columnar .npz save/load for large layouts

  layout/            # Non-periodic layouts (see docs/layout_design.md); nothing else imports it
    layout.py        # Layout — domain + ShapeSet, rasterize/mask/tiles, checks, containment_penalty
    config.py        # LayoutConfig
    generator.py     # LayoutGenerator, LayoutBatchResult, LayoutValidator
    spatial.py       # GeometryHash — incremental Shapely index for generation
    analysis.py      # LayoutAnalyzer, LayoutMetrics

  gds/               # GDS export via gdstk (optional extra `gds`; see docs/gds_design.md)
    convert.py       # Units (coord_unit/unit/precision), Shapely -> gdstk polygons (holes, scaling)
    cells.py         # shape_to_gdstk, unit_cell_to_cell, layout_to_cell (clip, dedupe, workers)
    assembly.py      # GDSAssembly — place layouts/arrays, footprints, check(), write_gds; save_gds

  geometry.py        # Tolerant size/gap comparisons, PeriodicIndex (search over lattice images);
                     # used by generators and analyzers so both reach the same verdict
  analysis.py        # UnitCellAnalyzer — fill factor, gap, feature size metrics
  transform.py       # OBSOLETE interop helpers (Shapely ↔ NumPy ↔ gdstk ↔ KLayout); kept, not used.
                     # Don't build on it or assume it is correct/fast — GDS export lives in gds/

tests/
  shape/             # Per-primitive shape tests
  lattice/           # Basis and UnitCell tests
  adapters/          # Shapely + YAML adapter tests
  generators/        # Generator tests
  layout/            # Layout rendering, generation, analysis tests
  gds/               # GDS conversion, cells, assembly tests (skipped without gdstk)
  test_analysis.py   # UnitCellAnalyzer tests
  test_geometry.py   # Size/gap limits, generator vs analyzer agreement
```

## Key Modules

| Module | Purpose |
|--------|---------|
| `shape/base.py` | `Shape` — all primitives subclass this; defines `sdf()`, `bounds()`, boolean operators |
| `lattice/unit_cell.py` | `UnitCell` — composes a `Lattice` and a `Shape` into a periodic structure |
| `lattice/basis.py` | `Lattice` — holds `a1`, `a2` basis vectors; handles fractional↔Cartesian coords |
| `generators/unit_cell.py` | `UnitCellGenerator` — sites × sources × constraints, gaps checked against periodic images |
| `generators/config.py` | `UnitCellConfig` — target count, shape count, min gap/feature, lattice size, seed; `SamplerConfig` — allowed shapes and parameter ranges |
| `generators/sites.py`, `generators/sources.py` | Where shapes go and what they are; shared by unit cells and layouts, re-exported by `metashapes.layout` |
| `generators/sweep.py` | `sweep()` — deterministic parameter sweeps for either generator |
| `generators/validator.py` | `UnitCellValidator` — rejects cells that violate geometric constraints |
| `analysis.py` | `UnitCellAnalyzer` — fill factor, min gap, min feature size via Shapely |
| `adapters/shapely/` | Converts any `Shape` tree to `shapely.Polygon` for analysis and export |
| `adapters/shapely/dispatch.py` | `shape_to_shapely()` — isinstance dispatch entry point every adapter question routes through |
| `adapters/yaml.py` | Save/load lists of `UnitCell` / `Layout` to YAML |
| `shape/shapeset.py` | `ShapeSet` — atoms evaluated via spatial index; per-call `halo` (default `inf` = exact) |
| `layout/layout.py` | `Layout` — non-periodic counterpart of `UnitCell`; renders `scene ∩ domain` |
| `layout/generator.py` | `LayoutGenerator` — sites × sources × constraints (containment, gap, feature) |
| `gds/assembly.py` | `GDSAssembly` — chip of placed Layouts / UnitCell arrays; overlap & spacing checks; writes GDS |
| `shape/registry.py` | `register_shape()` — name registry for serialization |
| `generators/registry.py` | `register_shape_sampler()` — sampler registry |

## Notes

- Several files exist as placeholders or are kept for future use — treat unfamiliar files carefully before modifying.
- SDF convention: negative inside the shape, positive outside.
- Shapes are `nn.Module` subclasses so parameters are differentiable by default.
- All 17 primitives have both a Shapely converter (`dispatch.py`) and a sampler. Samplers register
  via `@register_shape_sampler` when their module is imported, so `SHAPE_SAMPLER_REGISTRY` — not
  `__all__` in `generators/samplers/__init__.py` — is the source of truth for what
  `SamplerSource` can emit (`Bar` only with `allow_infinite=True`, for unit cells).
- `min_feature_size` uses **full** dimensions (e.g. Ellipse: min full axis, Egg: `min(width, height)`,
  Stadium: full width), matching how samplers compare against `config.min_feature_size`. Don't
  return half-axes/radii — samplers would then emit shapes the generator rejects. Shapes with a
  hole (`rings.py`) use the smaller of the thinnest wall and the narrowest hole dimension.

- Compare sizes and gaps with their limits through `geometry.py`, not with a bare `<`: float32
  parameters make a value meant to equal the limit miss it slightly.
- `RegularPolygon` and `ConvexQuad` report their width as `min_feature_size`; `Triangle` reports the
  smaller inscribed-circle diameter on purpose.
- `Bar` is only allowed on rectangular lattices; `UnitCell` raises otherwise.

## New Shape Primitive Addition

New shape primitives are added regularly. Follow this process every time.

**Before starting — ask the user if any of these are missing:**
- Full description of the shape and all its geometric parameters.
- Which primitives file it belongs to (e.g. `quads.py`, `ovals.py`) or whether a new file is needed.

**Design constraint:**
- **All SDF math lives in `src/sdflib/`**, never inline in a shape class. Each primitive gets a
  `<Name>SDF(params) -> f(x, y)` factory in the matching `sdflib/<file>.py`, working in local
  coordinates (centered, unrotated); the shape's `sdf()` only calls `_project()`, converts to local
  coords with `_to_local_coords()`, and delegates. Shared helpers (e.g. `_ellipse_closest_point`)
  go in sdflib too.
- Shapes with corners **must** include a `corner_radius` parameter for optional corner smoothing.
  Exception: shapes with both convex and concave corners needing two independent radii (e.g.
  `Cross`, `TShape`, `LShape`, `Star`) use `outer_corner_radius`/`inner_corner_radius` instead — this is an
  intentional, documented deviation from the single-`corner_radius` convention, not an oversight.
- `sdf()` must be differentiable and free of data-dependent Python control flow: no `if tensor:`,
  no `.item()` used to decide which branch runs, no data-dependent Python loop over a per-point
  condition. Express branches with `torch.where`/masking so both sides are evaluated as ordinary
  tensor ops — this keeps `sdf()` traceable (`torch.compile`, `vmap`) and avoids a `.item()`
  forcing a GPU→CPU sync on every call. Exception: an `.item()`/`if tensor:` used only to `raise`
  a clear construction-time-unreachable validation error (not to select a different SDF value) is
  fine — replacing a clear exception with silent NaN production to satisfy this rule would be a
  worse outcome, not a better one.

**Known, deliberate exclusions** (not oversights — don't re-propose these without new information):
- Shape parameters are **not** re-validated after construction via a raised error — but most
  primitives now implement `_project()` (called at the top of `sdf()`/`bounds()`/
  `min_feature_size`) to clamp drifted parameters back into their valid range in place, so an
  optimizer step doesn't need to keep them there itself. `shape_to_shapely()` calls
  `Shape.project_tree()` (projects every node, skipping ones without `_project`) before
  converting, since the converters read raw parameters. Every primitive in `quads.py`,
  `stripes.py`, `junctions.py`, `polygons.py`, and `rings.py` has one; `ovals.py` (`Ellipse`, `Egg`,
  `Stadium`) is the current gap.
- Dtype is **not** threaded through constructors — everything defaults to float32 at construction
  time, same as before. Getting a different dtype (e.g. float64) is the caller's job via
  `.to(dtype=...)` on the constructed `Shape`/`Lattice`/`UnitCell`, the same pattern already used
  for device placement.

**Implementation checklist (all five are required):**
1. SDF function → `src/sdflib/<file>.py`
2. Shape class → `src/metashapes/shape/primitives/<file>.py` (delegates `sdf()` to step 1)
3. Shapely adapter → `src/metashapes/adapters/shapely/<file>.py`. Every curve must take its
   segment count from `arc_quad_segs(radius, default)` (helpers.py) so `shape_to_shapely(..., tolerance=)`
   — used by GDS export — bounds the chord error; add the primitive to `tests/adapters/test_shapely_tolerance.py`.
4. Parameter sampler → `src/metashapes/generators/samplers/<file>.py`
5. Tests → `tests/shape/`, `tests/adapters/`, `tests/generators/`

**Validation:** Run `pytest tests/` and confirm all new tests pass before reporting done.
