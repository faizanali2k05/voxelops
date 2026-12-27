# voxelops

[![Crates.io](https://img.shields.io/crates/v/voxelops.svg)](https://crates.io/crates/voxelops)
[![Documentation](https://docs.rs/voxelops/badge.svg)](https://docs.rs/voxelops)
[![CI](https://github.com/faizanali2k05/voxelops/actions/workflows/ci.yml/badge.svg)](https://github.com/faizanali2k05/voxelops/actions/workflows/ci.yml)
[![License](https://img.shields.io/crates/l/voxelops.svg)](#license)

Processing of dense 3D voxel grids for **scientific and medical data** — MRI/CT
volumes, microscopy stacks, and simulation output — rather than game rendering.

Zero dependencies, `#![forbid(unsafe_code)]`, MSRV 1.75.

## Features

- **`VoxelGrid<T>`** — a dense 3D grid carrying physical `spacing` and `origin`
  metadata, so results stay in real-world units (mm, µm, …).
- **Thresholding** — segment a volume into a binary `Mask` with `threshold`.
- **Binary morphology** — `erode`, `dilate`, `open`, and `close` on masks using
  a 6-connected (face-adjacent) structuring element by default; choose 18- or
  26-connectivity with the `_with` methods.
- **Connected components** — deterministic labels, foreground counts and bounding boxes.
- **Checked construction** — dimensions, allocation and physical geometry validation.
- **Mutable grid access** — `get_mut`, `as_mut_slice`, `into_vec` and `map`.
- **Surface extraction** — `to_mesh` emits an indexed triangle mesh of the
  boundary surface with interior faces culled, deduplicated vertices, and
  outward-facing winding; export to Wavefront OBJ with `to_obj` or stream to a
  writer with `write_obj`.
- **Measurement** — `Mesh::try_surface_area` and `Mask::physical_volume` in
  physical units.

## Installation

```sh
cargo add voxelops
```

Or add it to your `Cargo.toml`:

```toml
[dependencies]
voxelops = "0.1.1"
```

## Quick start

```rust
use voxelops::VoxelGrid;

// An 8x8x8 volume with a bright 4x4x4 cube in the middle.
let mut vol = VoxelGrid::filled([8, 8, 8], 0.0f32);
for z in 2..6 {
    for y in 2..6 {
        for x in 2..6 {
            vol[[x, y, z]] = 100.0;
        }
    }
}

// Segment, then clean up small holes.
let mask = vol.threshold(50.0).close();
assert_eq!(mask.count(), 4 * 4 * 4);

// Extract the boundary surface and export it.
let mesh = mask.to_mesh();
assert_eq!(mesh.triangles.len(), 6 * 4 * 4 * 2);
std::fs::write("surface.obj", mesh.to_obj()).unwrap();
```

## Physical coordinates

A grid indexed in voxels can carry the scanner geometry it came from. Meshes
are emitted in those physical coordinates, so `surface_area` is directly
meaningful:

```rust
use voxelops::VoxelGrid;

let mut mask = VoxelGrid::filled([64, 64, 40], false)
    .with_spacing([0.5, 0.5, 1.2]) // anisotropic slices, in mm
    .with_origin([-16.0, -16.0, 0.0]);

mask[[10, 10, 10]] = true;
let area_mm2 = mask.try_to_mesh().unwrap().try_surface_area().unwrap();
let volume_mm3 = mask.physical_volume().unwrap();
```

## Checked construction and connected components

```rust
use voxelops::{Connectivity, Mask};

let mut mask = Mask::try_filled([5, 5, 5], false)
    .unwrap()
    .try_with_spacing([0.5, 0.5, 1.0])
    .unwrap();

mask[[1, 1, 1]] = true;
mask[[2, 2, 2]] = true;

let face_connected = mask.connected_components(Connectivity::Six);
assert_eq!(face_connected.components.len(), 2);

let corner_connected = mask.connected_components(Connectivity::TwentySix);
assert_eq!(corner_connected.components.len(), 1);
assert_eq!(corner_connected.components[0].voxel_count, 2);
assert_eq!(corner_connected.components[0].min, [1, 1, 1]);
assert_eq!(corner_connected.components[0].max_exclusive, [3, 3, 3]);

let expanded = mask.dilate_with(Connectivity::Eighteen);
assert!(expanded.count() > mask.count());
```

Labels use zero for background and positive integers in x-fastest seed order.
Bounds are inclusive at the minimum and exclusive at the maximum.

`try_filled` and `try_from_vec` report invalid dimensions and reservation
errors rather than allowing a dimension product to overflow. Use
`try_with_spacing`, `try_with_origin`, and `validate_geometry` for finite
positive spacing and finite physical endpoints. The original builder methods
remain available, but are unchecked until a checked geometry operation.

## Streaming mesh export

```rust,no_run
use voxelops::Mask;
use std::fs::File;
use std::io::{BufWriter, Write};

let mask = Mask::filled([2, 2, 2], true);
let mesh = mask.try_to_mesh().unwrap();
let mut writer = BufWriter::new(File::create("surface.obj").unwrap());
mesh.write_obj(&mut writer).unwrap();
writer.flush().unwrap();
```

The checked mesh API rejects invalid geometry or unrepresentable vertex
indices. For meshes constructed directly using public fields, `Mesh::validate`
checks vertex coordinates and triangle references before measurement/export.

## Examples

Run the bundled example, which writes a `sphere.obj` you can open in any 3D
viewer:

```sh
cargo run --example segment_and_export
```

## Conventions

- Voxel data is stored **x-fastest** (row-major over `[z][y][x]`); `as_slice`
  exposes it in that order for zero-copy interop with existing readers.
- Indexing uses `grid[[x, y, z]]`. Use `get` or `get_mut` for bounds-checked access. Indexing invalid coordinates
  panics in both debug and release builds.
- Erosion treats out-of-bounds as background, so voxels touching the grid
  boundary always erode. Closing can also remove boundary foreground because
  dilation is clipped to the finite volume.
- Mesh vertices sit on **grid corners**, not voxel centres: a single voxel
  produces a closed cube of 8 vertices and 12 triangles.

## Tests and benchmarks

```sh
cargo test --locked
cargo test --release --locked
cargo bench --bench operations --locked
```

The benchmark reports timings for thresholding, morphology, component labeling
and boundary extraction on a synthetic 64³ volume. No dependency is required.

## Scope and roadmap

This is a research and general-purpose processing library, **not a validated
clinical tool**. Geometry models axis-aligned grids with positive spacing; it
does not interpret DICOM orientation matrices, account for rotation, or guarantee
that extreme floating-point coordinates distinguish every voxel corner. The
mesh is blocky boundary-face geometry and is not guaranteed manifold when
voxels meet at edges or corners. Planned: smooth isosurfaces (marching cubes),
distance transforms, and richer spatial operations.

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE) or
  <https://www.apache.org/licenses/LICENSE-2.0>)
- MIT license ([LICENSE-MIT](LICENSE-MIT) or
  <https://opensource.org/licenses/MIT>)

at your option.

### Contribution

Unless you explicitly state otherwise, any contribution intentionally submitted
for inclusion in the work by you, as defined in the Apache-2.0 license, shall be
dual licensed as above, without any additional terms or conditions.
