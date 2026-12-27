//! # voxelops
//!
//! Operations on dense 3D voxel grids, aimed at scientific and medical data
//! (MRI/CT volumes, microscopy, simulation output) rather than game rendering.
//!
//! Features:
//! - [`VoxelGrid<T>`]: a dense grid with physical spacing and origin metadata
//! - [`VoxelGrid::threshold`]: segmentation into a boolean mask
//! - Binary morphology on masks: [`Mask::erode`] / [`Mask::dilate`] /
//!   [`Mask::open`] / [`Mask::close`] (6-connectivity by default, with optional
//!   18- and 26-connectivity via [`Connectivity`])
//! - [`Mask::connected_components`]: label foreground regions and report their
//!   sizes and axis-aligned voxel bounds
//! - Checked grid construction, metadata validation and physical measurements
//! - [`Mask::to_mesh`]: extract a triangle surface mesh (culled boundary
//!   faces) in physical coordinates, exportable to Wavefront OBJ
//!
//! ```
//! use voxelops::VoxelGrid;
//!
//! // An 8x8x8 volume with a bright 4x4x4 cube in the middle.
//! let mut vol = VoxelGrid::filled([8, 8, 8], 0.0f32);
//! for z in 2..6 { for y in 2..6 { for x in 2..6 {
//!     vol[[x, y, z]] = 100.0;
//! }}}
//!
//! let mask = vol.threshold(50.0);
//! assert_eq!(mask.count(), 4 * 4 * 4);
//!
//! let eroded = mask.erode();
//! assert_eq!(eroded.count(), 2 * 2 * 2);
//!
//! let mesh = mask.to_mesh();
//! assert_eq!(mesh.triangles.len(), 6 * 4 * 4 * 2); // 6 cube faces, 16 quads each
//! let obj = mesh.to_obj();
//! assert!(obj.starts_with("v "));
//! ```
//!
//! # Conventions
//!
//! - Voxel data is stored **x-fastest** (row-major over `[z][y][x]`);
//!   [`VoxelGrid::as_slice`] exposes it in that order for interop with existing
//!   volume readers.
//! - Indexing is `grid[[x, y, z]]`; use [`VoxelGrid::get`] for a bounds-checked
//!   [`Option`].
//! - Erosion treats out-of-bounds as background, so voxels touching the grid
//!   boundary always erode.
//! - Mesh vertices sit on **grid corners**, not voxel centres, and are placed
//!   at `origin + index * spacing`. A single voxel therefore yields a closed
//!   cube of 8 vertices and 12 triangles.
//!
//! The crate has no dependencies and forbids `unsafe`. It is a research and
//! general-purpose data-processing library, not a validated clinical tool.

#![deny(missing_docs)]
#![forbid(unsafe_code)]

use std::collections::{HashMap, TryReserveError};
use std::fmt;
use std::io::{self, Write};
use std::ops::{Index, IndexMut};

/// Errors returned by checked grid construction, geometry, and mesh operations.
#[derive(Debug)]
#[non_exhaustive]
pub enum VoxelError {
    /// The number of voxels cannot be represented as a `usize`.
    DimensionOverflow,
    /// The supplied data length does not match the dimensions.
    LengthMismatch {
        /// Required number of values.
        expected: usize,
        /// Supplied number of values.
        actual: usize,
    },
    /// The requested allocation could not be reserved.
    Allocation(TryReserveError),
    /// A spacing value was non-finite or not strictly positive.
    InvalidSpacing {
        /// Axis index (0, 1, or 2).
        axis: usize,
    },
    /// An origin coordinate was not finite.
    InvalidOrigin {
        /// Axis index (0, 1, or 2).
        axis: usize,
    },
    /// A physical grid endpoint was not finite.
    NonFiniteExtent {
        /// Axis index (0, 1, or 2).
        axis: usize,
    },
    /// The mesh has more vertices than its `u32` indices can address.
    TooManyVertices,
    /// A triangle references a missing vertex.
    InvalidMeshIndex {
        /// Triangle index.
        triangle: usize,
        /// Invalid vertex index.
        index: u32,
    },
    /// A mesh vertex contains a non-finite coordinate.
    NonFiniteVertex {
        /// Vertex index.
        vertex: usize,
    },
    /// A volume or surface area could not be represented as a finite `f64`.
    NonFiniteMeasurement,
}

impl fmt::Display for VoxelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DimensionOverflow => write!(f, "voxel dimensions overflow usize"),
            Self::LengthMismatch { expected, actual } => {
                write!(f, "expected {expected} voxels, got {actual}")
            }
            Self::Allocation(error) => write!(f, "voxel allocation failed: {error}"),
            Self::InvalidSpacing { axis } => write!(f, "invalid spacing on axis {axis}"),
            Self::InvalidOrigin { axis } => write!(f, "non-finite origin on axis {axis}"),
            Self::NonFiniteExtent { axis } => write!(f, "non-finite extent on axis {axis}"),
            Self::TooManyVertices => write!(f, "mesh vertex indices exceed u32"),
            Self::InvalidMeshIndex { triangle, index } => {
                write!(f, "triangle {triangle} references missing vertex {index}")
            }
            Self::NonFiniteVertex { vertex } => write!(f, "non-finite vertex {vertex}"),
            Self::NonFiniteMeasurement => write!(f, "non-finite physical measurement"),
        }
    }
}

impl std::error::Error for VoxelError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Allocation(error) => Some(error),
            _ => None,
        }
    }
}

impl From<TryReserveError> for VoxelError {
    fn from(error: TryReserveError) -> Self {
        Self::Allocation(error)
    }
}

fn checked_len(dims: [usize; 3]) -> Result<usize, VoxelError> {
    if dims.contains(&0) {
        return Ok(0);
    }
    dims[0]
        .checked_mul(dims[1])
        .and_then(|n| n.checked_mul(dims[2]))
        .ok_or(VoxelError::DimensionOverflow)
}

/// A dense 3D voxel grid with physical metadata.
///
/// Data is stored in x-fastest (row-major over `[z][y][x]`) order.
/// A zero-length axis produces an empty grid.
#[derive(Clone, Debug, PartialEq)]
pub struct VoxelGrid<T> {
    dims: [usize; 3],
    /// Physical size of one voxel along each axis (e.g. millimetres).
    /// Checked geometry operations require strictly positive finite values.
    pub spacing: [f64; 3],
    /// Physical position of the corner of voxel `[0, 0, 0]`.
    /// Checked geometry operations require finite coordinates.
    pub origin: [f64; 3],
    data: Vec<T>,
}

/// A binary segmentation mask; alias of [`VoxelGrid<bool>`].
pub type Mask = VoxelGrid<bool>;

impl<T: Clone> VoxelGrid<T> {
    /// Creates a grid filled with `value`, using unit spacing and zero origin.
    ///
    /// # Panics
    ///
    /// Panics if the dimensions overflow or the allocation cannot be reserved.
    /// Use [`Self::try_filled`] to handle these errors.
    #[must_use]
    pub fn filled(dims: [usize; 3], value: T) -> Self {
        Self::try_filled(dims, value).expect("invalid or unallocatable voxel grid")
    }

    /// Creates a filled grid, checking the dimension product and allocation.
    ///
    /// # Errors
    ///
    /// Returns a dimension overflow or allocation error on failure.
    pub fn try_filled(dims: [usize; 3], value: T) -> Result<Self, VoxelError> {
        let len = checked_len(dims)?;
        let mut data = Vec::new();
        data.try_reserve_exact(len)?;
        data.resize(len, value);
        Self::try_from_vec(dims, data)
    }
}

impl<T> VoxelGrid<T> {
    /// Creates a grid from raw x-fastest data without copying it.
    /// Returns `None` if dimensions overflow or the data length does not match.
    #[must_use]
    pub fn from_vec(dims: [usize; 3], data: Vec<T>) -> Option<Self> {
        Self::try_from_vec(dims, data).ok()
    }

    /// Creates a grid from raw x-fastest data without copying it.
    ///
    /// # Errors
    ///
    /// Returns a dimension overflow or length mismatch error.
    pub fn try_from_vec(dims: [usize; 3], data: Vec<T>) -> Result<Self, VoxelError> {
        let expected = checked_len(dims)?;
        if data.len() != expected {
            return Err(VoxelError::LengthMismatch {
                expected,
                actual: data.len(),
            });
        }
        Ok(Self {
            dims,
            spacing: [1.0; 3],
            origin: [0.0; 3],
            data,
        })
    }

    /// Sets physical voxel spacing (builder style, unchecked).
    /// Use [`Self::try_with_spacing`] to validate the geometry.
    #[must_use]
    pub fn with_spacing(mut self, spacing: [f64; 3]) -> Self {
        self.spacing = spacing;
        self
    }

    /// Sets physical origin (builder style, unchecked).
    /// Use [`Self::try_with_origin`] to validate the geometry.
    #[must_use]
    pub fn with_origin(mut self, origin: [f64; 3]) -> Self {
        self.origin = origin;
        self
    }

    /// Sets spacing and validates all physical metadata.
    ///
    /// # Errors
    ///
    /// Returns an error if the resulting geometry is invalid.
    pub fn try_with_spacing(mut self, spacing: [f64; 3]) -> Result<Self, VoxelError> {
        self.spacing = spacing;
        self.validate_geometry()?;
        Ok(self)
    }

    /// Sets origin and validates all physical metadata.
    ///
    /// # Errors
    ///
    /// Returns an error if the resulting geometry is invalid.
    pub fn try_with_origin(mut self, origin: [f64; 3]) -> Result<Self, VoxelError> {
        self.origin = origin;
        self.validate_geometry()?;
        Ok(self)
    }

    /// Validates positive finite spacing, finite origin, and finite endpoints.
    ///
    /// This does not test whether every corner remains distinguishable in
    /// floating-point arithmetic. Metadata is public and can be modified,
    /// so checked physical operations validate it again.
    ///
    /// # Errors
    ///
    /// Returns an error identifying the first invalid axis.
    pub fn validate_geometry(&self) -> Result<(), VoxelError> {
        for axis in 0..3 {
            let spacing = self.spacing[axis];
            let origin = self.origin[axis];
            if !spacing.is_finite() || spacing <= 0.0 {
                return Err(VoxelError::InvalidSpacing { axis });
            }
            if !origin.is_finite() {
                return Err(VoxelError::InvalidOrigin { axis });
            }
            if !(origin + self.dims[axis] as f64 * spacing).is_finite() {
                return Err(VoxelError::NonFiniteExtent { axis });
            }
        }
        Ok(())
    }

    /// Grid dimensions `[nx, ny, nz]`.
    #[must_use]
    pub fn dims(&self) -> [usize; 3] {
        self.dims
    }

    /// Total number of voxels.
    #[must_use]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Returns `true` if the grid holds no voxels.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Raw data slice in x-fastest order.
    #[must_use]
    pub fn as_slice(&self) -> &[T] {
        &self.data
    }

    /// Mutable raw data slice in x-fastest order.
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.data
    }

    /// Consumes the grid, returning its data without copying.
    #[must_use]
    pub fn into_vec(self) -> Vec<T> {
        self.data
    }

    #[inline]
    fn in_bounds(&self, p: [usize; 3]) -> bool {
        p[0] < self.dims[0] && p[1] < self.dims[1] && p[2] < self.dims[2]
    }

    #[inline]
    fn idx(&self, [x, y, z]: [usize; 3]) -> usize {
        // Construction checks the total length, and callers check coordinates.
        (z * self.dims[1] + y) * self.dims[0] + x
    }

    /// Returns the voxel at `[x, y, z]`, or `None` if out of bounds.
    #[must_use]
    pub fn get(&self, p: [usize; 3]) -> Option<&T> {
        self.in_bounds(p).then(|| &self.data[self.idx(p)])
    }

    /// Returns a mutable voxel reference, or `None` if out of bounds.
    pub fn get_mut(&mut self, p: [usize; 3]) -> Option<&mut T> {
        if !self.in_bounds(p) {
            return None;
        }
        let i = self.idx(p);
        Some(&mut self.data[i])
    }

    /// Iterates over `([x, y, z], &value)` pairs in x-fastest order.
    pub fn iter(&self) -> impl Iterator<Item = ([usize; 3], &T)> {
        let [nx, ny, _] = self.dims;
        self.data.iter().enumerate().map(move |(i, v)| {
            let x = i % nx;
            let y = (i / nx) % ny;
            let z = (i / nx) / ny;
            ([x, y, z], v)
        })
    }

    /// Transforms each voxel into a new value while preserving dimensions,
    /// spacing and origin.
    #[must_use]
    pub fn map<U>(&self, f: impl FnMut(&T) -> U) -> VoxelGrid<U> {
        VoxelGrid {
            dims: self.dims,
            spacing: self.spacing,
            origin: self.origin,
            data: self.data.iter().map(f).collect(),
        }
    }
}

impl<T> Index<[usize; 3]> for VoxelGrid<T> {
    type Output = T;
    fn index(&self, p: [usize; 3]) -> &T {
        self.get(p).expect("voxel coordinates out of bounds")
    }
}

impl<T> IndexMut<[usize; 3]> for VoxelGrid<T> {
    fn index_mut(&mut self, p: [usize; 3]) -> &mut T {
        self.get_mut(p).expect("voxel coordinates out of bounds")
    }
}

impl<T: PartialOrd> VoxelGrid<T> {
    /// Segments the volume: voxels with `value >= level` become `true`.
    /// Unordered comparisons (for example NaN) produce `false`.
    #[must_use]
    pub fn threshold(&self, level: T) -> Mask {
        self.map(|v| *v >= level)
    }
}

/// Voxel adjacency used by binary morphology and connected-component labeling.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Connectivity {
    /// Face-adjacent neighbors only (six).
    #[default]
    Six,
    /// Face- and edge-adjacent neighbors (eighteen).
    Eighteen,
    /// Face-, edge-, and corner-adjacent neighbors (twenty-six).
    TwentySix,
}

// Faces first (in the original mesh order), then edges, then corners.
const NEIGHBOURS: [[isize; 3]; 26] = [
    [-1, 0, 0],
    [1, 0, 0],
    [0, -1, 0],
    [0, 1, 0],
    [0, 0, -1],
    [0, 0, 1],
    [-1, -1, 0],
    [-1, 1, 0],
    [1, -1, 0],
    [1, 1, 0],
    [-1, 0, -1],
    [-1, 0, 1],
    [1, 0, -1],
    [1, 0, 1],
    [0, -1, -1],
    [0, -1, 1],
    [0, 1, -1],
    [0, 1, 1],
    [-1, -1, -1],
    [-1, -1, 1],
    [-1, 1, -1],
    [-1, 1, 1],
    [1, -1, -1],
    [1, -1, 1],
    [1, 1, -1],
    [1, 1, 1],
];

impl Connectivity {
    fn offsets(self) -> &'static [[isize; 3]] {
        let n = match self {
            Self::Six => 6,
            Self::Eighteen => 18,
            Self::TwentySix => 26,
        };
        &NEIGHBOURS[..n]
    }
}

fn neighbor(p: [usize; 3], d: [isize; 3]) -> Option<[usize; 3]> {
    Some([
        p[0].checked_add_signed(d[0])?,
        p[1].checked_add_signed(d[1])?,
        p[2].checked_add_signed(d[2])?,
    ])
}

/// Statistics for one foreground connected component.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Component {
    /// Positive label used in the output label grid.
    pub label: usize,
    /// Number of foreground voxels in the component.
    pub voxel_count: usize,
    /// Inclusive minimum voxel coordinates.
    pub min: [usize; 3],
    /// Exclusive maximum voxel coordinates.
    pub max_exclusive: [usize; 3],
}

/// Connected-component labels and statistics.
#[derive(Clone, Debug, PartialEq)]
pub struct ConnectedComponents {
    /// Label grid, with zero for background and positive component labels.
    /// Its geometry and x-fastest layout match the original mask.
    pub labels: VoxelGrid<usize>,
    /// Components in positive label order, starting with label 1.
    pub components: Vec<Component>,
}

impl Mask {
    /// Number of `true` voxels.
    #[must_use]
    pub fn count(&self) -> usize {
        self.data.iter().filter(|&&v| v).count()
    }

    /// Measures the foreground volume in cubed physical units
    /// (voxel count multiplied by the three spacings).
    ///
    /// # Errors
    ///
    /// Returns an error for invalid metadata or non-finite measurement.
    pub fn physical_volume(&self) -> Result<f64, VoxelError> {
        self.validate_geometry()?;
        let count = self.count();
        if count == 0 {
            return Ok(0.0);
        }
        let volume = count as f64 * self.spacing[0] * self.spacing[1] * self.spacing[2];
        if !volume.is_finite() {
            return Err(VoxelError::NonFiniteMeasurement);
        }
        Ok(volume)
    }

    fn neighbor_is_set(&self, p: [usize; 3], d: [isize; 3]) -> bool {
        neighbor(p, d)
            .and_then(|q| self.get(q))
            .copied()
            .unwrap_or(false)
    }

    fn morph(&self, dilate: bool, connectivity: Connectivity) -> Mask {
        let data = self
            .iter()
            .map(|(p, &v)| {
                let any_neigh = |target| {
                    connectivity
                        .offsets()
                        .iter()
                        .any(|&d| self.neighbor_is_set(p, d) == target)
                };
                if dilate {
                    v || any_neigh(true)
                } else {
                    v && !any_neigh(false)
                }
            })
            .collect();
        Mask {
            dims: self.dims,
            spacing: self.spacing,
            origin: self.origin,
            data,
        }
    }

    /// Binary erosion with a 6-connected structuring element.
    #[must_use]
    pub fn erode(&self) -> Mask {
        self.erode_with(Connectivity::Six)
    }

    /// Binary dilation with a 6-connected structuring element.
    #[must_use]
    pub fn dilate(&self) -> Mask {
        self.dilate_with(Connectivity::Six)
    }

    /// Morphological opening (erosion then dilation), using 6-connectivity.
    #[must_use]
    pub fn open(&self) -> Mask {
        self.open_with(Connectivity::Six)
    }

    /// Morphological closing (dilation then erosion), using 6-connectivity.
    ///
    /// Because the finite grid treats out-of-bounds as background, this can
    /// also remove foreground voxels touching the grid boundary.
    #[must_use]
    pub fn close(&self) -> Mask {
        self.close_with(Connectivity::Six)
    }

    /// Binary erosion with the selected connectivity.
    /// Out-of-bounds neighbors are background.
    #[must_use]
    pub fn erode_with(&self, connectivity: Connectivity) -> Mask {
        self.morph(false, connectivity)
    }

    /// Binary dilation with the selected connectivity, clipped to the grid.
    #[must_use]
    pub fn dilate_with(&self, connectivity: Connectivity) -> Mask {
        self.morph(true, connectivity)
    }

    /// Erosion followed by dilation with the selected connectivity.
    #[must_use]
    pub fn open_with(&self, connectivity: Connectivity) -> Mask {
        self.erode_with(connectivity).dilate_with(connectivity)
    }

    /// Dilation followed by erosion with the selected connectivity.
    /// The result is clipped to the finite grid, with out-of-bounds background.
    #[must_use]
    pub fn close_with(&self, connectivity: Connectivity) -> Mask {
        self.dilate_with(connectivity).erode_with(connectivity)
    }

    /// Labels connected foreground voxels using the selected connectivity.
    ///
    /// Background receives label 0. Positive labels are assigned in x-fastest
    /// seed order. Statistics contain voxel counts and half-open bounds.
    /// Traversal uses an explicit stack, rather than recursive flood fill.
    #[must_use]
    pub fn connected_components(&self, connectivity: Connectivity) -> ConnectedComponents {
        let mut labels = VoxelGrid::filled(self.dims, 0usize)
            .with_spacing(self.spacing)
            .with_origin(self.origin);
        let mut components = Vec::new();
        let mut stack = Vec::new();

        for (seed, &set) in self.iter() {
            let index = self.idx(seed);
            if !set || labels.data[index] != 0 {
                continue;
            }

            let label = components.len() + 1;
            let mut component = Component {
                label,
                voxel_count: 0,
                min: seed,
                max_exclusive: seed.map(|v| v + 1),
            };
            labels.data[index] = label;
            stack.push(seed);
            while let Some(p) = stack.pop() {
                component.voxel_count += 1;
                for (axis, &coord) in p.iter().enumerate() {
                    component.min[axis] = component.min[axis].min(coord);
                    component.max_exclusive[axis] = component.max_exclusive[axis].max(coord + 1);
                }
                for &d in connectivity.offsets() {
                    if let Some(q) = neighbor(p, d) {
                        if self.get(q) != Some(&true) {
                            continue;
                        }
                        let j = self.idx(q);
                        if labels.data[j] == 0 {
                            // Mark on push so each voxel is queued only once.
                            labels.data[j] = label;
                            stack.push(q);
                        }
                    }
                }
            }
            components.push(component);
        }
        ConnectedComponents { labels, components }
    }

    /// Extracts the boundary surface in physical coordinates, with outward
    /// winding, shared corner vertices, and interior voxel faces culled.
    ///
    /// # Panics
    ///
    /// Panics for invalid physical metadata, allocation failure, or a mesh
    /// exceeding the vertex-index limit. Use [`Self::try_to_mesh`] for errors.
    #[must_use]
    pub fn to_mesh(&self) -> Mesh {
        self.try_to_mesh().expect("unable to construct voxel mesh")
    }

    /// Extracts the boundary surface with checked geometry, fallible allocation,
    /// and checked conversion of vertex indices.
    ///
    /// Each exposed face emits two triangles. This is a blocky boundary mesh,
    /// not a smoothed isosurface or a guarantee of manifold topology.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid metadata, failed reservations, or overflow
    /// of the `u32` vertex index.
    pub fn try_to_mesh(&self) -> Result<Mesh, VoxelError> {
        self.validate_geometry()?;
        let mut verts: Vec<[f64; 3]> = Vec::new();
        let mut lookup: HashMap<[usize; 3], u32> = HashMap::new();
        let mut tris: Vec<[u32; 3]> = Vec::new();

        let vertex = |lookup: &mut HashMap<[usize; 3], u32>,
                      verts: &mut Vec<[f64; 3]>,
                      gp: [usize; 3]|
         -> Result<u32, VoxelError> {
            use std::collections::hash_map::Entry;
            match lookup.entry(gp) {
                Entry::Occupied(entry) => Ok(*entry.get()),
                Entry::Vacant(entry) => {
                    let id = u32::try_from(verts.len()).map_err(|_| VoxelError::TooManyVertices)?;
                    verts.push([
                        self.origin[0] + gp[0] as f64 * self.spacing[0],
                        self.origin[1] + gp[1] as f64 * self.spacing[1],
                        self.origin[2] + gp[2] as f64 * self.spacing[2],
                    ]);
                    entry.insert(id);
                    Ok(id)
                }
            }
        };

        for (p, &v) in self.iter() {
            if !v {
                continue;
            }
            let [x, y, z] = p;
            for &d in Connectivity::Six.offsets() {
                if self.neighbor_is_set(p, d) {
                    continue;
                }
                // Reserve space for at most four new vertices and two triangles.
                // No per-face temporary vectors are allocated.
                lookup.try_reserve(4)?;
                verts.try_reserve(4)?;
                tris.try_reserve(2)?;
                let base = [
                    x + usize::from(d[0] > 0),
                    y + usize::from(d[1] > 0),
                    z + usize::from(d[2] > 0),
                ];
                let (a, b) = if d[0] != 0 {
                    (1, 2)
                } else if d[1] != 0 {
                    (0, 2)
                } else {
                    (0, 1)
                };
                let mut quad = [base; 4];
                quad[1][a] += 1;
                quad[2][a] += 1;
                quad[2][b] += 1;
                quad[3][b] += 1;
                let mut ids = [0u32; 4];
                for (id, gp) in ids.iter_mut().zip(quad) {
                    *id = vertex(&mut lookup, &mut verts, gp)?;
                }
                // The x/z axis pair reverses handedness relative to y/z and x/y.
                let outward = d.iter().sum::<isize>() > 0;
                let flip = (a == 0 && b == 2) ^ outward;
                if flip {
                    tris.push([ids[0], ids[1], ids[2]]);
                    tris.push([ids[0], ids[2], ids[3]]);
                } else {
                    tris.push([ids[2], ids[1], ids[0]]);
                    tris.push([ids[3], ids[2], ids[0]]);
                }
            }
        }
        Ok(Mesh {
            vertices: verts,
            triangles: tris,
        })
    }
}

/// An indexed triangle mesh in physical coordinates.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Mesh {
    /// Vertex positions.
    pub vertices: Vec<[f64; 3]>,
    /// Triangles as triples of vertex indices.
    pub triangles: Vec<[u32; 3]>,
}

impl Mesh {
    /// Validates that all coordinates are finite and every triangle index
    /// references a vertex. This does not require manifold topology or
    /// nondegenerate triangles.
    ///
    /// # Errors
    ///
    /// Returns an error identifying the first invalid vertex or index.
    pub fn validate(&self) -> Result<(), VoxelError> {
        for (vertex, v) in self.vertices.iter().enumerate() {
            if v.iter().any(|c| !c.is_finite()) {
                return Err(VoxelError::NonFiniteVertex { vertex });
            }
        }
        for (triangle, indices) in self.triangles.iter().enumerate() {
            for &index in indices {
                if index as usize >= self.vertices.len() {
                    return Err(VoxelError::InvalidMeshIndex { triangle, index });
                }
            }
        }
        Ok(())
    }

    /// Writes Wavefront OBJ text to an I/O writer without building an entire
    /// text string. Call [`Self::validate`] first for user-created meshes.
    ///
    /// # Errors
    ///
    /// Returns the underlying I/O error if writing fails.
    pub fn write_obj(&self, mut writer: impl Write) -> io::Result<()> {
        for v in &self.vertices {
            writeln!(writer, "v {} {} {}", v[0], v[1], v[2])?;
        }
        for t in &self.triangles {
            // OBJ indices are 1-based; widening prevents u32 addition overflow.
            let [a, b, c] = t.map(|index| u64::from(index) + 1);
            writeln!(writer, "f {a} {b} {c}")?;
        }
        Ok(())
    }

    /// Serializes the mesh to Wavefront OBJ text.
    #[must_use]
    pub fn to_obj(&self) -> String {
        let mut buffer = Vec::new();
        self.write_obj(&mut buffer)
            .expect("writing to a Vec cannot fail");
        String::from_utf8(buffer).expect("OBJ output is valid UTF-8")
    }

    /// Total surface area of the mesh in squared physical units.
    ///
    /// # Panics
    ///
    /// Panics if the mesh has invalid indices, non-finite coordinates, or a
    /// non-finite area. Use [`Self::try_surface_area`] to handle these errors.
    #[must_use]
    pub fn surface_area(&self) -> f64 {
        self.try_surface_area()
            .expect("unable to measure mesh surface area")
    }

    /// Computes the surface area after checking vertex data and triangle indices.
    ///
    /// # Errors
    ///
    /// Returns an error if mesh data is invalid or the area is non-finite.
    pub fn try_surface_area(&self) -> Result<f64, VoxelError> {
        self.validate()?;
        let mut total = 0.0;
        for t in &self.triangles {
            let [a, b, c] = t.map(|i| self.vertices[i as usize]);
            let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let cross = [
                u[1] * v[2] - u[2] * v[1],
                u[2] * v[0] - u[0] * v[2],
                u[0] * v[1] - u[1] * v[0],
            ];
            total += 0.5 * cross[0].hypot(cross[1]).hypot(cross[2]);
            if !total.is_finite() {
                return Err(VoxelError::NonFiniteMeasurement);
            }
        }
        Ok(total)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cube_mask(n: usize, lo: usize, hi: usize) -> Mask {
        let mut m = Mask::filled([n, n, n], false);
        for z in lo..hi {
            for y in lo..hi {
                for x in lo..hi {
                    m[[x, y, z]] = true;
                }
            }
        }
        m
    }

    #[test]
    fn threshold_counts() {
        let mut vol = VoxelGrid::filled([4, 4, 4], 0i32);
        vol[[1, 1, 1]] = 10;
        vol[[2, 2, 2]] = 5;
        let mask = vol.threshold(5);
        assert_eq!(mask.count(), 2);
        assert!(mask[[1, 1, 1]] && mask[[2, 2, 2]]);
    }

    #[test]
    fn erosion_shrinks_dilation_grows() {
        let m = cube_mask(8, 2, 6); // 4^3 cube
        assert_eq!(m.count(), 64);
        assert_eq!(m.erode().count(), 8); // 2^3
        assert_eq!(m.dilate().count(), 64 + 6 * 16); // + one 4x4 layer per face

        // Opening is anti-extensive (never adds voxels); with a 6-connected
        // cross element it shaves the cube's corners, so it strictly shrinks.
        let opened = m.open();
        assert!(opened.count() < m.count());
        assert!(
            opened.iter().all(|(p, &v)| !v || m[p]),
            "open() must be a subset"
        );
        // Closing a solid cube is identity (nothing to fill).
        assert_eq!(m.close(), m);
    }

    #[test]
    fn erosion_at_grid_boundary_erodes() {
        let m = Mask::filled([3, 3, 3], true);
        // Only the centre voxel has all 6 neighbours inside the grid set.
        assert_eq!(m.erode().count(), 1);
        assert!(m.erode()[[1, 1, 1]]);
    }

    #[test]
    fn single_voxel_mesh_is_closed_cube() {
        let mut m = Mask::filled([3, 3, 3], false);
        m[[1, 1, 1]] = true;
        let mesh = m.to_mesh();
        assert_eq!(mesh.vertices.len(), 8);
        assert_eq!(mesh.triangles.len(), 12);
        assert!((mesh.surface_area() - 6.0).abs() < 1e-9);
    }

    #[test]
    fn mesh_respects_spacing_and_origin() {
        let mut m = Mask::filled([2, 2, 2], false)
            .with_spacing([2.0, 2.0, 2.0])
            .with_origin([10.0, 0.0, 0.0]);
        m[[0, 0, 0]] = true;
        let mesh = m.to_mesh();
        assert!((mesh.surface_area() - 6.0 * 4.0).abs() < 1e-9);
        assert!(mesh.vertices.iter().all(|v| v[0] >= 10.0));
    }

    #[test]
    fn interior_faces_are_culled() {
        let m = cube_mask(6, 1, 5); // 4^3 cube
        let mesh = m.to_mesh();
        // 6 faces * 16 exposed quads * 2 triangles
        assert_eq!(mesh.triangles.len(), 192);
        assert!((mesh.surface_area() - 6.0 * 16.0).abs() < 1e-9);
    }

    #[test]
    fn obj_export_shape() {
        let mut m = Mask::filled([2, 2, 2], false);
        m[[0, 0, 0]] = true;
        let obj = m.to_mesh().to_obj();
        assert_eq!(obj.matches("\nf ").count() + 1, 1 + 12); // 12 face lines
        assert!(!obj.contains("f 0")); // 1-based indices
    }
}
