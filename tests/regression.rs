//! Public API regression tests for checked grids, morphology, labels and meshes.

use std::io::{self, Write};
use voxelops::{Connectivity, Mask, Mesh, VoxelError, VoxelGrid};

#[test]
fn dimensions_cannot_overflow_or_alias() {
    assert!(matches!(
        VoxelGrid::try_filled([usize::MAX, 2, 1], 0u8),
        Err(VoxelError::DimensionOverflow)
    ));
    assert!(VoxelGrid::<u8>::from_vec([usize::MAX, 2, 1], vec![]).is_none());
    assert!(matches!(
        VoxelGrid::try_from_vec([2, 3, 1], vec![0; 5]),
        Err(VoxelError::LengthMismatch {
            expected: 6,
            actual: 5
        })
    ));
    assert!(matches!(
        VoxelGrid::try_filled([usize::MAX, 1, 1], 0u8),
        Err(VoxelError::Allocation(_))
    ));

    // Empty shapes do not overflow even if another axis is very large.
    let empty = Mask::try_filled([usize::MAX, 2, 0], false).unwrap();
    assert!(empty.is_empty());
    assert_eq!(empty.iter().count(), 0);
    assert_eq!(empty.dilate().dims(), empty.dims());
    assert!(empty
        .connected_components(Connectivity::Six)
        .components
        .is_empty());

    let mut grid = VoxelGrid::filled([2, 2, 2], 0);
    assert!(grid.get([2, 0, 0]).is_none());
    assert!(grid.get_mut([0, 2, 0]).is_none());
    assert!(grid.get([usize::MAX, 0, 0]).is_none());
}

#[test]
#[should_panic(expected = "voxel coordinates out of bounds")]
fn indexing_invalid_x_panics_even_in_release() {
    let grid = VoxelGrid::filled([2, 2, 2], 0u8);
    let _ = grid[[2, 0, 0]];
}

#[test]
#[should_panic(expected = "voxel coordinates out of bounds")]
fn indexing_invalid_y_mutably_panics_even_in_release() {
    let mut grid = VoxelGrid::filled([2, 2, 2], 0u8);
    grid[[0, 2, 0]] = 1;
}

#[test]
#[should_panic(expected = "invalid or unallocatable voxel grid")]
fn legacy_filled_panics_on_dimension_overflow() {
    let _ = VoxelGrid::filled([usize::MAX, 2, 1], false);
}

#[test]
fn layout_mutation_and_map_preserve_geometry() {
    struct NonClone(u32);
    let mut grid = VoxelGrid::from_vec([2, 2, 2], (0..8).map(NonClone).collect())
        .unwrap()
        .with_spacing([2.0, 3.0, 4.0])
        .with_origin([10.0, -20.0, 30.0]);
    let coords: Vec<_> = grid.iter().map(|(p, v)| (p, v.0)).collect();
    assert_eq!(coords[0], ([0, 0, 0], 0));
    assert_eq!(coords[3], ([1, 1, 0], 3));
    assert_eq!(coords[4], ([0, 0, 1], 4));
    grid.get_mut([1, 0, 1]).unwrap().0 = 42;
    grid.as_mut_slice()[0].0 = 10;
    let mapped = grid.map(|v| v.0);
    assert_eq!(mapped.dims(), grid.dims());
    assert_eq!(mapped.spacing, grid.spacing);
    assert_eq!(mapped.origin, grid.origin);
    assert_eq!(mapped[[1, 0, 1]], 42);
    assert_eq!(mapped.into_vec(), [10, 1, 2, 3, 4, 42, 6, 7]);
}

#[test]
fn invalid_physical_geometry_is_rejected() {
    let mask = Mask::filled([2, 2, 2], true);
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            mask.clone().try_with_spacing([1.0, bad, 1.0]),
            Err(VoxelError::InvalidSpacing { axis: 1 })
        ));
    }
    assert!(matches!(
        mask.clone().try_with_origin([f64::NAN, 0.0, 0.0]),
        Err(VoxelError::InvalidOrigin { axis: 0 })
    ));
    assert!(matches!(
        mask.clone().try_with_spacing([f64::MAX, 1.0, 1.0]),
        Err(VoxelError::NonFiniteExtent { axis: 0 })
    ));
    let mut mask = mask;
    mask.spacing[0] = 0.0; // public metadata can be mutated after construction
    assert!(matches!(
        mask.try_to_mesh(),
        Err(VoxelError::InvalidSpacing { axis: 0 })
    ));
    assert!(mask.physical_volume().is_err());
}

#[test]
fn anisotropic_measurements_and_winding() {
    let mut mask = Mask::filled([2, 2, 2], false)
        .try_with_spacing([2.0, 3.0, 4.0])
        .unwrap()
        .try_with_origin([10.0, -8.0, 5.0])
        .unwrap();
    mask[[0, 0, 0]] = true;
    assert_eq!(mask.physical_volume().unwrap(), 24.0);
    let mesh = mask.try_to_mesh().unwrap();
    assert_eq!(mesh.vertices.len(), 8);
    assert_eq!(mesh.triangles.len(), 12);
    assert!((mesh.try_surface_area().unwrap() - 52.0).abs() < 1e-10);
    let center = [11.0, -6.5, 7.0];
    for triangle in &mesh.triangles {
        let [a, b, c] = triangle.map(|i| mesh.vertices[i as usize]);
        let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let cross = [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ];
        let dot: f64 = (0..3).map(|i| cross[i] * (a[i] - center[i])).sum();
        assert!(dot > 0.0, "triangle must face outward");
    }
    mask[[1, 0, 0]] = true;
    let mesh = mask.to_mesh();
    assert_eq!(mesh.vertices.len(), 12);
    assert_eq!(mesh.triangles.len(), 20);
    assert!((mesh.surface_area() - 2.0 * (4.0 * 3.0 + 4.0 * 4.0 + 3.0 * 4.0)).abs() < 1e-10);
}

#[test]
fn selectable_structuring_elements() {
    let mut seed = Mask::filled([5, 5, 5], false);
    seed[[2, 2, 2]] = true;
    assert_eq!(seed.dilate().count(), 7);
    assert_eq!(seed.dilate_with(Connectivity::Six), seed.dilate());
    assert_eq!(seed.dilate_with(Connectivity::Eighteen).count(), 19);
    assert_eq!(seed.dilate_with(Connectivity::TwentySix).count(), 27);
    let mut cross = seed.dilate();
    assert_eq!(cross.erode_with(Connectivity::Six).count(), 1);
    assert_eq!(cross.erode_with(Connectivity::Eighteen).count(), 0);
    cross[[1, 1, 1]] = true;
    assert_eq!(cross.open_with(Connectivity::Six), cross.open());
    assert_eq!(cross.close_with(Connectivity::Six), cross.close());
    let full = Mask::filled([3, 3, 3], true);
    for c in [
        Connectivity::Six,
        Connectivity::Eighteen,
        Connectivity::TwentySix,
    ] {
        assert_eq!(full.erode_with(c).count(), 1);
        assert_eq!(full.close_with(c).count(), 1);
    }
}

#[test]
fn component_labels_and_bounds() {
    let mut mask = Mask::filled([5, 5, 5], false)
        .with_spacing([0.5, 1.0, 2.0])
        .with_origin([1.0, 2.0, 3.0]);
    for p in [[0, 0, 0], [1, 0, 0], [2, 1, 0], [3, 2, 1], [4, 4, 4]] {
        mask[p] = true;
    }
    let six = mask.connected_components(Connectivity::Six);
    assert_eq!(six.components.len(), 4);
    assert_eq!(six.components[0].voxel_count, 2);
    assert_eq!(six.components[0].min, [0, 0, 0]);
    assert_eq!(six.components[0].max_exclusive, [2, 1, 1]);
    assert_eq!(six.labels[[0, 0, 0]], 1);
    assert_eq!(six.labels[[1, 0, 0]], 1);
    assert_eq!(six.labels[[2, 1, 0]], 2);
    assert_eq!(six.labels[[4, 4, 4]], 4);
    assert_eq!(six.labels[[1, 1, 1]], 0);
    assert_eq!(six.labels.spacing, mask.spacing);
    assert_eq!(six.labels.origin, mask.origin);
    assert_eq!(
        mask.connected_components(Connectivity::Eighteen)
            .components
            .len(),
        3
    );
    let full = mask.connected_components(Connectivity::TwentySix);
    assert_eq!(full.components.len(), 2);
    assert_eq!(full.components[0].voxel_count, 4);
    assert_eq!(full.components[0].max_exclusive, [4, 3, 2]);
    assert_eq!(
        full.components.iter().map(|c| c.voxel_count).sum::<usize>(),
        mask.count()
    );
}

#[test]
fn component_labelling_is_iterative_and_handles_empty_masks() {
    let mask = Mask::filled([25_000, 1, 1], true);
    let components = mask.connected_components(Connectivity::Six);
    assert_eq!(components.components.len(), 1);
    assert_eq!(components.components[0].voxel_count, 25_000);
    assert_eq!(components.components[0].max_exclusive, [25_000, 1, 1]);
    assert!(components.labels.as_slice().iter().all(|&v| v == 1));
    let empty = Mask::filled([3, 2, 1], false);
    assert!(empty
        .connected_components(Connectivity::TwentySix)
        .components
        .is_empty());
    assert!(empty.try_to_mesh().unwrap().triangles.is_empty());
    assert_eq!(empty.physical_volume().unwrap(), 0.0);
}

#[test]
fn mesh_checks_public_data_and_streams_obj() {
    let mesh = Mask::filled([1, 1, 1], true).to_mesh();
    let mut buffer = Vec::new();
    mesh.write_obj(&mut buffer).unwrap();
    assert_eq!(String::from_utf8(buffer).unwrap(), mesh.to_obj());

    let mut invalid = mesh;
    invalid.triangles[0][0] = u32::MAX;
    assert!(matches!(
        invalid.try_surface_area(),
        Err(VoxelError::InvalidMeshIndex {
            triangle: 0,
            index: u32::MAX
        })
    ));
    assert!(invalid.to_obj().contains("f 4294967296 "));
    invalid.vertices[0][0] = f64::NAN;
    assert!(matches!(
        invalid.validate(),
        Err(VoxelError::NonFiniteVertex { vertex: 0 })
    ));

    let overflow = Mesh {
        vertices: vec![[0.0; 3], [f64::MAX, 0.0, 0.0], [0.0, f64::MAX, 0.0]],
        triangles: vec![[0, 1, 2]],
    };
    assert!(matches!(
        overflow.try_surface_area(),
        Err(VoxelError::NonFiniteMeasurement)
    ));

    struct BrokenWriter;
    impl Write for BrokenWriter {
        fn write(&mut self, _: &[u8]) -> io::Result<usize> {
            Err(io::Error::new(io::ErrorKind::BrokenPipe, "test"))
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    assert_eq!(
        invalid.write_obj(BrokenWriter).unwrap_err().kind(),
        io::ErrorKind::BrokenPipe
    );
}

#[test]
fn threshold_nan_is_background() {
    let grid = VoxelGrid::from_vec([3, 1, 1], vec![f32::NAN, 1.0, 0.0]).unwrap();
    assert_eq!(grid.threshold(0.5).as_slice(), [false, true, false]);
}
