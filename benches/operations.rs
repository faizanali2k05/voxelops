//! Dependency-free benchmarks for representative dense volumes.

use std::{hint::black_box, time::Instant};
use voxelops::{Connectivity, Mask, VoxelGrid};

fn measure(name: &str, rounds: u32, mut operation: impl FnMut()) {
    let started = Instant::now();
    for _ in 0..rounds {
        operation();
    }
    let ms = started.elapsed().as_secs_f64() * 1000.0 / f64::from(rounds);
    println!("{name}: {ms:.3} ms/run ({rounds} rounds)");
}

fn main() {
    let dims = [64, 64, 64];
    let mut volume = VoxelGrid::filled(dims, 0u8);
    for z in 16..48 {
        for y in 16..48 {
            for x in 16..48 {
                volume[[x, y, z]] = 100;
            }
        }
    }
    let mask: Mask = volume.threshold(50);
    measure("threshold 64^3", 5, || {
        black_box(black_box(&volume).threshold(50));
    });
    measure("6-neighbor dilation", 5, || {
        black_box(black_box(&mask).dilate());
    });
    measure("26-neighbor dilation", 5, || {
        black_box(black_box(&mask).dilate_with(Connectivity::TwentySix));
    });
    measure("6-neighbor connected components", 5, || {
        black_box(black_box(&mask).connected_components(Connectivity::Six));
    });
    measure("boundary mesh extraction", 5, || {
        black_box(black_box(&mask).to_mesh());
    });
}
