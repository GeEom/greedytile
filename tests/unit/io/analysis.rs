//! Tests for analysis capture with configurable recording radius

use greedytile::io::analysis::AnalysisCapture;
use greedytile::math::convert::usize_to_f64;
use greedytile::spatial::GridState;

// Verifies AnalysisCapture construction and recording functionality with different capture radii
// Verified by breaking capture radius calculations to verify radius affects captured data
#[test]
fn test_analysis_capture_new() {
    let color_mapping = vec![[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255]];
    let grid_extension_radius = 5;

    let analysis = AnalysisCapture::new(color_mapping.clone(), grid_extension_radius);

    let mut grid_state = GridState::new(3, 3, 3);

    if let Some(entropy) = grid_state.entropy.get_mut([1, 1]) {
        *entropy = 0.5;
    }
    if let Some(feasibility) = grid_state.feasibility.get_mut([1, 1]) {
        *feasibility = 0.8;
    }

    let mut analysis = analysis;
    analysis.record_region(1, 1, &grid_state, [0, 0], 0);

    let analysis_radius_0 = AnalysisCapture::new(color_mapping.clone(), 0);
    let analysis_radius_2 = AnalysisCapture::new(color_mapping, 2);

    let mut large_grid = GridState::new(5, 5, 3);

    for i in 0..5 {
        for j in 0..5 {
            if let Some(entropy) = large_grid.entropy.get_mut([i, j]) {
                *entropy = usize_to_f64(i + j) * 0.1;
            }
            if let Some(feasibility) = large_grid.feasibility.get_mut([i, j]) {
                *feasibility = usize_to_f64(i * j) * 0.1;
            }
        }
    }

    let mut analysis_radius_0 = analysis_radius_0;
    let mut analysis_radius_2 = analysis_radius_2;

    analysis_radius_0.record_region(2, 2, &large_grid, [0, 0], 0);

    analysis_radius_2.record_region(2, 2, &large_grid, [0, 0], 0);

    let events_radius_0 = analysis_radius_0.event_count();
    let events_radius_2 = analysis_radius_2.event_count();

    assert_eq!(
        events_radius_0, 1,
        "Radius 0 should capture only center position"
    );
    assert_eq!(
        events_radius_2, 25,
        "Radius 2 should capture 5x5 grid around center"
    );

    assert!(
        events_radius_2 > events_radius_0,
        "Larger radius should capture more events"
    );
}

// Tests that different capture radii can be initialized and used for recording
// Verified by testing boundary conditions and edge cases in grid recording
#[test]
fn test_analysis_capture_radius_initialization() {
    let color_mapping = vec![[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255]];

    let analysis_small = AnalysisCapture::new(color_mapping.clone(), 0);
    let analysis_medium = AnalysisCapture::new(color_mapping.clone(), 1);
    let analysis_large = AnalysisCapture::new(color_mapping, 2);

    let mut grid_state = GridState::new(10, 10, 3);

    for row in 0..10 {
        for col in 0..10 {
            if let Some(entropy) = grid_state.entropy.get_mut([row, col]) {
                *entropy = usize_to_f64(row).mul_add(0.1, 0.5);
            }
            if let Some(feasibility) = grid_state.feasibility.get_mut([row, col]) {
                *feasibility = usize_to_f64(col).mul_add(-0.05, 0.8);
            }
        }
    }

    let mut analysis_small = analysis_small;
    let mut analysis_medium = analysis_medium;
    let mut analysis_large = analysis_large;

    analysis_small.record_region(5, 5, &grid_state, [0, 0], 0);
    analysis_medium.record_region(5, 5, &grid_state, [0, 0], 0);
    analysis_large.record_region(5, 5, &grid_state, [0, 0], 0);

    analysis_small.record_region(0, 0, &grid_state, [0, 0], 1);
    analysis_medium.record_region(9, 9, &grid_state, [0, 0], 2);
    analysis_large.record_region(1, 8, &grid_state, [0, 0], 3);
}

// Tests that AnalysisCapture handles empty color mappings gracefully
// Verified by modifying array access to test bounds checking with empty color mappings
#[test]
fn test_analysis_capture_empty_color_mapping() {
    let color_mapping = vec![];
    let grid_extension_radius = 5;

    let mut analysis = AnalysisCapture::new(color_mapping, grid_extension_radius);

    let grid_state = GridState::new(2, 2, 1);
    analysis.record_region(0, 0, &grid_state, [0, 0], 0);
}

use greedytile::AlgorithmError;
use greedytile::io::visualization::VisualizationCapture;
use image::AnimationDecoder;

const RED: [u8; 4] = [255, 0, 0, 255];
const GREEN: [u8; 4] = [0, 255, 0, 255];
const BLACK: [u8; 4] = [0, 0, 0, 255];
const WHITE: [u8; 4] = [255, 255, 255, 255];
const GREY: [u8; 4] = [128, 128, 128, 255];

/// A 3x3 region recorded at iteration 1, with a tile placed at iteration 1,
/// another at iteration 2 and that second one removed at iteration 3
fn two_colour_capture() -> (AnalysisCapture, VisualizationCapture) {
    let colours = vec![RED, GREEN];

    let mut analysis = AnalysisCapture::new(colours.clone(), 1);
    analysis.record_region(1, 1, &GridState::new(3, 3, 2), [0, 0], 1);

    let mut visualization = VisualizationCapture::new(3, 3, colours, 10);
    visualization.record_placement(1, 1, 2, 1);
    visualization.record_placement(0, 0, 3, 2);
    visualization.record_removal(0, 0, 3);

    (analysis, visualization)
}

// Tests the exported GIF has a frame per iteration plus a held final frame,
// and each quadrant of the 2x2 layout shows its metric
#[test]
fn test_export_analysis_writes_one_frame_per_iteration() -> crate::TestResult {
    let (analysis, visualization) = two_colour_capture();
    let dir = tempfile::TempDir::new()?;
    let path = dir.path().join("nested").join("analysis.gif");

    analysis.export_analysis(
        &visualization,
        path.to_str().ok_or("path is not UTF-8")?,
        50,
    )?;

    let reader = std::io::BufReader::new(std::fs::File::open(&path)?);
    let frames = image::codecs::gif::GifDecoder::new(reader)?
        .into_frames()
        .collect_frames()?;

    // Iterations 0 to 3, then the last one again
    assert_eq!(frames.len(), 5);
    // Two 3-cell panels and a 2-pixel divider each way
    assert!(frames.iter().all(|f| f.buffer().dimensions() == (8, 8)));

    let pixel = |frame: usize, x: u32, y: u32| {
        frames
            .get(frame)
            .map(|found| found.buffer().get_pixel(x, y).0)
    };

    // Dividers are drawn on every frame
    assert_eq!(pixel(0, 3, 0), Some(GREY));
    assert_eq!(pixel(0, 0, 4), Some(GREY));

    // Nothing is recorded before iteration 1
    assert_eq!(pixel(0, 0, 0), Some(BLACK));
    assert_eq!(pixel(0, 6, 1), Some(BLACK));
    assert_eq!(pixel(0, 0, 5), Some(BLACK));

    // Top left: equal probabilities blend red and green
    assert_eq!(pixel(1, 0, 0), Some([128, 128, 0, 255]));
    // Top right: the tile placed at (1, 1)
    assert_eq!(pixel(1, 6, 1), Some(RED));
    assert_eq!(pixel(1, 5, 0), Some(BLACK));
    // Bottom left: entropy at the run's maximum
    assert_eq!(pixel(1, 0, 5), Some(WHITE));
    // Bottom right: full feasibility
    assert_eq!(pixel(1, 5, 5), Some(WHITE));

    // The second tile appears at iteration 2 and is gone at iteration 3
    assert_eq!(pixel(2, 5, 0), Some(GREEN));
    assert_eq!(pixel(3, 5, 0), Some(BLACK));
    assert_eq!(pixel(4, 5, 0), Some(BLACK));
    assert_eq!(pixel(4, 6, 1), Some(RED));
    Ok(())
}

// Tests export failures name the step that failed
#[test]
fn test_export_analysis_reports_unwritable_paths() -> crate::TestResult {
    let (analysis, visualization) = two_colour_capture();
    let dir = tempfile::TempDir::new()?;

    // A file where the parent directory should be
    let blocker = dir.path().join("blocker");
    std::fs::write(&blocker, "a file, not a directory")?;
    let under_file = blocker.join("analysis.gif");
    let result = analysis.export_analysis(
        &visualization,
        under_file.to_str().ok_or("path is not UTF-8")?,
        50,
    );
    assert!(matches!(
        result,
        Err(AlgorithmError::FileSystem {
            operation: "create directory",
            ..
        })
    ));

    // A directory where the file should be
    let at_directory = analysis.export_analysis(
        &visualization,
        dir.path().to_str().ok_or("path is not UTF-8")?,
        50,
    );
    assert!(matches!(
        at_directory,
        Err(AlgorithmError::FileSystem {
            operation: "create file",
            ..
        })
    ));
    Ok(())
}
