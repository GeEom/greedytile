//! Tests for PNG image export functionality including file creation and error handling

#[cfg(test)]
mod tests {

    use greedytile::io::image::export_grid_as_png;
    use greedytile::spatial::GridState;
    use tempfile::TempDir;

    // Tests PNG file creation with alternating pattern
    // Verified by disabling file save operation
    #[test]
    fn test_export_grid_as_png_creates_file() -> crate::TestResult {
        let mut grid_state = GridState::new(3, 3, 2);

        if let Some(val) = grid_state.locked_tiles.get_mut([0, 0]) {
            *val = 2;
        }
        if let Some(val) = grid_state.locked_tiles.get_mut([0, 1]) {
            *val = 3;
        }
        if let Some(val) = grid_state.locked_tiles.get_mut([1, 0]) {
            *val = 3;
        }
        if let Some(val) = grid_state.locked_tiles.get_mut([1, 1]) {
            *val = 2;
        }

        let color_mapping = vec![[255, 0, 0, 255], [0, 255, 0, 255]];

        let dir = TempDir::new()?;
        let output_path = dir.path().join("test_output.png");
        let output = output_path.to_str().ok_or("path is not UTF-8")?;

        let result = export_grid_as_png(&grid_state, &color_mapping, output);

        assert!(result.is_ok(), "PNG export should succeed");

        assert!(output_path.exists(), "PNG file should be created");
        Ok(())
    }

    // Tests error when no tiles placed
    // Verified by ignoring empty grid check
    #[test]
    fn test_export_grid_as_png_empty_grid_error() {
        let grid_state = GridState::new(3, 3, 2);
        let color_mapping = vec![[255, 0, 0, 255], [0, 255, 0, 255]];

        let result = export_grid_as_png(&grid_state, &color_mapping, "data/test/empty.png");

        assert!(result.is_err(), "Should fail when no tiles are placed");
    }

    // Tests error when tile index exceeds color mapping
    // Verified by disabling bounds check
    #[test]
    fn test_export_grid_as_png_invalid_tile_index() {
        let mut grid_state = GridState::new(2, 2, 2);

        if let Some(val) = grid_state.locked_tiles.get_mut([0, 0]) {
            *val = 4;
        }

        let color_mapping = vec![[255, 0, 0, 255], [0, 255, 0, 255]];

        let result = export_grid_as_png(&grid_state, &color_mapping, "data/test/invalid.png");

        assert!(
            result.is_err(),
            "Should fail when tile index exceeds color mapping"
        );
    }

    // Tests the image is cropped to the placed tiles, each takes its mapped
    // colour, and an unplaced cell inside the crop is transparent
    #[test]
    fn test_export_crops_to_tiles_and_leaves_gaps_transparent() -> crate::TestResult {
        let mut grid_state = GridState::new(5, 5, 2);
        if let Some(val) = grid_state.locked_tiles.get_mut([1, 1]) {
            *val = 2;
        }
        if let Some(val) = grid_state.locked_tiles.get_mut([2, 3]) {
            *val = 3;
        }
        let color_mapping = vec![[255, 0, 0, 255], [0, 255, 0, 255]];

        let dir = TempDir::new()?;
        let output_path = dir.path().join("nested").join("cropped.png");
        export_grid_as_png(
            &grid_state,
            &color_mapping,
            output_path.to_str().ok_or("path is not UTF-8")?,
        )?;

        let img = image::open(&output_path)?.to_rgba8();
        // Rows 1 to 2 and columns 1 to 3
        assert_eq!(img.dimensions(), (3, 2));
        assert_eq!(img.get_pixel(0, 0).0, [255, 0, 0, 255]);
        assert_eq!(img.get_pixel(2, 1).0, [0, 255, 0, 255]);
        assert_eq!(img.get_pixel(1, 0).0, [0, 0, 0, 0]);
        Ok(())
    }

    // Tests export failures name the step that failed
    #[test]
    fn test_export_reports_unwritable_paths() -> crate::TestResult {
        use greedytile::AlgorithmError;

        let mut grid_state = GridState::new(2, 2, 1);
        if let Some(val) = grid_state.locked_tiles.get_mut([0, 0]) {
            *val = 2;
        }
        let color_mapping = vec![[255, 0, 0, 255]];
        let dir = TempDir::new()?;

        // A file where the parent directory should be
        let blocker = dir.path().join("blocker");
        std::fs::write(&blocker, "a file, not a directory")?;
        let under_file = blocker.join("out.png");
        let result = export_grid_as_png(
            &grid_state,
            &color_mapping,
            under_file.to_str().ok_or("path is not UTF-8")?,
        );
        assert!(matches!(
            result,
            Err(AlgorithmError::FileSystem {
                operation: "create directory",
                ..
            })
        ));

        // An extension no encoder is registered for
        let unknown_format = dir.path().join("out.not_an_image");
        let unencodable = export_grid_as_png(
            &grid_state,
            &color_mapping,
            unknown_format.to_str().ok_or("path is not UTF-8")?,
        );
        assert!(matches!(
            unencodable,
            Err(AlgorithmError::ImageExport { .. })
        ));
        Ok(())
    }
}
