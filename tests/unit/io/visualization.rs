//! Tests for GIF visualization capture and frame generation

#[cfg(test)]
mod tests {
    use greedytile::io::visualization::VisualizationCapture;

    // Tests VisualizationCapture construction
    // Verified by initializing with non-empty placements
    #[test]
    fn test_visualization_capture_new() {
        let color_mapping = vec![[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255]];
        let viz = VisualizationCapture::new(10, 10, color_mapping, 10000);

        assert_eq!(viz.placement_count(), 0);
    }

    // Tests placement recording increments count
    // Verified by removing record_placement body
    #[test]
    fn test_record_placement() {
        let color_mapping = vec![[255, 0, 0, 255], [0, 255, 0, 255]];
        let mut viz = VisualizationCapture::new(10, 10, color_mapping, 100);

        viz.record_placement(5, 5, 2, 1);
        assert_eq!(viz.placement_count(), 1);

        viz.record_placement(6, 6, 3, 2);
        assert_eq!(viz.placement_count(), 2);
    }

    // Tests error when exporting empty visualization
    // Verified by removing empty placements check
    #[test]
    fn test_export_gif_no_placements() {
        let color_mapping = vec![[255, 0, 0, 255]];
        let viz = VisualizationCapture::new(10, 10, color_mapping, 100);

        let result = viz.export_gif("/dev/null/test.gif", 50);
        assert!(result.is_err());
    }

    // Tests bounds calculation with out-of-bounds placements
    // Verified by ignoring negative coordinates
    #[test]
    fn test_final_bounds_calculation() {
        let color_mapping = vec![[255, 0, 0, 255], [0, 255, 0, 255]];
        let mut viz = VisualizationCapture::new(5, 5, color_mapping, 100);

        viz.record_placement(2, 3, 1, 1);
        viz.record_placement(7, 8, 2, 2);
        viz.record_placement(-2, -3, 1, 3);
        viz.record_placement(10, 10, 2, 4);

        assert_eq!(viz.placement_count(), 4);

        // Use an invalid path that works cross-platform
        let result = viz.export_gif("\0invalid\0path.gif", 50);
        assert!(result.is_err());
    }

    // Tests handling of negative coordinates
    // Verified by ignoring negative removals
    #[test]
    fn test_negative_coordinates() {
        let color_mapping = vec![[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255]];
        let mut viz = VisualizationCapture::new(10, 10, color_mapping, 100);

        viz.record_placement(-5, -3, 1, 1);
        viz.record_placement(-10, 5, 2, 2);
        viz.record_placement(3, -7, 3, 3);
        viz.record_placement(0, 0, 1, 4);
        viz.record_placement(5, 7, 2, 5);
        viz.record_removal(-2, -2, 6);

        assert_eq!(viz.placement_count(), 6);

        // Use an invalid path that works cross-platform
        let result = viz.export_gif("\0invalid\0path.gif", 5);
        assert!(result.is_err());
    }

    // Tests removal recording
    // Verified by recording removals with Some instead of None
    #[test]
    fn test_record_removal() -> crate::TestResult {
        let color_mapping = vec![[255, 0, 0, 255], [0, 255, 0, 255]];
        let mut viz = VisualizationCapture::new(10, 10, color_mapping, 100);

        viz.record_placement(5, 5, 2, 1);
        viz.record_placement(6, 6, 3, 2);
        viz.record_removal(5, 5, 3);
        viz.record_placement(7, 7, 2, 4);
        viz.record_removal(8, 8, 5);

        assert_eq!(viz.placement_count(), 5);

        let placements = viz.get_placements();
        assert_eq!(
            placements.first().ok_or("placement not recorded")?.tile_ref,
            Some(2)
        );
        assert_eq!(
            placements.get(1).ok_or("placement not recorded")?.tile_ref,
            Some(3)
        );
        assert_eq!(
            placements.get(2).ok_or("placement not recorded")?.tile_ref,
            None
        );
        assert_eq!(
            placements.get(3).ok_or("placement not recorded")?.tile_ref,
            Some(2)
        );
        assert_eq!(
            placements.get(4).ok_or("placement not recorded")?.tile_ref,
            None
        );

        let removal = placements.get(2).ok_or("placement not recorded")?;
        assert_eq!(removal.row, 5);
        assert_eq!(removal.col, 5);
        assert_eq!(removal.iteration, 3);
        Ok(())
    }

    /// Decodes every frame of a GIF as RGBA
    fn read_frames(
        path: &std::path::Path,
    ) -> std::result::Result<Vec<image::RgbaImage>, Box<dyn std::error::Error>> {
        use image::AnimationDecoder;

        let reader = std::io::BufReader::new(std::fs::File::open(path)?);
        let frames = image::codecs::gif::GifDecoder::new(reader)?
            .into_frames()
            .collect_frames()?;
        Ok(frames.into_iter().map(image::Frame::into_buffer).collect())
    }

    // Tests the replay has an empty frame, one per event and a held final
    // frame, with removals returning a cell to the empty colour
    #[test]
    fn test_export_gif_replays_placements_and_removals() -> crate::TestResult {
        let red = [255, 0, 0, 255];
        let blue = [0, 0, 255, 255];
        // Empty cells take the average of the tile colours
        let empty = [127, 0, 127, 255];

        let mut viz = VisualizationCapture::new(1, 1, vec![red, blue], 10);
        viz.record_placement(0, 0, 2, 1);
        viz.record_placement(-1, 1, 3, 2);
        viz.record_removal(0, 0, 3);

        let dir = tempfile::TempDir::new()?;
        let path = dir.path().join("nested").join("replay.gif");
        viz.export_gif(path.to_str().ok_or("path is not UTF-8")?, 50)?;

        let frames = read_frames(&path)?;
        assert_eq!(frames.len(), 5);
        // Rows -1 to 0 and columns 0 to 1
        assert!(frames.iter().all(|frame| frame.dimensions() == (2, 2)));

        let pixel =
            |frame: usize, x: u32, y: u32| frames.get(frame).map(|found| found.get_pixel(x, y).0);
        assert_eq!(pixel(0, 0, 1), Some(empty));
        assert_eq!(pixel(1, 0, 1), Some(red));
        assert_eq!(pixel(1, 1, 0), Some(empty));
        assert_eq!(pixel(2, 1, 0), Some(blue));
        assert_eq!(pixel(3, 0, 1), Some(empty));
        assert_eq!(pixel(4, 0, 1), Some(empty));
        assert_eq!(pixel(4, 1, 0), Some(blue));
        Ok(())
    }

    // Tests a delay below what viewers show drops frames instead: at 20ms
    // only every third event is drawn, plus the last
    #[test]
    fn test_export_gif_skips_frames_for_short_delays() -> crate::TestResult {
        let mut viz = VisualizationCapture::new(1, 1, vec![[255, 0, 0, 255]], 10);
        for (iteration, col) in (0..7).enumerate() {
            viz.record_placement(0, col, 2, iteration);
        }

        let dir = tempfile::TempDir::new()?;
        let path = dir.path().join("replay.gif");
        viz.export_gif(path.to_str().ok_or("path is not UTF-8")?, 20)?;

        // Empty, after events 3 and 6, after the 7th, and the held final frame
        assert_eq!(read_frames(&path)?.len(), 5);
        Ok(())
    }

    // Tests an empty colour mapping gives a grey empty colour, and then any
    // placed tile has no colour to draw
    #[test]
    fn test_export_gif_rejects_tile_without_colour() -> crate::TestResult {
        use greedytile::AlgorithmError;

        let mut viz = VisualizationCapture::new(1, 1, Vec::new(), 10);
        viz.record_placement(0, 0, 2, 1);

        let dir = tempfile::TempDir::new()?;
        let path = dir.path().join("replay.gif");
        let result = viz.export_gif(path.to_str().ok_or("path is not UTF-8")?, 50);

        assert!(matches!(
            result,
            Err(AlgorithmError::InvalidTileIndex {
                index: 2,
                max_tiles: 1
            })
        ));
        Ok(())
    }

    // Tests export failures name the step that failed
    #[test]
    fn test_export_gif_reports_unwritable_paths() -> crate::TestResult {
        use greedytile::AlgorithmError;

        let mut viz = VisualizationCapture::new(1, 1, vec![[255, 0, 0, 255]], 10);
        viz.record_placement(0, 0, 2, 1);
        let dir = tempfile::TempDir::new()?;

        // A file where the parent directory should be
        let blocker = dir.path().join("blocker");
        std::fs::write(&blocker, "a file, not a directory")?;
        let under_file = blocker.join("replay.gif");
        let result = viz.export_gif(under_file.to_str().ok_or("path is not UTF-8")?, 50);
        assert!(matches!(
            result,
            Err(AlgorithmError::FileSystem {
                operation: "create directory",
                ..
            })
        ));

        // A directory where the file should be
        let at_directory = viz.export_gif(dir.path().to_str().ok_or("path is not UTF-8")?, 50);
        assert!(matches!(
            at_directory,
            Err(AlgorithmError::FileSystem {
                operation: "create file",
                ..
            })
        ));
        Ok(())
    }
}
