//! Tests for dynamic grid state management and matrix extension

#[cfg(test)]
mod tests {

    use crate::spatial::grid::extend_matrices;
    use ndarray::Array3;

    // Tests grid expansion for out-of-bounds coordinates with content preservation
    // Verified by omitting data copy loop in extend_array_3d
    #[test]
    fn test_extend_matrices_expands_grid_for_out_of_bounds_coordinates() -> crate::TestResult {
        let mut initial = Array3::<f64>::zeros((2, 3, 3));
        if let Some(val) = initial.get_mut([0, 1, 1]) {
            *val = 5.0;
        }
        if let Some(val) = initial.get_mut([1, 1, 1]) {
            *val = 10.0;
        }

        let offset = [1, 1];

        let coordinates = [5, 5];
        let radius = 2;

        let (extended, new_offset) = extend_matrices(initial.clone(), offset, coordinates, radius);

        assert_ne!(
            extended.dim(),
            initial.dim(),
            "Grid should have been extended"
        );

        assert!(extended.dim().1 >= 9, "Grid height should be at least 9");
        assert!(extended.dim().2 >= 9, "Grid width should be at least 9");

        let padding_left = usize::try_from(new_offset[0] - offset[0])?;
        let padding_top = usize::try_from(new_offset[1] - offset[1])?;

        assert!(
            extended
                .get([0, 1 + padding_left, 1 + padding_top])
                .is_some_and(|&v| (v - 5.0).abs() < f64::EPSILON)
        );
        assert!(
            extended
                .get([1, 1 + padding_left, 1 + padding_top])
                .is_some_and(|&v| (v - 10.0).abs() < f64::EPSILON)
        );

        let last_row = extended.dim().1 - 1;
        let last_col = extended.dim().2 - 1;
        assert!(
            extended
                .get([0, last_row, last_col])
                .is_some_and(|&v| (v - 1.0).abs() < f64::EPSILON)
        );
        assert!(
            extended
                .get([1, last_row, last_col])
                .is_some_and(|&v| (v - 1.0).abs() < f64::EPSILON)
        );
        Ok(())
    }

    // Tests GridState extension preserves all data (entropy, locked tiles, adjacency weights, probabilities, feasibility)
    // Verified by skipping copy at position [1,1]
    #[test]
    fn test_gridstate_extend_if_needed_preserves_existing_data() {
        use crate::spatial::grid::GridState;

        let mut grid = GridState::new(3, 3, 2);
        if let Some(val) = grid.entropy.get_mut([1, 1]) {
            *val = 0.5;
        }
        if let Some(val) = grid.locked_tiles.get_mut([0, 2]) {
            *val = 5;
        }
        if let Some(val) = grid.adjacency_weights.get_mut([2, 0]) {
            *val = 3;
        }
        if let Some(prob) = grid.tile_probabilities.get_mut(0)
            && let Some(val) = prob.get_mut([1, 2])
        {
            *val = 0.7;
        }
        if let Some(prob) = grid.tile_probabilities.get_mut(1)
            && let Some(val) = prob.get_mut([2, 1])
        {
            *val = 0.3;
        }
        if let Some(val) = grid.feasibility.get_mut([0, 0]) {
            *val = 0.9;
        }

        // Radius 2 around [5, 5] reaches row and column 7
        let (new_offset, extended) = grid.extend_if_needed([0, 0], [5, 5], 2);

        assert!(extended, "Grid should have been extended");
        assert_eq!(
            new_offset,
            [0, 0],
            "Offset should remain the same (no left/top padding needed)"
        );

        assert_eq!(grid.rows(), 8, "Grid should have 8 rows");
        assert_eq!(grid.cols(), 8, "Grid should have 8 columns");

        assert!(
            grid.entropy
                .get([1, 1])
                .is_some_and(|&v| (v - 0.5).abs() < f64::EPSILON),
            "Entropy value should be preserved"
        );
        assert_eq!(
            grid.locked_tiles.get([0, 2]).copied(),
            Some(5),
            "Locked tile should be preserved"
        );
        assert_eq!(
            grid.adjacency_weights.get([2, 0]).copied(),
            Some(3),
            "Adjacency weight should be preserved"
        );
        assert!(
            grid.tile_probabilities
                .first()
                .and_then(|probs| probs.get([1, 2]))
                .is_some_and(|&v| (v - 0.7).abs() < f64::EPSILON),
            "Tile probability 0 should be preserved"
        );
        assert!(
            grid.tile_probabilities
                .get(1)
                .and_then(|probs| probs.get([2, 1]))
                .is_some_and(|&v| (v - 0.3).abs() < f64::EPSILON),
            "Tile probability 1 should be preserved"
        );
        assert!(
            grid.feasibility
                .get([0, 0])
                .is_some_and(|&v| (v - 0.9).abs() < f64::EPSILON),
            "Feasibility should be preserved"
        );

        assert!(
            grid.entropy
                .get([0, 0])
                .is_some_and(|&v| (v - 1.0).abs() < f64::EPSILON),
            "New cells should have entropy 1.0"
        );
        assert_eq!(
            grid.locked_tiles.get([7, 7]).copied(),
            Some(1),
            "New cells should have locked_tiles 1"
        );
        assert_eq!(
            grid.adjacency_weights.get([0, 7]).copied(),
            Some(1),
            "New cells should have adjacency_weights 1"
        );
        assert!(
            grid.tile_probabilities
                .first()
                .and_then(|probs| probs.get([7, 0]))
                .is_some_and(|&v| (v - 1.0).abs() < f64::EPSILON),
            "New cells should have probability 1.0"
        );
        assert!(
            grid.feasibility
                .get([7, 7])
                .is_some_and(|&v| (v - 1.0).abs() < f64::EPSILON),
            "New cells should have feasibility 1.0"
        );
    }

    // Tests bounds include their corners and exclude the cells just outside
    #[test]
    fn test_bounding_box_contains_is_inclusive() {
        use greedytile::spatial::grid::BoundingBox;

        let bounds = BoundingBox {
            min: [-2, -1],
            max: [3, 4],
        };

        for inside in [[-2, -1], [3, 4], [-2, 4], [3, -1], [0, 0]] {
            assert!(bounds.contains(inside), "{inside:?} is inside");
        }
        for outside in [[-3, 0], [4, 0], [0, -2], [0, 5]] {
            assert!(!bounds.contains(outside), "{outside:?} is outside");
        }
    }

    // Tests the grid grows to its generation bounds and no further
    #[test]
    fn test_extend_if_needed_stops_at_generation_bounds() {
        use greedytile::spatial::grid::{BoundingBox, GridState};

        let mut grid = GridState::new(1, 1, 2);
        grid.generation_bounds = Some(BoundingBox {
            min: [-2, -3],
            max: [1, 2],
        });

        // A radius of 6 asks for 13x13; the bounds allow 4 rows and 6 columns
        let (offset, extended) = grid.extend_if_needed([0, 0], [0, 0], 6);
        assert!(extended);
        assert_eq!(offset, [2, 3]);
        assert_eq!((grid.rows(), grid.cols()), (4, 6));
        assert_eq!(grid.locked_tiles.dim(), (4, 6));

        // At a corner there is nothing left to grow into
        let (same_offset, extended_again) = grid.extend_if_needed(offset, [1, 2], 6);
        assert!(!extended_again);
        assert_eq!(same_offset, offset);
        assert_eq!((grid.rows(), grid.cols()), (4, 6));
    }

    // Tests matrices that already hold the region come back unchanged
    #[test]
    fn test_extend_matrices_returns_input_when_it_already_fits() {
        let matrices = Array3::<u32>::from_shape_fn((2, 9, 9), |(layer, row, col)| {
            u32::try_from(layer * 81 + row * 9 + col).unwrap_or(0)
        });

        let (result, offset) = extend_matrices(matrices.clone(), [4, 4], [0, 0], 2);

        assert_eq!(offset, [4, 4]);
        assert_eq!(result, matrices);
    }

    // Tests region spans clamp at index zero, and are empty wholly outside
    #[test]
    fn test_region_spans_clamp_at_zero() {
        use greedytile::spatial::grid::get_region_spans;

        let (rows, cols) = get_region_spans([0, 0], [1, 5], 2);
        assert_eq!(rows, 0..4);
        assert_eq!(cols, 3..8);

        let (shifted_rows, shifted_cols) = get_region_spans([10, 20], [-1, -5], 1);
        assert_eq!(shifted_rows, 8..11);
        assert_eq!(shifted_cols, 14..17);

        let (far_rows, far_cols) = get_region_spans([0, 0], [-10, -10], 2);
        assert!(far_rows.is_empty());
        assert!(far_cols.is_empty());
    }
}
