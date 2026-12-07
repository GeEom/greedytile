//! Tests for forced position detection and pipeline processing in the executor

#[cfg(test)]
mod tests {
    use greedytile::algorithm::cache::ViableTilesCache;
    use greedytile::algorithm::executor::GreedyStochastic;
    use greedytile::algorithm::propagation::detect_forced_positions;
    use greedytile::algorithm::selection::compute_viable_tiles_at_position;
    use std::collections::BTreeSet;

    // Verifies forced positions are detected during iterations
    // Verified by breaking the detection condition logic
    #[test]
    fn test_forced_position_detection_basic() -> crate::TestResult {
        let mut executor = GreedyStochastic::new(42)?;

        let mut total_forced_detected = 0;

        for _iteration in 0..10 {
            let _pipeline_size_before = executor.forced_pipeline.len();

            let prev_coords = executor.selection_coordinates;
            let prev_offset = executor.system_offset;

            executor.run_iteration()?;

            let mut cache = ViableTilesCache::new();
            let new_forced = detect_forced_positions(
                &executor.grid_state,
                prev_coords,
                prev_offset,
                &executor.step_data.source_tiles,
                &executor.step_data,
                &mut cache,
            );

            total_forced_detected += new_forced.len();

            let _pipeline_size_after = executor.forced_pipeline.len();
        }

        assert!(
            total_forced_detected > 0,
            "No forced positions were detected across 10 iterations. \
             Expected at least some positions to become forced due to constraints."
        );
        Ok(())
    }

    // Verifies forced positions have exactly 1 viable tile
    // Verified by allowing positions with multiple viable tiles to be marked as forced
    #[test]
    fn test_forced_position_detection_correctness() -> crate::TestResult {
        let mut executor = GreedyStochastic::new(123)?;

        let mut forced_found = false;
        for _ in 0..20 {
            let prev_coords = executor.selection_coordinates;
            let prev_offset = executor.system_offset;

            executor.run_iteration()?;

            let mut cache = ViableTilesCache::new();
            let forced = detect_forced_positions(
                &executor.grid_state,
                prev_coords,
                prev_offset,
                &executor.step_data.source_tiles,
                &executor.step_data,
                &mut cache,
            );

            if !forced.is_empty() {
                forced_found = true;

                for forced_pos in forced {
                    let mut temp_cache = ViableTilesCache::new();
                    let viable = compute_viable_tiles_at_position(
                        &executor.grid_state,
                        forced_pos.coordinates,
                        executor.system_offset,
                        &executor.step_data.source_tiles,
                        &executor.step_data,
                        &mut temp_cache,
                    );

                    assert_eq!(
                        viable.len(),
                        1,
                        "Forced position at {:?} has {} viable tiles, expected exactly 1",
                        forced_pos.coordinates,
                        viable.len()
                    );

                    assert!(
                        !viable.is_empty(),
                        "Forced position should have a viable tile"
                    );
                }
                break;
            }
        }

        assert!(
            forced_found,
            "No forced positions found in 20 iterations. \
             This might indicate the detection is not working."
        );
        Ok(())
    }

    // Tests forced positions are detected in all 8 adjacent directions
    // Verified by skipping positive row directions which caused the test to fail
    #[test]
    fn test_forced_position_adjacency_coverage() -> crate::TestResult {
        let mut executor = GreedyStochastic::new(456)?;

        let mut forced_directions = BTreeSet::new();

        for _ in 0..30 {
            let prev_coords = executor.selection_coordinates;
            let prev_offset = executor.system_offset;

            executor.run_iteration()?;

            let mut cache = ViableTilesCache::new();
            let forced = detect_forced_positions(
                &executor.grid_state,
                prev_coords,
                prev_offset,
                &executor.step_data.source_tiles,
                &executor.step_data,
                &mut cache,
            );

            for forced_pos in forced {
                let di = forced_pos.coordinates[0] - prev_coords[0];
                let dj = forced_pos.coordinates[1] - prev_coords[1];

                assert!(
                    di.abs() <= 1 && dj.abs() <= 1 && (di != 0 || dj != 0),
                    "Forced position at {:?} is not adjacent to {:?}",
                    forced_pos.coordinates,
                    prev_coords
                );

                forced_directions.insert((di, dj));
            }
        }

        assert!(
            forced_directions.len() >= 6,
            "Only detected forced positions in {} directions: {:?}. \
             Expected at least 6 out of 8 directions to be covered.",
            forced_directions.len(),
            forced_directions
        );

        let has_positive_di = forced_directions.iter().any(|&(di, _)| di > 0);
        assert!(
            has_positive_di,
            "No forced positions detected with positive di (row below). \
             This suggests the adjacency loop might be incorrect."
        );
        Ok(())
    }

    // Verifies forced positions are processed from pipeline
    // Verified by preventing forced positions from being added to the pipeline
    #[test]
    fn test_forced_pipeline_processing() -> crate::TestResult {
        let mut executor = GreedyStochastic::new(789)?;

        let mut forced_processed_count = 0;
        let mut random_selection_count = 0;

        for _ in 0..20 {
            let has_forced = !executor.forced_pipeline.is_empty();
            let forced_count_before = executor.forced_pipeline.len();

            executor.run_iteration()?;

            let forced_count_after = executor.forced_pipeline.len();

            if has_forced && forced_count_after < forced_count_before {
                forced_processed_count += 1;
            } else if !has_forced {
                random_selection_count += 1;
            }
        }

        assert!(
            forced_processed_count > 0,
            "No forced positions were processed. Pipeline might not be working."
        );

        assert!(
            random_selection_count > 0,
            "No random selections were made. This is suspicious."
        );
        Ok(())
    }

    // Tests no duplicate positions in pipeline
    // Verified by removing duplicate check which caused duplicates to appear
    #[test]
    fn test_forced_position_deduplication() -> crate::TestResult {
        let mut executor = GreedyStochastic::new(321)?;

        for _ in 0..15 {
            executor.run_iteration()?;

            if !executor.forced_pipeline.is_empty() {
                let positions: Vec<[i32; 2]> = executor
                    .forced_pipeline
                    .queue
                    .iter()
                    .map(|fp| fp.coordinates)
                    .collect();

                let unique_positions: BTreeSet<[i32; 2]> = positions.iter().copied().collect();

                assert_eq!(
                    positions.len(),
                    unique_positions.len(),
                    "Found duplicate positions in forced pipeline: {positions:?}"
                );
            }
        }
        Ok(())
    }

    // Validates forced position processing helps prevent contradictions
    // Verified by confirming system runs without errors when forced positions are detected
    #[test]
    fn test_forced_position_prevents_contradiction() -> crate::TestResult {
        let mut executor = GreedyStochastic::new(654)?;

        let mut had_forced_positions = false;

        for i in 0..50 {
            if !executor.forced_pipeline.is_empty() {
                had_forced_positions = true;
            }

            executor
                .run_iteration()
                .map_err(|e| format!("iteration {i}: {e}"))?;
        }

        assert!(
            had_forced_positions,
            "No forced positions were detected during the test"
        );
        Ok(())
    }

    // Tests weighted choice falls back to the first index when no weight is
    // positive and otherwise never picks a zero weight
    #[test]
    fn test_weighted_choice_handles_degenerate_weights() {
        use greedytile::algorithm::executor::RandomSelector;

        let mut selector = RandomSelector::new(7);

        assert_eq!(selector.weighted_choice(&[]), 0);
        assert_eq!(selector.weighted_choice(&[0.0, 0.0]), 0);
        for _ in 0..50 {
            assert_eq!(selector.weighted_choice(&[0.0, 3.0, 0.0]), 1);
        }
    }

    // Tests log-weighted choice copes with no weights and with weights so far
    // apart that the smaller ones underflow to zero
    #[test]
    fn test_log_weighted_choice_handles_degenerate_weights() {
        use greedytile::algorithm::executor::RandomSelector;

        let mut selector = RandomSelector::new(7);

        assert_eq!(selector.log_weighted_choice(&[]), 0);
        for _ in 0..50 {
            assert_eq!(selector.log_weighted_choice(&[-1000.0, 0.0, -1000.0]), 1);
        }
    }

    // Tests the same seed gives the same sequence of draws
    #[test]
    fn test_random_selector_is_deterministic_per_seed() {
        use greedytile::algorithm::executor::RandomSelector;

        let weights = [1.0, 2.0, 3.0, 4.0];
        let draw = |seed| {
            let mut selector = RandomSelector::new(seed);
            (0..32)
                .map(|_| selector.weighted_choice(&weights))
                .collect::<Vec<_>>()
        };

        let first = draw(11);
        assert_eq!(first, draw(11));
        assert!(first.iter().all(|&index| index < weights.len()));
    }

    // Tests exporting a visualization that was never enabled is an error
    #[test]
    fn test_export_visualization_requires_it_enabled() -> crate::TestResult {
        let executor = GreedyStochastic::new(42)?;

        let result = executor.export_visualization("unused.gif");

        assert!(matches!(
            result,
            Err(greedytile::AlgorithmError::InvalidParameter {
                parameter: "visualization",
                ..
            })
        ));
        Ok(())
    }

    // Tests a prefilled tile is placed before anything else, and is placed
    // again after deadlock resolution removes it
    #[test]
    fn test_prefill_is_placed_first_and_restored_after_deadlock() -> crate::TestResult {
        use greedytile::io::prefill::{PrefillData, PrefillPlacement};
        use greedytile::spatial::grid::BoundingBox;
        use std::collections::{BTreeMap, VecDeque};

        let mut executor = GreedyStochastic::new(42)?;
        executor.enable_visualization(10);
        executor.enable_analysis();

        let position = [2, -3];
        let tile_reference = 2;
        executor.apply_prefill(PrefillData {
            placement_queue: VecDeque::from([PrefillPlacement {
                world_position: position,
                tile_reference,
            }]),
            protected_positions: BTreeMap::from([(position, tile_reference)]),
            bounds: BoundingBox {
                min: position,
                max: position,
            },
        })?;

        assert!(executor.run_iteration()?);
        assert_eq!(executor.selection_coordinates, position);
        assert_eq!(executor.selected_cell_reference, tile_reference);

        let index = [
            usize::try_from(position[0] + executor.system_offset[0])?,
            usize::try_from(position[1] + executor.system_offset[1])?,
        ];
        // A locked cell holds its tile reference above the base value of 1
        let placed = executor.grid_state.locked_tiles.get(index).copied();
        assert_eq!(placed, Some(3));
        assert!(
            executor
                .analysis
                .as_ref()
                .is_some_and(|analysis| analysis.event_count() > 0),
            "the placement's surroundings are recorded"
        );

        executor.resolve_deadlock(index, executor.iteration);
        assert_eq!(
            executor.grid_state.locked_tiles.get(index).copied(),
            Some(1),
            "deadlock resolution unlocks the cell"
        );
        assert!(
            executor.visualization.as_ref().is_some_and(|viz| viz
                .get_placements()
                .iter()
                .any(|event| event.tile_ref.is_none())),
            "the removal is recorded for the replay"
        );

        assert!(executor.run_iteration()?);
        assert_eq!(executor.selection_coordinates, position);
        assert_eq!(
            executor.grid_state.locked_tiles.get(index).copied(),
            placed,
            "the protected tile is placed again"
        );
        Ok(())
    }
}
