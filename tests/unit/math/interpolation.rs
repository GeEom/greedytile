//! Tests that the cubic spline fits its points and clamps outside them

#[cfg(test)]
mod tests {
    use crate::math::interpolation::Cubic;

    // Verified by removing the cubic term, which makes the spline linear
    #[test]
    fn test_cubic_interpolation_passes_through_data_points_and_interpolates_smoothly()
    -> crate::TestResult {
        let x_values = vec![-1.0, 0.0, 1.0, 2.0, 3.0];
        let y_values = vec![4.0, 1.0, 0.0, 1.0, 4.0];

        let cubic = Cubic::new(x_values.clone(), y_values.clone())?;

        for (x, y) in x_values.iter().zip(y_values.iter()) {
            let interpolated = cubic.evaluate(*x)?;
            assert!(
                (interpolated - y).abs() < 1e-10,
                "Interpolation should pass through data point ({x}, {y}), got {interpolated}"
            );
        }

        let test_x = 0.5;
        let interpolated = cubic.evaluate(test_x)?;
        assert!(
            interpolated > 0.0 && interpolated < 0.5,
            "Interpolation at x={test_x} should be between adjacent y values, got {interpolated}"
        );

        assert!(
            (cubic.evaluate(-2.0)? - 4.0).abs() < f64::EPSILON,
            "Should clamp to first y value for x < min"
        );
        assert!(
            (cubic.evaluate(4.0)? - 4.0).abs() < f64::EPSILON,
            "Should clamp to last y value for x > max"
        );

        let mid_point = cubic.evaluate(1.5)?;
        assert!(
            mid_point > 0.0 && mid_point < 1.0,
            "Interpolation should preserve monotonicity in [1,2]"
        );
        Ok(())
    }

    // Tests construction rejects mismatched lengths and fewer than two points
    #[test]
    fn test_cubic_rejects_unusable_points() {
        use greedytile::math::interpolation::Cubic;

        let cases = [
            (
                vec![0.0, 1.0, 2.0],
                vec![0.0, 1.0],
                "Interpolation error: x_values and y_values must have the same length",
            ),
            (
                vec![0.0],
                vec![0.0],
                "Interpolation error: Need at least 2 points for interpolation",
            ),
            (
                Vec::new(),
                Vec::new(),
                "Interpolation error: Need at least 2 points for interpolation",
            ),
        ];

        for (x_values, y_values, expected) in cases {
            let message = Cubic::new(x_values, y_values)
                .err()
                .map(|error| error.to_string());
            assert_eq!(message.as_deref(), Some(expected));
        }
    }

    // Tests evaluation outside the points holds the nearest end's value
    #[test]
    fn test_cubic_clamps_outside_the_points() -> crate::TestResult {
        use greedytile::math::interpolation::Cubic;

        let spline = Cubic::new(vec![1.0, 2.0, 4.0], vec![10.0, 20.0, 5.0])?;
        let close = |actual: f64, expected: f64| (actual - expected).abs() < 1e-12;

        assert!(close(spline.evaluate(-3.0)?, 10.0));
        assert!(close(spline.evaluate(1.0)?, 10.0));
        assert!(close(spline.evaluate(4.0)?, 5.0));
        assert!(close(spline.evaluate(99.0)?, 5.0));
        Ok(())
    }
}
