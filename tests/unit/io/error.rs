//! Tests for error types including source chaining and message formatting

#[cfg(test)]
mod tests {
    use greedytile::AlgorithmError;
    use std::error::Error;

    // Tests error source chaining works correctly
    // Verified by breaking source chain
    #[test]
    fn test_error_source_chain() {
        let io_error = std::io::Error::new(std::io::ErrorKind::NotFound, "file not found");
        let error = AlgorithmError::FileSystem {
            path: "/tmp/test.png".into(),
            operation: "read",
            source: io_error,
        };

        assert!(error.source().is_some());
    }

    // Tests NoValidPositions error formatting
    // Verified by omitting iteration from message
    #[test]
    fn test_no_valid_positions_error() {
        let error = AlgorithmError::NoValidPositions {
            iteration: 42,
            grid_dimensions: (10, 20),
        };

        let message = error.to_string();
        assert!(message.contains("iteration 42"));
        assert!(message.contains("10x20"));
    }

    // Tests InvalidParameter error contains all fields
    // Verified by omitting value from message
    #[test]
    fn test_invalid_parameter_error() {
        let error = AlgorithmError::InvalidParameter {
            parameter: "tile_size",
            value: "-1".to_string(),
            reason: "must be positive".to_string(),
        };

        let message = error.to_string();
        assert!(message.contains("tile_size"));
        assert!(message.contains("-1"));
        assert!(message.contains("must be positive"));
    }

    // Tests ImageExport error with IO source
    // Verified by excluding source error from message
    #[test]
    fn test_image_export_error() -> crate::TestResult {
        use std::path::PathBuf;

        let image_error = image::ImageError::IoError(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "access denied",
        ));

        let error = AlgorithmError::ImageExport {
            path: PathBuf::from("/restricted/output.png"),
            source: image_error,
        };

        let message = error.to_string();
        assert!(message.contains("/restricted/output.png"));
        assert!(error.source().is_some());

        let _source_error = error.source().ok_or("error has no source")?;
        assert!(
            message.contains("Permission denied")
                || message.contains("permission denied")
                || message.contains("access denied"),
            "Error message should include source error details: {message}"
        );
        Ok(())
    }

    // Tests Computation error formatting
    // Verified by omitting reason from message
    #[test]
    fn test_computation_error() {
        let error = AlgorithmError::Computation {
            operation: "matrix multiplication",
            reason: "dimensions mismatch".to_string(),
        };

        let message = error.to_string();
        assert!(message.contains("matrix multiplication"));
        assert!(message.contains("dimensions mismatch"));
    }

    // Tests that error context properly enriches errors with position information
    // Verified by removing position context application in with_context
    #[test]
    fn test_error_context_with_position() -> crate::TestResult {
        use greedytile::io::error::{ErrorContext, WithContext};

        let error = AlgorithmError::NoValidPositions {
            iteration: 10,
            grid_dimensions: (50, 50),
        };

        let context = ErrorContext {
            iteration: Some(42),
            position: Some([100, 200]),
            grid_position: Some([10, 20]),
            operation: Some("pattern matching"),
        };

        let enriched = std::result::Result::<(), AlgorithmError>::Err(error).with_context(context);

        let Err(AlgorithmError::NoValidPositions { iteration, .. }) = enriched else {
            return Err(format!("expected NoValidPositions, got {enriched:?}").into());
        };
        assert_eq!(iteration, 42);
        Ok(())
    }

    // Tests helper functions create properly formatted errors
    // Verified by changing helper function implementations
    #[test]
    fn test_error_helper_functions() -> crate::TestResult {
        use greedytile::io::error::{computation_error, invalid_parameter};

        let param_err = invalid_parameter("width", &-5, &"must be positive");
        let AlgorithmError::InvalidParameter {
            parameter,
            value,
            reason,
        } = param_err
        else {
            return Err(format!("expected InvalidParameter, got {param_err:?}").into());
        };
        assert_eq!(parameter, "width");
        assert_eq!(value, "-5");
        assert_eq!(reason, "must be positive");

        let comp_err = computation_error("entropy calculation", &"division by zero");
        let AlgorithmError::Computation {
            operation,
            reason: comp_reason,
        } = comp_err
        else {
            return Err(format!("expected Computation, got {comp_err:?}").into());
        };
        assert_eq!(operation, "entropy calculation");
        assert_eq!(comp_reason, "division by zero");
        Ok(())
    }

    // Tests the message of each variant not covered above
    #[test]
    fn test_display_names_each_failure() {
        let cases = [
            (
                AlgorithmError::ImageLoad {
                    path: "in.png".into(),
                    source: image::ImageError::IoError(std::io::Error::other("decode failed")),
                },
                "Failed to load image 'in.png': decode failed",
            ),
            (
                AlgorithmError::InvalidSourceData {
                    reason: "image is empty".to_string(),
                },
                "Invalid source data: image is empty",
            ),
            (
                AlgorithmError::InvalidTileIndex {
                    index: 9,
                    max_tiles: 4,
                },
                "Tile index 9 is out of bounds (max: 4)",
            ),
            (
                AlgorithmError::FileSystem {
                    path: "out".into(),
                    operation: "create file",
                    source: std::io::Error::other("disk full"),
                },
                "File system error during create file on 'out': disk full",
            ),
        ];

        for (error, expected) in cases {
            assert_eq!(error.to_string(), expected);
        }
    }

    // Tests only the variants wrapping another error report a source
    #[test]
    fn test_source_only_for_wrapped_errors() {
        let wrapped = AlgorithmError::ImageLoad {
            path: "in.png".into(),
            source: image::ImageError::IoError(std::io::Error::other("decode failed")),
        };
        assert!(wrapped.source().is_some());

        let plain = AlgorithmError::InvalidSourceData {
            reason: "image is empty".to_string(),
        };
        assert!(plain.source().is_none());
    }

    // Tests I/O and image errors convert with a placeholder path
    #[test]
    fn test_conversions_from_io_and_image_errors() -> crate::TestResult {
        let from_io = AlgorithmError::from(std::io::Error::other("disk full"));
        let AlgorithmError::FileSystem {
            path, operation, ..
        } = &from_io
        else {
            return Err(format!("expected FileSystem, got {from_io:?}").into());
        };
        assert_eq!(path.to_str(), Some("<unknown>"));
        assert_eq!(*operation, "unknown");
        assert!(from_io.to_string().contains("disk full"));

        let from_image = AlgorithmError::from(image::ImageError::IoError(std::io::Error::other(
            "decode failed",
        )));
        let AlgorithmError::ImageLoad {
            path: image_path, ..
        } = &from_image
        else {
            return Err(format!("expected ImageLoad, got {from_image:?}").into());
        };
        assert_eq!(image_path.to_str(), Some("<unknown>"));
        Ok(())
    }

    // Tests with_operation converts a foreign error and leaves a success alone
    #[test]
    fn test_with_operation_converts_the_error() {
        use greedytile::io::error::WithContext;

        let failed: std::result::Result<(), std::io::Error> =
            Err(std::io::Error::other("disk full"));
        assert!(matches!(
            failed.with_operation("write"),
            Err(AlgorithmError::FileSystem { .. })
        ));

        let succeeded: std::result::Result<u8, std::io::Error> = Ok(5);
        assert!(matches!(succeeded.with_operation("write"), Ok(5)));
    }

    // Tests the path helper builds a parameter error carrying the message
    #[test]
    fn test_io_error_helper() {
        let error = greedytile::io::error::io_error("Target must be a PNG file or directory");

        assert_eq!(
            error.to_string(),
            "Invalid parameter 'path' = '': Target must be a PNG file or directory"
        );
    }
}
