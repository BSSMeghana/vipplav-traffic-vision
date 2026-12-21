# Tests

Tests will be written before each piece of production behavior. Deterministic
logic—timestamps, class voting, OCR normalization, track aggregation, and CSV
schema validation—will be unit tested without loading ML models.

Model integration tests will use small fixtures or mocks so the normal test
suite remains fast and can run without a GPU.

