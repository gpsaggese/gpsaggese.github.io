-- Historical rows and canaries have no buyer-side gateway wait measurement.
ALTER TABLE requests ADD COLUMN gateway_wait_ms DOUBLE PRECISION
    CHECK (gateway_wait_ms >= 0);
