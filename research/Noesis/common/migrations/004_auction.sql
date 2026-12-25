-- Aggregate round quantities can exceed the limit of an individual order.
ALTER TABLE rounds
    ALTER COLUMN matched_n_tasks TYPE BIGINT,
    ALTER COLUMN unfilled_bid_n_tasks TYPE BIGINT,
    ALTER COLUMN unfilled_ask_n_tasks TYPE BIGINT;

-- Residual supply is computed from the immutable allocation history.
CREATE INDEX IF NOT EXISTS contracts_ask_order_idx ON contracts (ask_order_id);
