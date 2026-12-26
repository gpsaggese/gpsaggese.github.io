-- Only catalog-managed offers have an expiry. Manual offers remain independent.
ALTER TABLE asks ADD COLUMN supply_expires_at TIMESTAMPTZ;
CREATE UNIQUE INDEX asks_managed_seller_idx ON asks (seller_id)
    WHERE standing AND supply_expires_at IS NOT NULL;
