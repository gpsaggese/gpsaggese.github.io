-- Support bounded history reads per seller, newest first.
CREATE INDEX reputation_events_seller_history_idx
    ON reputation_events (seller_id, id DESC);
