-- Logical auctions advance once per successful clearing transaction, even
-- when the book is empty or spans multiple tiers.
CREATE TABLE market_clock (
    singleton BOOLEAN PRIMARY KEY CHECK (singleton),
    tick BIGINT NOT NULL CHECK (tick >= 0)
);
INSERT INTO market_clock (singleton, tick) VALUES (TRUE, 0);

ALTER TABLE rounds ADD COLUMN auction_tick BIGINT;
ALTER TABLE sellers ADD COLUMN probation_started_tick BIGINT;
-- blocked_until_round now refers to the logical auction tick.
ALTER TABLE reputation_events ADD COLUMN auction_tick BIGINT;
CREATE UNIQUE INDEX reputation_events_contract_idx
    ON reputation_events (contract_id) WHERE contract_id IS NOT NULL;
UPDATE sellers SET probation_started_tick = 0 WHERE state = 'probation';
