-- One shared pilot per database. Restarting a worker cannot reset its budget.
CREATE TABLE pilot_policy (
    singleton BOOLEAN PRIMARY KEY DEFAULT TRUE CHECK (singleton),
    global_requests BIGINT NOT NULL CHECK (global_requests > 0),
    buyer_requests BIGINT NOT NULL CHECK (buyer_requests > 0),
    global_usd NUMERIC NOT NULL CHECK (global_usd > 0),
    buyer_usd NUMERIC NOT NULL CHECK (buyer_usd > 0),
    call_usd NUMERIC NOT NULL CHECK (call_usd > 0),
    paid BOOLEAN NOT NULL
);

-- A request row starts as a reservation. An unknown charge keeps its hold.
-- Only identifiers, fixed outcome codes and accounting data belong here.
CREATE TABLE pilot_events (
    event_id BIGSERIAL PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
    completed_at TIMESTAMPTZ,
    event TEXT NOT NULL,
    status TEXT NOT NULL,
    buyer_id TEXT,
    bid_order_id BIGINT,
    ask_order_id BIGINT,
    round_id BIGINT,
    contract_id BIGINT,
    request_id BIGINT UNIQUE,
    probe_id BIGINT,
    reserved_usd NUMERIC CHECK (reserved_usd > 0),
    actual_usd NUMERIC CHECK (actual_usd >= 0),
    attribution_mismatch BOOLEAN
);
CREATE INDEX pilot_events_requests ON pilot_events (buyer_id)
    WHERE event = 'request';
-- Health checks poll every few seconds. Keep one row per service, whose
-- completed_at is the last successful check.
CREATE UNIQUE INDEX pilot_events_health ON pilot_events (status)
    WHERE event = 'health';

CREATE FUNCTION record_pilot_market_event() RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    IF TG_TABLE_NAME = 'bids' THEN
        INSERT INTO pilot_events (event, status, buyer_id, bid_order_id)
        VALUES ('bid', 'submitted', NEW.account_id, NEW.order_id);
    ELSIF TG_TABLE_NAME = 'asks' THEN
        INSERT INTO pilot_events (event, status, ask_order_id)
        VALUES ('ask', 'submitted', NEW.order_id);
    ELSIF TG_TABLE_NAME = 'rounds' THEN
        INSERT INTO pilot_events (event, status, round_id)
        VALUES ('round', CASE WHEN NEW.matched_n_tasks = 0 THEN 'unmatched'
                              ELSE 'cleared' END, NEW.round_id);
    ELSE
        INSERT INTO pilot_events
            (event, status, buyer_id, bid_order_id, ask_order_id, round_id, contract_id)
        VALUES ('contract', NEW.state, NEW.buyer_account_id, NEW.bid_order_id,
                NEW.ask_order_id, NEW.round_id, NEW.contract_id);
    END IF;
    RETURN NEW;
END;
$$;

CREATE TRIGGER pilot_bid AFTER INSERT ON bids
    FOR EACH ROW EXECUTE FUNCTION record_pilot_market_event();
CREATE TRIGGER pilot_ask AFTER INSERT ON asks
    FOR EACH ROW EXECUTE FUNCTION record_pilot_market_event();
CREATE TRIGGER pilot_round AFTER INSERT ON rounds
    FOR EACH ROW EXECUTE FUNCTION record_pilot_market_event();
CREATE TRIGGER pilot_contract AFTER INSERT ON contracts
    FOR EACH ROW EXECUTE FUNCTION record_pilot_market_event();
-- Every admission rewrites the state, so record only actual transitions.
CREATE TRIGGER pilot_contract_state AFTER UPDATE OF state ON contracts
    FOR EACH ROW WHEN (OLD.state IS DISTINCT FROM NEW.state)
    EXECUTE FUNCTION record_pilot_market_event();
