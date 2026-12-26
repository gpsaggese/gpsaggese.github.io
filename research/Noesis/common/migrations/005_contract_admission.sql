-- Count admitted buyer attempts independently of canary traffic.
ALTER TABLE contracts
    ADD COLUMN buyer_tasks_started BIGINT NOT NULL DEFAULT 0
        CHECK (buyer_tasks_started >= 0);

-- Preserve the capacity already used by contracts served before this migration.
UPDATE contracts c
SET buyer_tasks_started = counts.n
FROM (
    SELECT contract_id, COUNT(*) AS n
    FROM requests
    WHERE contract_id IS NOT NULL AND NOT is_canary
    GROUP BY contract_id
) counts
WHERE c.contract_id = counts.contract_id;
