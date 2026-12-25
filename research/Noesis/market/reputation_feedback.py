"""
Apply durable contract verdicts to seller reputation in the auction transaction.

Import as:

import research.Noesis.market.reputation_feedback as rnmrefe
"""

import psycopg

_DECAY = 0.3
MIN_REPUTATION = 0.5
COOLDOWN_TICKS = 6
PROBATION_PASSES_REQUIRED = 3


async def advance_reputation(conn: psycopg.AsyncConnection) -> int:
    """
    Advance the logical auction clock and apply previously unconsumed verdicts.

    The caller holds the auction advisory lock and owns the transaction.
    """
    cursor = await conn.execute(
        "UPDATE market_clock SET tick = tick + 1 RETURNING tick"
    )
    (tick,) = await cursor.fetchone()
    cursor = await conn.execute(
        "SELECT c.contract_id, c.seller_id, c.round_id, r.auction_tick, v.verdict"
        " FROM contract_verdicts v JOIN contracts c USING (contract_id)"
        " JOIN rounds r USING (round_id)"
        " WHERE r.auction_tick IS NOT NULL AND v.checker_disposition = 'VALID'"
        " AND v.verdict IN ('PASSED', 'FAILED')"
        " AND NOT EXISTS (SELECT 1 FROM reputation_events e"
        " WHERE e.contract_id = c.contract_id)"
        " ORDER BY v.computed_at, c.contract_id"
    )
    for (
        contract_id,
        seller_id,
        round_id,
        match_tick,
        verdict,
    ) in await cursor.fetchall():
        cursor = await conn.execute(
            "SELECT reputation, state, blocked_until_round, probation_passes,"
            " probation_started_tick FROM sellers WHERE seller_id = %s FOR UPDATE",
            (seller_id,),
        )
        (
            before,
            previous_state,
            blocked_until,
            passes,
            probation_start,
        ) = await cursor.fetchone()
        passed = verdict == "PASSED"
        score = (1 - _DECAY) * before + _DECAY * int(passed)
        state = previous_state
        if state != "blocked" and score < MIN_REPUTATION:
            state = "blocked"
            blocked_until = tick + COOLDOWN_TICKS
            passes = 0
            probation_start = None
        elif state == "probation" and match_tick >= probation_start:
            passes = passes + 1 if passed else 0
            if passes >= PROBATION_PASSES_REQUIRED:
                state = "eligible"
                passes = 0
                probation_start = None
        await conn.execute(
            "UPDATE sellers SET reputation = %s, state = %s,"
            " blocked_until_round = %s, probation_passes = %s,"
            " probation_started_tick = %s WHERE seller_id = %s",
            (score, state, blocked_until, passes, probation_start, seller_id),
        )
        await conn.execute(
            "INSERT INTO reputation_events (seller_id, contract_id, round_id,"
            " rho_before, rho_after, state_before, state_after, auction_tick)"
            " VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
            (
                seller_id,
                contract_id,
                round_id,
                before,
                score,
                previous_state,
                state,
                tick,
            ),
        )
    # Apply outstanding verdicts before granting a cooldown reset. In-flight
    # contracts cannot shorten the block or count toward a later probation.
    cursor = await conn.execute(
        "SELECT seller_id, reputation FROM sellers"
        " WHERE state = 'blocked' AND blocked_until_round <= %s FOR UPDATE",
        (tick,),
    )
    for seller_id, before in await cursor.fetchall():
        await conn.execute(
            "UPDATE sellers SET reputation = %s, state = 'probation',"
            " blocked_until_round = NULL, probation_passes = 0,"
            " probation_started_tick = %s WHERE seller_id = %s",
            (MIN_REPUTATION, tick, seller_id),
        )
        await conn.execute(
            "INSERT INTO reputation_events (seller_id, rho_before, rho_after,"
            " state_before, state_after, auction_tick)"
            " VALUES (%s, %s, %s, 'blocked', 'probation', %s)",
            (seller_id, before, MIN_REPUTATION, tick),
        )
    return tick
