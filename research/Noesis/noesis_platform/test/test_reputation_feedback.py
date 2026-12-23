"""
Exercise the durable verdict-to-auction feedback loop on PostgreSQL.
"""

import unittest.mock as umock

import psycopg

import helpers.hunit_test as hunitest

import research.Noesis.common.test.noesis_test_utils as rnctnteut
import research.Noesis.noesis_platform.auction_service as rnnpauser


class Test_reputation_feedback(hunitest.TestCase):
    """
    Verify score decay, exclusion, cooldown, and recovery.
    """

    def test1(self) -> None:
        """
        Consume valid verdicts once and recover through future auctions.
        """

        async def check(pool) -> None:
            await rnctnteut.add_account(pool, "buyer", "buyer", "fixture-buyer")
            await rnctnteut.add_seller(pool, "seller", "provider", "Provider")

            async def submit(tiers):
                async with pool.connection() as conn:
                    for tier in tiers:
                        await conn.execute(
                            "INSERT INTO asks (seller_id,n_tasks,c_level,l_typical,r_typical,p_min)"
                            " VALUES ('seller',100,%s,1,0.95,1)",
                            (tier,),
                        )
                        await conn.execute(
                            "INSERT INTO bids (account_id,n_tasks,c_level_min,l_max,r_min,p_max)"
                            " VALUES ('buyer',1,%s,2,0.9,3),('buyer',1,%s,2,0.9,3)",
                            (tier, tier),
                        )
                rounds = await rnnpauser.clear_round(pool)
                return await rnctnteut.fetch_all(
                    pool,
                    "SELECT contract_id FROM contracts WHERE round_id = ANY(%s)"
                    " ORDER BY contract_id",
                    rounds,
                )

            async def verdict(contract_id, result, disposition="VALID"):
                async with pool.connection() as conn:
                    await conn.execute(
                        "UPDATE contracts SET state=%s WHERE contract_id=%s",
                        (result, contract_id),
                    )
                    await conn.execute(
                        "INSERT INTO contract_verdicts (contract_id,n,n_canary,verdict,reason,checker_disposition)"
                        " VALUES (%s,0,0,%s,'fixture',%s)",
                        (contract_id, result, disposition),
                    )

            async def seller():
                return (
                    await rnctnteut.fetch_all(
                        pool,
                        "SELECT reputation,state,probation_passes FROM sellers",
                    )
                )[0]

            # Two initial contracts; one failure does not block.
            first, second = await submit(["standard"])
            await verdict(first[0], "FAILED")
            await rnnpauser.clear_round(pool)
            score, state, passes = await seller()
            self.assertAlmostEqual(score, 0.56)
            self.assertEqual((state, passes), ("eligible", 0))
            # Replaying the same persisted verdict has no effect.
            await rnnpauser.clear_round(pool)
            self.assertEqual(await seller(), (score, state, passes))
            await verdict(second[0], "FAILED")
            # Inject a transaction failure after feedback but before commit.
            async with pool.connection() as conn:
                await conn.execute(
                    "INSERT INTO bids (account_id,n_tasks,c_level_min,l_max,r_min,p_max)"
                    " VALUES ('buyer',1,'standard',2,0.9,3)"
                )
            with (
                umock.patch.object(
                    rnnpauser,
                    "_store_tier",
                    side_effect=psycopg.OperationalError("fixture"),
                ),
                self.assertRaises(psycopg.OperationalError),
            ):
                await rnnpauser.clear_round(pool)
            self.assertEqual(await seller(), (score, state, passes))
            # Submit a new bid; the newly blocked seller cannot fill it.
            self.assertEqual(await submit(["standard"]), [])
            score, state, passes = await seller()
            self.assertAlmostEqual(score, 0.392)
            self.assertEqual(state, "blocked")
            # Five more ticks, including empty books. The sixth admits probation.
            for _ in range(5):
                self.assertEqual(await rnnpauser.clear_round(pool), [])
                self.assertEqual((await seller())[1], "blocked")
            contracts = await submit(["standard", "premium"])
            self.assertEqual(len(contracts), 1)
            self.assertEqual(await seller(), (0.5, "probation", 0))
            # Probation is capped at one fill across tiers until three passes.
            for i in range(3):
                await verdict(contracts[0][0], "PASSED")
                contracts = await submit(["standard", "premium"])
                if i < 2:
                    self.assertEqual(len(contracts), 1)
                    self.assertEqual((await seller())[1:], ("probation", i + 1))
            self.assertEqual(len(contracts), 4)
            self.assertEqual((await seller())[1:], ("eligible", 0))
            # Insufficient evidence and invalid checker outcomes cannot change scores.
            await verdict(contracts[0][0], "INSUFFICIENT")
            await verdict(contracts[1][0], "FAILED", "CHECKER_UNHEALTHY")
            manual = await rnctnteut.add_contract(pool, "buyer", "seller")
            await verdict(manual, "FAILED")
            before = await seller()
            await rnnpauser.clear_round(pool)
            self.assertEqual(await seller(), before)
            self.assertEqual(
                await rnctnteut.fetch_all(
                    pool, "SELECT count(*) FROM reputation_events"
                ),
                [(6,)],
            )
            # A failure among valid passes should not exclude an otherwise
            # healthy seller who completed probation.
            await verdict(contracts[2][0], "PASSED")
            await verdict(contracts[3][0], "FAILED")
            await rnnpauser.clear_round(pool)
            self.assertEqual((await seller())[1:], ("eligible", 0))
            self.assertAlmostEqual(
                (await seller())[0], 0.7 * (0.7 * before[0] + 0.3)
            )

        rnctnteut.run_with_clean_db(self, check)
