from decimal import Decimal
import unittest

import pytest

pytest.importorskip("market_connector")

from hummingbot.connector.exchange.kraken_mc.kraken_mc_exchange import KrakenMcExchange  # noqa: E402


class KrakenMcExchangeTests(unittest.TestCase):
    def setUp(self):
        self.exchange = KrakenMcExchange(
            kraken_mc_api_key="key",
            kraken_mc_secret_key="secret",
            kraken_mc_api_tier="Pro",
            trading_pairs=["ETH-USDC"],
            client_config_map=object(),  # tolerated, ignored
        )

    def test_name_and_pairs(self):
        self.assertEqual("kraken_mc", self.exchange.name)
        self.assertEqual(["ETH-USDC"], self.exchange.trading_pairs)

    def test_keys_are_deprefixed_to_canonical(self):
        self.assertEqual(
            {"kraken_api_key": "key", "kraken_secret_key": "secret", "kraken_api_tier": "Pro"},
            self.exchange._config,
        )

    def test_linked_allocator_inputs(self):
        self.assertEqual("key", self.exchange._linked_account_key)
        self.assertEqual(0, self.exchange._linked_host_slot)
        slotted = KrakenMcExchange(kraken_mc_api_key="key", kraken_mc_secret_key="secret", kraken_mc_host_slot=7)
        self.assertEqual(7, slotted._linked_host_slot)

    def test_core_options(self):
        self.assertEqual(60.0, self.exchange._core_options["unknown_order_grace"])
        self.assertTrue(self.exchange._core_options["own_trades_ws"])

    def test_descriptor_fees_and_not_ready_before_start(self):
        # Kraken Pro spot Tier 1 defaults: maker 0.004 / taker 0.008 (mc#376)
        self.assertEqual(Decimal("0.004"), self.exchange._descriptor.default_maker_fee)
        self.assertFalse(self.exchange.ready)
        self.assertEqual(5, len(self.exchange.status_dict))
