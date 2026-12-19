"""Focused unit tests for phone pairing and GPS payload validation."""

import unittest

from gps_bridge import PairingError, TelemetryBridge, TelemetryError


class TelemetryBridgeTests(unittest.TestCase):
    def setUp(self):
        self.bridge = TelemetryBridge()
        self.now = 1_800_000_000.0
        pairing = self.bridge.create_pairing(now=self.now)
        self.pair_id = pairing["pair_id"]
        self.code = pairing["code"]

    def claim(self):
        return self.bridge.claim_pairing(self.code, now=self.now)

    def valid_fix(self, ts=None):
        return {
            "lat": 22.624,
            "lon": 75.802,
            "acc": 12.5,
            "speed": 8.0,
            "heading": 90.0,
            "ts": (self.now * 1000) if ts is None else ts,
        }

    def test_pair_code_is_one_time_and_token_is_authenticated(self):
        claimed = self.claim()
        with self.assertRaises(PairingError):
            self.bridge.claim_pairing(self.code, now=self.now)

        self.bridge.submit_telemetry(
            claimed["token"], self.valid_fix(), now=self.now
        )
        with self.assertRaises(PairingError):
            self.bridge.submit_telemetry(
                "wrong-token", self.valid_fix(), now=self.now
            )

    def test_out_of_range_coordinates_are_rejected(self):
        token = self.claim()["token"]
        invalid_fix = self.valid_fix()
        invalid_fix["lat"] = 91
        with self.assertRaises(TelemetryError):
            self.bridge.submit_telemetry(
                token, invalid_fix, now=self.now
            )

    def test_null_speed_and_heading_are_preserved(self):
        token = self.claim()["token"]
        fix = self.valid_fix()
        fix["speed"] = None
        fix["heading"] = None
        self.bridge.submit_telemetry(token, fix, now=self.now)
        latest = self.bridge.latest_fix(now=self.now)
        self.assertIsNone(latest["speed"])
        self.assertIsNone(latest["heading"])

    def test_stale_and_duplicate_timestamps_are_rejected(self):
        token = self.claim()["token"]
        stale = self.valid_fix(ts=(self.now - 20) * 1000)
        with self.assertRaises(TelemetryError):
            self.bridge.submit_telemetry(token, stale, now=self.now)

        fix = self.valid_fix()
        self.bridge.submit_telemetry(token, fix, now=self.now)
        with self.assertRaises(TelemetryError):
            self.bridge.submit_telemetry(token, fix, now=self.now)

    def test_pair_code_expires(self):
        with self.assertRaises(PairingError):
            self.bridge.claim_pairing(
                self.code,
                now=self.now + 121
            )


if __name__ == "__main__":
    unittest.main()
