"""Focused tests for physics, YOLO and shared speech coordination."""

import unittest

from alert_coordinator import (
    dispatch_next_alert,
    enqueue_alert,
    generate_road_risk_event,
)


class AlertCoordinatorTests(unittest.TestCase):
    def make_road_event(self, **overrides):
        values = {
            "safe_speed": 50,
            "current_speed": 75,
            "risk_score": 60,
            "stopping_distance": 40,
            "curve_distance": None,
            "gps_valid": True,
        }
        values.update(overrides)
        return generate_road_risk_event(**values)

    def test_road_overspeed_event_uses_physics_results(self):
        event = self.make_road_event()
        self.assertEqual(event["key"], "road:overspeed")
        self.assertEqual(event["priority"], 70)

    def test_curve_within_stopping_distance_is_urgent(self):
        event = self.make_road_event(curve_distance=25)
        self.assertEqual(event["kind"], "imminent_curve")
        self.assertEqual(event["priority"], 100)

    def test_invalid_or_nonfinite_gps_physics_cannot_create_event(self):
        self.assertIsNone(self.make_road_event(gps_valid=False))
        self.assertIsNone(self.make_road_event(current_speed=float("nan")))

    def test_yolo_event_passes_through_queue(self):
        state = {}
        event = {"key": "vision:person", "priority": 88, "cooldown": 5}
        self.assertTrue(enqueue_alert(state, event, "Person detected", "English", now=100))
        spoken = dispatch_next_alert(state, now=100)
        self.assertEqual(spoken["key"], "vision:person")
        self.assertEqual(spoken["message"], "Person detected")

    def test_simultaneous_events_dispatch_by_priority_without_dropping_high(self):
        state = {}
        enqueue_alert(state, {"key": "vision:car", "priority": 76, "cooldown": 5}, "Car detected", "English", now=100)
        first = dispatch_next_alert(state, now=100)
        self.assertEqual(first["key"], "vision:car")

        enqueue_alert(state, {"key": "road:curve", "priority": 100, "cooldown": 12}, "Curve warning", "English", now=101)
        self.assertIsNone(dispatch_next_alert(state, now=101))
        queued = state["alert_queue"]
        self.assertEqual([item["key"] for item in queued], ["road:curve"])
        second = dispatch_next_alert(state, now=first["queued_at"] + 10)
        self.assertEqual(second["key"], "road:curve")

    def test_simultaneous_queued_events_choose_highest_priority_first(self):
        state = {}
        enqueue_alert(state, {"key": "vision:car", "priority": 76, "cooldown": 5}, "Car detected", "English", now=100)
        enqueue_alert(state, {"key": "road:urgent", "priority": 100, "cooldown": 12}, "Urgent curve", "English", now=100)
        self.assertEqual(dispatch_next_alert(state, now=100)["key"], "road:urgent")
        self.assertEqual(state["alert_queue"][0]["key"], "vision:car")

    def test_event_specific_cooldown_and_speech_busy_window(self):
        state = {}
        event = {"key": "vision:car", "priority": 76, "cooldown": 5}
        self.assertTrue(enqueue_alert(state, event, "Car ahead", "English", now=100))
        first = dispatch_next_alert(state, now=100)
        self.assertFalse(enqueue_alert(state, event, "Car ahead", "English", now=102))
        other = {"key": "road:overspeed", "priority": 70, "cooldown": 15}
        self.assertTrue(enqueue_alert(state, other, "Slow down", "English", now=100.5))
        self.assertIsNone(dispatch_next_alert(state, now=101))
        next_speech = dispatch_next_alert(state, now=first["queued_at"] + 10)
        self.assertEqual(next_speech["key"], "road:overspeed")


if __name__ == "__main__":
    unittest.main()
