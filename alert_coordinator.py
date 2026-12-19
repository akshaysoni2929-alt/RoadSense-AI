"""Shared per-session event generation, cooldown, priority and speech queue."""

import math
import time


ALERT_SPEECH_RATE_WPS = 2.0
ALERT_SPEECH_BUFFER_SECONDS = 1.5


def generate_road_risk_event(
    safe_speed,
    current_speed,
    risk_score,
    stopping_distance,
    curve_distance,
    gps_valid,
):
    """Create one prioritized road event from valid GPS and physics outputs."""
    if not gps_valid:
        return None

    values = (safe_speed, current_speed, risk_score, stopping_distance)
    try:
        safe_speed, current_speed, risk_score, stopping_distance = map(
            float, values
        )
    except (TypeError, ValueError, OverflowError):
        return None

    if not all(math.isfinite(value) for value in (
        safe_speed, current_speed, risk_score, stopping_distance
    )):
        return None
    if safe_speed < 0 or current_speed < 0 or stopping_distance < 0:
        return None
    if not 0 <= risk_score <= 100:
        return None

    valid_curve_distance = None
    if curve_distance is not None:
        try:
            candidate = float(curve_distance)
        except (TypeError, ValueError, OverflowError):
            candidate = math.nan
        if math.isfinite(candidate) and candidate >= 0:
            valid_curve_distance = candidate

    overspeed = current_speed > safe_speed
    if (overspeed and valid_curve_distance is not None
            and valid_curve_distance <= stopping_distance):
        return {
            "key": "road:imminent_curve",
            "priority": 100,
            "cooldown": 12,
            "kind": "imminent_curve",
            "curve_distance": valid_curve_distance,
        }
    if overspeed and valid_curve_distance is not None:
        return {
            "key": "road:curve_speed",
            "priority": 90,
            "cooldown": 15,
            "kind": "curve_speed",
            "curve_distance": valid_curve_distance,
        }
    if risk_score >= 70:
        return {
            "key": "road:high_risk",
            "priority": 80,
            "cooldown": 20,
            "kind": "high_risk",
            "curve_distance": None,
        }
    if overspeed:
        return {
            "key": "road:overspeed",
            "priority": 70,
            "cooldown": 15,
            "kind": "overspeed",
            "curve_distance": None,
        }
    if risk_score >= 50:
        return {
            "key": "road:elevated_risk",
            "priority": 55,
            "cooldown": 30,
            "kind": "elevated_risk",
            "curve_distance": None,
        }
    return None


def enqueue_alert(session_state, event, message, language, now=None):
    """Queue a spoken event unless its own cooldown or pending copy applies."""
    if not event or not message:
        return False
    now = time.time() if now is None else float(now)
    key = str(event["key"])
    cooldown = max(0.0, float(event.get("cooldown", 0)))
    sent = session_state.setdefault("alert_last_sent", {})
    if key in sent and now - float(sent[key] or 0) < cooldown:
        return False

    queue = session_state.setdefault("alert_queue", [])
    if any(item["key"] == key for item in queue):
        return False

    queue.append({
        "key": key,
        "priority": int(event.get("priority", 0)),
        "cooldown": cooldown,
        "message": str(message),
        "language": language,
        "queued_at": now,
        "sequence": session_state.setdefault("alert_sequence", 0),
    })
    session_state["alert_sequence"] += 1
    return True


def dispatch_next_alert(session_state, now=None):
    """Reserve and return the next queued alert when current speech can finish."""
    now = time.time() if now is None else float(now)
    busy_until = float(session_state.get("alert_speech_busy_until", 0) or 0)
    if now < busy_until:
        return None

    queue = session_state.setdefault("alert_queue", [])
    if not queue:
        return None

    # Higher priority first; preserve FIFO ordering for equal priority.
    index = max(
        range(len(queue)),
        key=lambda i: (queue[i]["priority"], -queue[i]["sequence"])
    )
    event = queue.pop(index)
    duration = (
        max(1, len(event["message"].split())) / ALERT_SPEECH_RATE_WPS
        + ALERT_SPEECH_BUFFER_SECONDS
    )
    session_state["alert_speech_busy_until"] = now + duration
    session_state.setdefault("alert_last_sent", {})[event["key"]] = now
    return event


def clear_pending_alerts(session_state, key_prefix):
    """Remove queued events for a source that is no longer trustworthy."""
    queue = session_state.setdefault("alert_queue", [])
    session_state["alert_queue"] = [
        event for event in queue
        if not event["key"].startswith(key_prefix)
    ]
