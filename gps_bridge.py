"""Private phone-to-laptop GPS bridge for the local RoadSense-AI app.

The HTTP server binds to loopback only. Tailscale Serve can expose it as a
private HTTPS service to the paired Android phone without opening a public
listener or storing location data in an external database.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


BRIDGE_HOST = "127.0.0.1"
BRIDGE_PORT = 8765
PAIR_CODE_TTL_SECONDS = 120
PAIR_TOKEN_TTL_SECONDS = 12 * 60 * 60
MAX_BODY_BYTES = 8192
MAX_PAIR_CLAIM_ATTEMPTS = 5
MAX_ACCURACY_METRES = 100_000.0
MAX_FIX_AGE_SECONDS = 10.0
MAX_FUTURE_SECONDS = 5.0

GPS_ERROR_CODES = {
    "PERMISSION_DENIED",
    "POSITION_UNAVAILABLE",
    "TIMEOUT",
    "SIGNAL_LOST",
    "INVALID_DATA",
    "INSECURE_CONTEXT",
    "UNSUPPORTED",
}


class PairingError(ValueError):
    """Raised when a phone pairing request is expired or invalid."""


class TelemetryError(ValueError):
    """Raised when an incoming GPS reading fails validation."""


def _finite_number(value: Any, field: str) -> float:
    if isinstance(value, bool):
        raise TelemetryError(f"{field} must be a number")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TelemetryError(f"{field} must be a number") from exc
    if not math.isfinite(number):
        raise TelemetryError(f"{field} must be finite")
    return number


class TelemetryBridge:
    """Thread-safe in-memory pairing and latest-fix store."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._pair: dict[str, Any] | None = None

    @staticmethod
    def _digest(value: str) -> str:
        return hashlib.sha256(value.encode("utf-8")).hexdigest()

    def create_pairing(self, now: float | None = None) -> dict[str, Any]:
        now = time.time() if now is None else float(now)
        code = f"{secrets.randbelow(100_000_000):08d}"
        pair_id = secrets.token_urlsafe(12)
        pairing = {
            "pair_id": pair_id,
            "code_hash": self._digest(code),
            "code_expires_at": now + PAIR_CODE_TTL_SECONDS,
            "pair_token_hash": None,
            "pair_token_expires_at": None,
            "claim_attempts": 0,
            "last_timestamp_ms": None,
            "last_received_at": None,
            "latest": None,
        }
        with self._lock:
            self._pair = pairing
        return {
            "pair_id": pair_id,
            "code": code,
            "expires_at": pairing["code_expires_at"],
            "expires_in": PAIR_CODE_TTL_SECONDS,
        }

    def claim_pairing(
        self,
        code: str,
        now: float | None = None,
    ) -> dict[str, Any]:
        now = time.time() if now is None else float(now)
        supplied = str(code).strip()

        with self._lock:
            pair = self._pair
            if pair is None:
                raise PairingError("No active pairing code. Create one on the laptop.")

            if pair["pair_token_hash"] is not None:
                raise PairingError("This pairing code has already been used.")

            if now > pair["code_expires_at"]:
                raise PairingError("Pairing code expired. Create a new code on the laptop.")

            if pair["claim_attempts"] >= MAX_PAIR_CLAIM_ATTEMPTS:
                raise PairingError("Too many attempts. Create a new code on the laptop.")

            pair["claim_attempts"] += 1
            if not hmac.compare_digest(pair["code_hash"], self._digest(supplied)):
                raise PairingError("Pairing code is incorrect.")

            token = secrets.token_urlsafe(32)
            pair["pair_token_hash"] = self._digest(token)
            pair["pair_token_expires_at"] = now + PAIR_TOKEN_TTL_SECONDS

            return {
                "pair_id": pair["pair_id"],
                "token": token,
                "expires_at": pair["pair_token_expires_at"],
            }

    def _authorized_pair(self, token: str, now: float) -> dict[str, Any]:
        pair = self._pair
        if pair is None or pair["pair_token_hash"] is None:
            raise PairingError("Phone is not paired. Pair it from the laptop dashboard.")
        if now > pair["pair_token_expires_at"]:
            raise PairingError("Phone pairing expired. Create a new code on the laptop.")
        if not hmac.compare_digest(
            pair["pair_token_hash"],
            self._digest(str(token))
        ):
            raise PairingError("Phone authentication failed.")
        return pair

    def submit_telemetry(
        self,
        token: str,
        payload: dict[str, Any],
        now: float | None = None,
    ) -> dict[str, Any]:
        now = time.time() if now is None else float(now)
        if not isinstance(payload, dict):
            raise TelemetryError("GPS payload must be a JSON object")

        timestamp_ms = _finite_number(payload.get("ts"), "ts")
        age = now - timestamp_ms / 1000.0
        if age > MAX_FIX_AGE_SECONDS:
            raise TelemetryError("GPS update is stale")
        if age < -MAX_FUTURE_SECONDS:
            raise TelemetryError("GPS timestamp is in the future")

        error_code = str(payload.get("error_code") or "").strip().upper()
        error_message = str(payload.get("error") or "").strip()
        if error_code or error_message:
            if error_code not in GPS_ERROR_CODES:
                error_code = "INVALID_DATA"
                error_message = error_message or "GPS reported an unknown error"
            error_message = error_message[:240]
            fix = {
                "error": error_message,
                "error_code": error_code,
                "ts": timestamp_ms,
                "received_at": now,
            }
        else:
            lat = _finite_number(payload.get("lat"), "lat")
            lon = _finite_number(payload.get("lon"), "lon")
            accuracy = _finite_number(payload.get("acc"), "acc")

            if not -90 <= lat <= 90:
                raise TelemetryError("lat is outside the valid range")
            if not -180 <= lon <= 180:
                raise TelemetryError("lon is outside the valid range")
            if not 0 < accuracy <= MAX_ACCURACY_METRES:
                raise TelemetryError("acc is outside the accepted range")

            speed_value = payload.get("speed")
            speed = None
            if speed_value is not None:
                speed = _finite_number(speed_value, "speed")
                if speed < 0:
                    raise TelemetryError("speed cannot be negative")

            heading_value = payload.get("heading")
            heading = None
            if heading_value is not None:
                heading = _finite_number(heading_value, "heading")
                if not 0 <= heading <= 360:
                    raise TelemetryError("heading is outside the valid range")
                heading %= 360

            fix = {
                "lat": lat,
                "lon": lon,
                "acc": accuracy,
                "speed": speed,
                "heading": heading,
                "ts": timestamp_ms,
                "received_at": now,
                "error": None,
                "error_code": None,
            }

        with self._lock:
            pair = self._authorized_pair(token, now)
            previous_timestamp = pair["last_timestamp_ms"]
            if previous_timestamp is not None and timestamp_ms <= previous_timestamp:
                raise TelemetryError("Duplicate or out-of-order GPS update")
            pair["last_timestamp_ms"] = timestamp_ms
            pair["last_received_at"] = now
            pair["latest"] = fix
            return {"accepted": True, "ts": timestamp_ms}

    def heartbeat(self, token: str, now: float | None = None) -> dict[str, Any]:
        now = time.time() if now is None else float(now)
        with self._lock:
            pair = self._authorized_pair(token, now)
            pair["last_received_at"] = now
            return {"connected": True, "received_at": now}

    def latest_fix(self, now: float | None = None) -> dict[str, Any] | None:
        now = time.time() if now is None else float(now)
        with self._lock:
            pair = self._pair
            if pair is None or pair["latest"] is None:
                return None
            fix = dict(pair["latest"])
            if now - fix["ts"] / 1000.0 > MAX_FIX_AGE_SECONDS:
                fix["error"] = "GPS update is stale"
                fix["error_code"] = "SIGNAL_LOST"
            return fix

    def phone_connected(self, now: float | None = None) -> bool:
        now = time.time() if now is None else float(now)
        with self._lock:
            pair = self._pair
            return bool(
                pair
                and pair["pair_token_hash"]
                and now <= pair["pair_token_expires_at"]
                and pair["last_received_at"] is not None
                and now - pair["last_received_at"] <= 15
            )

    def pairing_claimed(self, pair_id: str) -> bool:
        with self._lock:
            pair = self._pair
            return bool(
                pair
                and pair["pair_id"] == pair_id
                and pair["pair_token_hash"]
            )


_PHONE_PAGE = r"""<!doctype html>
<html lang="en">
<head>
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta charset="utf-8">
  <title>RoadSense-AI Phone GPS</title>
  <style>
    :root { color-scheme: light dark; font-family: system-ui, sans-serif; }
    body { max-width: 34rem; margin: 2rem auto; padding: 0 1rem; }
    main { border: 1px solid #547083; border-radius: 14px; padding: 1.2rem; }
    input, button { box-sizing: border-box; width: 100%; padding: .8rem; margin-top: .7rem; font: inherit; }
    button { cursor: pointer; }
    #status { min-height: 3rem; margin-top: 1rem; line-height: 1.5; }
    .hint { opacity: .78; font-size: .92rem; }
  </style>
</head>
<body>
<main>
  <h1>RoadSense-AI · Phone GPS</h1>
  <p class="hint">Pair this phone with the laptop dashboard. Location is sent only to that paired laptop over the private connection.</p>
  <p id="secure-warning" hidden>Open this page using the laptop's private HTTPS address. Browser GPS requires HTTPS.</p>
  <label for="pair-code">Enter the one-time code shown on the laptop</label>
  <input id="pair-code" inputmode="numeric" autocomplete="one-time-code" maxlength="8" placeholder="8-digit code">
  <button id="pair-button" type="button">Pair phone</button>
  <button id="gps-button" type="button" disabled>Start GPS sharing</button>
  <div id="status" role="status">Not connected.</div>
</main>
<script>
(() => {
  const status = document.getElementById("status");
  const pairButton = document.getElementById("pair-button");
  const gpsButton = document.getElementById("gps-button");
  const codeInput = document.getElementById("pair-code");
  const secureWarning = document.getElementById("secure-warning");
  let token = sessionStorage.getItem("roadsense_gps_token");
  let watchId = null;
  let lastFix = null;

  if (!window.isSecureContext || !navigator.geolocation) {
    secureWarning.hidden = false;
    status.textContent = "GPS unavailable: open this interface over HTTPS and use a supported browser.";
    pairButton.disabled = true;
  } else if (token) {
    pairButton.disabled = true;
    codeInput.disabled = true;
    gpsButton.disabled = false;
    status.textContent = "Phone is paired. Start GPS sharing when ready.";
  }

  async function postJson(path, body, withAuth = false) {
    const headers = { "Content-Type": "application/json" };
    if (withAuth) headers.Authorization = `Bearer ${token}`;
    const response = await fetch(path, {
      method: "POST",
      headers,
      body: JSON.stringify(body),
      cache: "no-store"
    });
    let data = {};
    try { data = await response.json(); } catch (_) {}
    if (!response.ok) throw new Error(data.detail || `Request failed (${response.status})`);
    return data;
  }

  pairButton.addEventListener("click", async () => {
    if (!window.isSecureContext) return;
    pairButton.disabled = true;
    status.textContent = "Checking pairing code…";
    try {
      const result = await postJson("/api/pair/claim", {
        code: codeInput.value.trim()
      });
      token = result.token;
      sessionStorage.setItem("roadsense_gps_token", token);
      codeInput.disabled = true;
      gpsButton.disabled = false;
      status.textContent = "Phone paired. Tap Start GPS sharing.";
    } catch (error) {
      status.textContent = error.message;
      pairButton.disabled = false;
    }
  });

  function sendError(message, code) {
    postJson("/api/telemetry", {
      error: message,
      error_code: code,
      ts: Date.now()
    }, true).catch(error => {
      status.textContent = `GPS connection lost: ${error.message}`;
    });
  }

  gpsButton.addEventListener("click", () => {
    if (!token || !window.isSecureContext) return;
    gpsButton.disabled = true;
    status.textContent = "Requesting phone GPS permission…";
    watchId = navigator.geolocation.watchPosition(async position => {
      const coords = position.coords;
      const fix = {
        lat: coords.latitude,
        lon: coords.longitude,
        acc: coords.accuracy,
        speed: coords.speed,
        heading: coords.heading,
        ts: position.timestamp || Date.now()
      };
      try {
        await postJson("/api/telemetry", fix, true);
        lastFix = fix;
        status.textContent = `GPS connected · Accuracy ${Math.round(fix.acc)} m · Updated ${new Date(fix.ts).toLocaleTimeString()}`;
      } catch (error) {
        status.textContent = `GPS update not accepted: ${error.message}`;
      }
    }, error => {
      const errors = {
        1: ["Location permission denied.", "PERMISSION_DENIED"],
        2: ["Phone location is unavailable.", "POSITION_UNAVAILABLE"],
        3: ["GPS request timed out; waiting for another fix.", "TIMEOUT"]
      };
      const item = errors[error.code] || ["Unknown GPS error.", "INVALID_DATA"];
      status.textContent = item[0];
      sendError(item[0], item[1]);
      gpsButton.disabled = false;
    }, {
      enableHighAccuracy: true,
      maximumAge: 0,
      timeout: 15000
    });
  });

  window.addEventListener("pagehide", () => {
    if (watchId !== null) navigator.geolocation.clearWatch(watchId);
  });

  // A heartbeat confirms the phone page is still connected. It never refreshes
  // the GPS fix timestamp, so stale coordinates cannot appear current.
  window.setInterval(() => {
    if (!token) return;
    postJson("/api/heartbeat", { ts: Date.now() }, true).catch(error => {
      status.textContent = `Phone disconnected: ${error.message}`;
      gpsButton.disabled = false;
    });
  }, 5000);
})();
</script>
</body>
</html>"""


def make_request_handler(bridge: TelemetryBridge):
    class GPSRequestHandler(BaseHTTPRequestHandler):
        server_version = "RoadSenseGPS/1.0"

        def log_message(self, _format: str, *_args: Any) -> None:
            # Avoid writing pairing codes, tokens, or location request paths to logs.
            return

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            try:
                size = int(self.headers.get("Content-Length", "0"))
            except ValueError as exc:
                raise ValueError("Invalid Content-Length") from exc
            if size <= 0 or size > MAX_BODY_BYTES:
                raise ValueError("Request body size is invalid")
            try:
                payload = json.loads(self.rfile.read(size).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError("Request body must be valid JSON") from exc
            if not isinstance(payload, dict):
                raise ValueError("Request body must be a JSON object")
            return payload

        def _bearer_token(self) -> str:
            value = self.headers.get("Authorization", "")
            scheme, separator, token = value.partition(" ")
            if not separator or scheme.lower() != "bearer" or not token.strip():
                raise PairingError("Phone authentication is required.")
            return token.strip()

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/" or self.path == "/phone":
                body = _PHONE_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; connect-src 'self'; img-src 'self' data:")
                self.send_header("Referrer-Policy", "no-referrer")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/health":
                self._send_json(200, {"status": "ready"})
                return
            self._send_json(404, {"detail": "Not found"})

        def do_POST(self) -> None:  # noqa: N802
            try:
                payload = self._read_json()
                if self.path == "/api/pair/claim":
                    result = bridge.claim_pairing(payload.get("code", ""))
                elif self.path == "/api/telemetry":
                    result = bridge.submit_telemetry(
                        self._bearer_token(), payload
                    )
                elif self.path == "/api/heartbeat":
                    result = bridge.heartbeat(self._bearer_token())
                else:
                    self._send_json(404, {"detail": "Not found"})
                    return
                self._send_json(200, result)
            except PairingError as exc:
                self._send_json(401, {"detail": str(exc)})
            except TelemetryError as exc:
                self._send_json(422, {"detail": str(exc)})
            except ValueError as exc:
                self._send_json(400, {"detail": str(exc)})
            except Exception:
                self._send_json(500, {"detail": "GPS bridge internal error"})

    return GPSRequestHandler


BRIDGE = TelemetryBridge()
_server_lock = threading.Lock()
_server: ThreadingHTTPServer | None = None
_server_thread: threading.Thread | None = None


def start_bridge_server(
    host: str = BRIDGE_HOST,
    port: int = BRIDGE_PORT,
) -> tuple[str, int]:
    """Start the loopback-only HTTP server once; return its bound address."""
    global _server, _server_thread
    with _server_lock:
        if _server_thread is not None and _server_thread.is_alive():
            assert _server is not None
            return _server.server_address[0], _server.server_address[1]

        server = ThreadingHTTPServer(
            (host, port),
            make_request_handler(BRIDGE)
        )
        server.daemon_threads = True
        server_thread = threading.Thread(
            target=server.serve_forever,
            name="RoadSenseGPSBridge",
            daemon=True
        )
        server_thread.start()
        _server = server
        _server_thread = server_thread
        return server.server_address[0], server.server_address[1]


def stop_bridge_server() -> None:
    """Stop the local API server, primarily for orderly shutdown and tests."""
    global _server, _server_thread
    with _server_lock:
        server = _server
        thread = _server_thread
        _server = None
        _server_thread = None
    if server is not None:
        server.shutdown()
        server.server_close()
    if thread is not None:
        thread.join(timeout=2)
