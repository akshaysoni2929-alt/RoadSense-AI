
"""Live GPS mode: road matching, curve-ahead warning and driver alerts."""

import json
import html
import math
import time
import os
from pathlib import Path

from shapely.geometry import LineString, Point
from shapely.strtree import STRtree

from speed_engine import (
    calculate_menger_radius,
    calculate_safe_speed_and_physics
)

BASE = Path(__file__).parent
GRAPH = BASE / "data/osm/indore_madhya_pradesh_india.graphml"

GPS_MAX_ACCURACY_M = 30.0
GPS_MAX_AGE_SECONDS = 10.0
GPS_FUTURE_TOLERANCE_SECONDS = 5.0
ALERT_COOLDOWN_SECONDS = 30

MSG = {
    "hi": {
        "curve": "आगे मोड़ पर गति सुरक्षित सीमा से ज़्यादा है। कृपया धीमे चलें।",
        "speed": "आपकी गति सुरक्षित सीमा से ज़्यादा है। कृपया गति कम करें।",
        "curve_speed": "आगे मोड़ है और आपकी गति सुरक्षित सीमा से ज़्यादा है। कृपया धीमे चलें।",
        "imminent_curve": "आगे मोड़ बहुत पास है और आपकी गति ज़्यादा है। कृपया तुरंत सुरक्षित तरीके से धीमे चलें।",
        "high_risk": "जोखिम ज़्यादा है। कृपया गति सुरक्षित सीमा के अंदर रखें।",
        "elevated_risk": "सड़क पर जोखिम बढ़ रहा है। कृपया सावधानी से चलें।",
        "road": "आगे की सड़क का मिलान पक्का नहीं है; मोड़ की चेतावनी उपलब्ध नहीं है।",
        "no_speed": "GPS से गति नहीं मिली। गति और मोड़ के अलर्ट उपलब्ध नहीं हैं।",
        "no_heading": "GPS से दिशा नहीं मिली। सड़क का मिलान नहीं किया गया।",
        "no_speed_heading": "GPS से गति नहीं मिली, इसलिए दिशा की भरोसेमंदी जाँची नहीं जा सकती। सड़क का मिलान नहीं किया गया।",
        "slow_heading": "गति कम है, इसलिए GPS दिशा भरोसेमंद नहीं है। सड़क का मिलान नहीं किया गया।",
        "gps_wait": "GPS स्थान की प्रतीक्षा हो रही है।",
        "gps_accuracy": "GPS की सटीकता कमज़ोर है (सटीकता: {accuracy} m)। अलर्ट रोके गए हैं।",
        "gps_stale": "GPS अपडेट पुराना है ({age} सेकंड पुराना)। अलर्ट रोके गए हैं।",
        "gps_future": "GPS timestamp मौजूदा समय से {age} सेकंड आगे है। अलर्ट रोके गए हैं।",
        "gps_invalid": "GPS से गलत या अधूरा डेटा मिला। अलर्ट रोके गए हैं।",
        "gps_error": "GPS त्रुटि ({code}): {detail}",
        "gps_error_generic": "GPS स्थान उपलब्ध नहीं है: {detail}",
        "accuracy": "सटीकता",
        "gps_live": "GPS स्थान की पुष्टि",
        "speed_label": "वाहन की गति",
        "safe_label": "सुरक्षित गति सीमा",
        "stopping_label": "रुकने की दूरी",
        "risk_label": "जोखिम स्तर",
        "curve_status": "आगे का सड़क मार्ग मिल गया",
        "road_uncertain": "सड़क का मिलान पक्का नहीं है",
        "road_error": "सड़क का डेटा उपलब्ध नहीं है: {detail}",
        "map_label": "पुष्टि किया गया GPS स्थान",
        "map_popup": "GPS सटीकता: {accuracy} m",
    },
    "en": {
        "curve": "Your speed is above the safe limit for the curve ahead. Please slow down.",
        "speed": "Your speed is above the safe limit. Please reduce speed.",
        "curve_speed": "There is a curve ahead and your speed is above its safe limit. Please slow down.",
        "imminent_curve": "A curve is very close and your speed is too high. Slow down safely now.",
        "high_risk": "Road risk is high. Keep your speed within the safe limit.",
        "elevated_risk": "Road risk is rising. Please drive carefully.",
        "road": "The road ahead could not be matched with confidence; curve warnings are unavailable.",
        "no_speed": "GPS speed is unavailable. Speed and curve alerts are unavailable.",
        "no_heading": "GPS heading is unavailable. Road matching was skipped.",
        "no_speed_heading": "GPS speed is unavailable, so heading reliability cannot be checked. Road matching was skipped.",
        "slow_heading": "Speed is too low for a reliable GPS heading. Road matching was skipped.",
        "gps_wait": "Waiting for a GPS location fix.",
        "gps_accuracy": "GPS accuracy is weak (actual accuracy: {accuracy} m). Alerts are paused.",
        "gps_stale": "GPS update is stale ({age} seconds old). Alerts are paused.",
        "gps_future": "GPS timestamp is {age} seconds in the future. Alerts are paused.",
        "gps_invalid": "GPS returned invalid or incomplete data. Alerts are paused.",
        "gps_error": "GPS error ({code}): {detail}",
        "gps_error_generic": "GPS location is unavailable: {detail}",
        "accuracy": "Accuracy",
        "gps_live": "Verified GPS location",
        "speed_label": "Vehicle speed",
        "safe_label": "Safe speed limit",
        "stopping_label": "Stopping distance",
        "risk_label": "Risk level",
        "curve_status": "Road geometry ahead is matched",
        "road_uncertain": "Road match is uncertain",
        "road_error": "Road data is unavailable: {detail}",
        "map_label": "Verified GPS location",
        "map_popup": "GPS accuracy: {accuracy} m",
    }
}

GPS_ERRORS = {
    "PERMISSION_DENIED": (
        "स्थान की अनुमति नहीं मिली। ब्राउज़र में GPS अनुमति दें।",
        "Location permission was denied. Allow GPS access in your browser."
    ),
    "POSITION_UNAVAILABLE": (
        "GPS स्थान अभी उपलब्ध नहीं है।",
        "GPS position is currently unavailable."
    ),
    "TIMEOUT": (
        "GPS स्थान मिलने में समय समाप्त हो गया। फिर से कोशिश हो रही है।",
        "GPS location request timed out. It will retry."
    ),
    "SIGNAL_LOST": (
        "GPS सिग्नल खो गया है। सिग्नल लौटने पर जाँच फिर शुरू होगी।",
        "GPS signal was lost. Processing will resume when it returns."
    ),
    "INVALID_DATA": (
        "GPS से गलत डेटा मिला।",
        "GPS returned invalid data."
    ),
    "INSECURE_CONTEXT": (
        "GPS के लिए सुरक्षित कनेक्शन ज़रूरी है। HTTPS या localhost पर खोलें।",
        "GPS requires a secure connection. Open the app over HTTPS or localhost."
    ),
    "UNSUPPORTED": (
        "यह ब्राउज़र GPS सुविधा का समर्थन नहीं करता।",
        "This browser does not support GPS."
    ),
}


def language_key(voice_lang):
    return "hi" if str(voice_lang).lower().startswith("hindi") else "en"


def show_gps_warning(st, message):
    """Show a GPS warning with readable contrast against the app theme."""
    safe_message = html.escape(str(message))
    st.markdown(
        '<div id="rs-gps-warning" role="alert" style="color-scheme:light;'
        'background:#fff8df;'
        'border:1px solid #e2c15d;border-radius:12px;'
        'padding:0.85rem 1rem;display:flex;align-items:center;gap:0.6rem;'
        'line-height:1.5;color:#172033 !important;'
        '-webkit-text-fill-color:#172033 !important;'
        'opacity:1 !important;margin:0.5rem 0;">'
        '<span aria-hidden="true">⚠️</span>'
        f'<span style="color:#172033 !important;'
        f'-webkit-text-fill-color:#172033 !important;'
        f'opacity:1 !important;">{safe_message}</span>'
        '</div>',
        unsafe_allow_html=True
    )


def bearing(a, b):
    return math.degrees(
        math.atan2(b[0] - a[0], b[1] - a[1])
    ) % 360


def turn(a, b):
    return abs((a - b + 180) % 360 - 180)


def _tree_edge_indices(tree, query_result, edges):
    """Support Shapely 1 geometry results and Shapely 2 index results."""
    for item in query_result:
        try:
            index = int(item)
        except (TypeError, ValueError, OverflowError):
            index = None

        if index is not None and 0 <= index < len(edges):
            yield index
            continue

        for edge_index, edge in enumerate(edges):
            if item is edge[2]:
                yield edge_index
                break
        else:
            for edge_index, edge in enumerate(edges):
                try:
                    if item.equals(edge[2]):
                        yield edge_index
                        break
                except Exception:
                    continue


def path_ahead(G, tree, edges, lat, lon, heading, acc, horizon):
    """Return confidently matched road points ahead in local metre coordinates."""
    if not edges or not math.isfinite(heading) or not math.isfinite(acc):
        return None

    k = 111320 * math.cos(math.radians(lat))
    if abs(k) < 1:
        return None

    def xy(geom):
        return [
            ((x - lon) * k, (y - lat) * 110540)
            for x, y in geom.coords
        ]

    found = []
    query_result = tree.query(Point(lon, lat).buffer(0.0008))

    for edge_index in _tree_edge_indices(tree, query_result, edges):
        u, v, geom = edges[edge_index]

        try:
            coords = xy(geom)

            if len(coords) < 2:
                continue

            line = LineString(coords)

            if line.is_empty or line.length <= 0:
                continue

            current = Point(0, 0)
            distance = line.distance(current)
            position = line.project(current)

            a = line.interpolate(max(position - 5, 0))
            b = line.interpolate(min(position + 5, line.length))

            road_heading = bearing(a.coords[0], b.coords[0])
            heading_difference = turn(road_heading, heading)

            if distance <= max(15, acc) and heading_difference <= 35:
                found.append(
                    (distance, heading_difference, u, v, line, position)
                )

        except (TypeError, ValueError, IndexError):
            continue

    found.sort(key=lambda item: (item[0], item[1]))

    if not found:
        return None

    if len(found) > 1:
        first, second = found[0], found[1]

        distinct_road = (first[2], first[3]) != (second[2], second[3])

        if (
            distinct_road
            and second[0] - first[0] < 3
            and abs(second[1] - first[1]) < 8
        ):
            return None

    _, _, u, v, line, position = found[0]

    pts = [line.interpolate(position).coords[0]]

    pts.extend(
        p for p in line.coords
        if line.project(Point(p)) > position
    )

    while len(pts) >= 2 and LineString(pts).length < horizon:
        current_heading = bearing(pts[-2], pts[-1])
        next_roads = []

        try:
            outgoing = G.out_edges(v, data=True)

            for _, w, data in outgoing:
                if w == u:
                    continue

                geom = data.get("geometry")

                if geom is None:
                    try:
                        geom = LineString([
                            (G.nodes[v]["x"], G.nodes[v]["y"]),
                            (G.nodes[w]["x"], G.nodes[w]["y"])
                        ])
                    except (KeyError, TypeError, ValueError):
                        continue

                try:
                    coords = xy(geom)

                    if len(coords) < 2:
                        continue

                    vx = (G.nodes[v]["x"] - lon) * k
                    vy = (G.nodes[v]["y"] - lat) * 110540

                    if (
                        math.dist(coords[-1], (vx, vy))
                        < math.dist(coords[0], (vx, vy))
                    ):
                        coords.reverse()

                    angle = turn(
                        bearing(coords[0], coords[1]),
                        current_heading
                    )

                    next_roads.append((angle, w, coords))

                except (KeyError, TypeError, ValueError, IndexError):
                    continue

        except Exception:
            return None

        next_roads.sort(key=lambda item: item[0])

        if not next_roads:
            break

        if next_roads[0][0] > 30:
            return None

        if (
            len(next_roads) > 1
            and next_roads[1][0] - next_roads[0][0] < 15
        ):
            return None

        u, v = v, next_roads[0][1]
        pts.extend(next_roads[0][2][1:])

    return pts if len(pts) > 1 else None


def next_curve(pts, step=25, max_radius=100):
    """Return distance and radius of the first valid sharp curve."""
    if not pts or len(pts) < 3:
        return None

    try:
        line = LineString(pts)
    except (TypeError, ValueError):
        return None

    if line.is_empty or line.length < step * 2:
        return None

    def at(distance):
        return line.interpolate(distance).coords[0]

    distance = step

    while distance + step <= line.length:
        a = at(distance - step)
        b = at(distance)
        c = at(distance + step)

        radius = calculate_menger_radius(a, b, c)

        if (
            radius is not None
            and math.isfinite(radius)
            and radius > 0
            and radius < max_radius
            and turn(bearing(a, b), bearing(b, c)) >= 30
        ):
            return distance, radius

        distance += 5

    return None


def speak(message, lang):
    """Speak once when browser speech and a matching Hindi/English voice exist."""
    import streamlit.components.v1 as components

    components.html(
        f"""
        <body style="font:12px sans-serif">
        <script>
        const language = {json.dumps('hi-IN' if lang == 'hi' else 'en')};
        const message = {json.dumps(message)};
        const voiceUnavailable = {json.dumps('इस डिवाइस पर हिंदी आवाज़ उपलब्ध नहीं है।' if lang == 'hi' else 'A matching voice is unavailable on this device.')};
        const synth = window.speechSynthesis;

        if (!synth || !window.SpeechSynthesisUtterance) {{
            document.body.textContent = voiceUnavailable;
        }} else {{
            let spoken = false;

            function speakAlert() {{
                if (spoken) return;

                const voices = synth.getVoices();
                const voice = voices.find(
                    v => v.lang.toLowerCase().startsWith(
                        language.slice(0, 2).toLowerCase()
                    )
                );

                if (!voice) {{
                    if (voices.length) {{
                        document.body.textContent = voiceUnavailable;
                    }}
                    return;
                }}

                spoken = true;
                synth.removeEventListener("voiceschanged", speakAlert);

                const utterance = new SpeechSynthesisUtterance(message);
                utterance.voice = voice;
                utterance.lang = voice.lang;
                synth.speak(utterance);
            }}

            speakAlert();
            synth.addEventListener("voiceschanged", speakAlert);
        }}
        </script>
        </body>
        """,
        height=22
    )


def live_panel(base_speed, weather, zone, voice_lang, audio,
               speech_callback=None):
    import streamlit as st
    import streamlit.components.v1 as components
    import folium
    import osmnx as ox

    from gps_bridge import BRIDGE, start_bridge_server
    from alert_coordinator import (
        clear_pending_alerts,
        dispatch_next_alert,
        enqueue_alert,
        generate_road_risk_event,
    )

    lang = language_key(voice_lang)
    text = MSG[lang]

    gps_component = components.declare_component(
        "rs_gps",
        path=str(BASE / "gps_component")
    )

    @st.cache_resource(show_spinner="Loading local OSM road map...")
    def road_index():
        if not GRAPH.exists():
            raise FileNotFoundError(
                f"OSM graph file not found: {GRAPH}"
            )

        G = ox.load_graphml(GRAPH)
        edges = []

        for u, v, data in G.edges(data=True):
            geom = data.get("geometry")

            if geom is None:
                try:
                    geom = LineString([
                        (G.nodes[u]["x"], G.nodes[u]["y"]),
                        (G.nodes[v]["x"], G.nodes[v]["y"])
                    ])
                except (KeyError, TypeError, ValueError):
                    continue

            try:
                if not geom.is_empty and len(geom.coords) >= 2:
                    edges.append((u, v, geom))
            except (AttributeError, TypeError, ValueError):
                continue

        if not edges:
            raise ValueError(
                "The OSM graph contains no usable road geometry."
            )

        return G, STRtree([edge[2] for edge in edges]), edges

    @st.fragment(run_every=1)
    def panel():
        # Clear previous reading before processing the latest GPS fix.
        st.session_state["gps_telemetry"] = None

        def reject_gps(message):
            clear_pending_alerts(st.session_state, "road:")
            show_gps_warning(st, message)
            dispatch_pending()

        def dispatch_pending():
            if not audio:
                return
            next_alert = dispatch_next_alert(st.session_state)
            if next_alert:
                if speech_callback:
                    speech_callback(
                        next_alert["message"],
                        next_alert["language"]
                    )
                else:
                    speak(next_alert["message"], lang)

        if not audio:
            clear_pending_alerts(st.session_state, "")

        st.subheader(text["gps_live"])

        source = st.radio(
            "GPS source" if lang == "en" else "GPS स्रोत",
            ["browser", "phone"],
            format_func=lambda value: (
                ("This browser" if lang == "en" else "यह ब्राउज़र")
                if value == "browser" else
                ("Paired Android phone" if lang == "en" else "जोड़ा गया Android फ़ोन")
            ),
            horizontal=True,
            key="roadsense_gps_source"
        )

        phone_mode = source == "phone"

        if phone_mode:
            address, port = start_bridge_server()
            phone_url = os.environ.get("ROADSENSE_PHONE_URL", "").strip()
            st.caption(
                ("Phone interface: " + phone_url + "/phone")
                if phone_url else
                (("Set ROADSENSE_PHONE_URL to the laptop's Tailscale HTTPS address. "
                  "Example: https://laptop-name.example.ts.net") if lang == "en" else
                 "ROADSENSE_PHONE_URL में laptop का Tailscale HTTPS address सेट करें।")
            )
            if st.button("Create phone pairing code" if lang == "en" else "फ़ोन जोड़ने का कोड बनाएँ",
                         key="roadsense_create_pair"):
                st.session_state["roadsense_pairing"] = BRIDGE.create_pairing()
            pairing = st.session_state.get("roadsense_pairing")
            if pairing:
                remaining = max(0, int(pairing["expires_at"] - time.time()))
                st.code(pairing["code"], language=None)
                st.caption((f"One-time code expires in {remaining} seconds. Open the phone interface over Tailscale HTTPS."
                            if lang == "en" else
                            f"एक बार इस्तेमाल होने वाला कोड {remaining} सेकंड में खत्म होगा। फ़ोन पर Tailscale HTTPS से पेज खोलें।"))
                if BRIDGE.pairing_claimed(pairing["pair_id"]):
                    st.success("Phone paired" if lang == "en" else "फ़ोन जुड़ गया")
            fix = BRIDGE.latest_fix()
            if fix is None:
                clear_pending_alerts(st.session_state, "road:")
                st.info(text["gps_wait"])
                dispatch_pending()
                return
        else:
            fix = gps_component(key="rs_gps_fix", default=None)

        if not isinstance(fix, dict):
            clear_pending_alerts(st.session_state, "road:")
            st.info(text["gps_wait"])
            dispatch_pending()
            return

        error_code = str(
            fix.get("error_code") or ""
        ).strip().upper()

        error_detail = fix.get("error")

        if error_code or error_detail:
            if error_code in GPS_ERRORS:
                detail = GPS_ERRORS[error_code][
                    0 if lang == "hi" else 1
                ]

                reject_gps(
                    text["gps_error"].format(
                        code=error_code,
                        detail=detail
                    )
                )
            else:
                detail = str(error_detail or error_code)

                reject_gps(
                    text["gps_error_generic"].format(
                        detail=detail
                    )
                )

            return

        try:
            accuracy = float(fix["acc"])
            timestamp = float(fix["ts"])
            lat = float(fix["lat"])
            lon = float(fix["lon"])

        except (KeyError, TypeError, ValueError, OverflowError):
            reject_gps(text["gps_invalid"])
            return

        if (
            not all(
                math.isfinite(value)
                for value in (accuracy, timestamp, lat, lon)
            )
            or accuracy < 0
            or not -90 <= lat <= 90
            or not -180 <= lon <= 180
            or timestamp <= 0
        ):
            reject_gps(text["gps_invalid"])
            return

        now = time.time()
        fix_time = timestamp / 1000.0
        age = now - fix_time

        if age < -GPS_FUTURE_TOLERANCE_SECONDS:
            reject_gps(
                text["gps_future"].format(age=f"{-age:.1f}")
            )
            return

        if age > GPS_MAX_AGE_SECONDS:
            reject_gps(
                text["gps_stale"].format(age=f"{age:.1f}")
            )
            return

        # A valid location does not require GPS speed. Phones commonly report
        # coords.speed=None while stationary; keep position availability
        # separate from the physics telemetry that requires speed.
        position_received_at = time.time()
        st.session_state["gps_position"] = {
            "lat": lat,
            "lon": lon,
            "accuracy": accuracy,
            "fix_timestamp": timestamp,
            "timestamp": position_received_at,
            "verified": accuracy <= GPS_MAX_ACCURACY_M,
        }

        # Fragments refresh this panel only. Rerun the app once per new valid
        # fix so the map can show a verified position even when speed is null.
        previous_fix_ts = st.session_state.get(
            "roadsense_dashboard_fix_ts"
        )
        if previous_fix_ts != timestamp:
            st.session_state["roadsense_dashboard_fix_ts"] = timestamp
            st.rerun(scope="app")

        if accuracy > GPS_MAX_ACCURACY_M:
            reject_gps(
                text["gps_accuracy"].format(
                    accuracy=f"{accuracy:g}"
                )
            )
            return

        st.success(
            f"{text['gps_live']} · {text['accuracy']} "
            f"{accuracy:g} m · "
            f"{time.strftime('%H:%M:%S', time.localtime(fix_time))}"
        )

        speed_value = fix.get("speed")
        speed = None

        if speed_value is not None:
            try:
                speed_mps = float(speed_value)

                if math.isfinite(speed_mps) and speed_mps >= 0:
                    speed = speed_mps * 3.6

            except (TypeError, ValueError, OverflowError):
                pass

        heading_value = fix.get("heading")
        heading = None

        if heading_value is not None:
            try:
                candidate_heading = float(heading_value)

                if (
                    math.isfinite(candidate_heading)
                    and 0 <= candidate_heading <= 360
                ):
                    heading = candidate_heading % 360

            except (TypeError, ValueError, OverflowError):
                pass

        curve = None
        matched_path = None

        if heading is None:
            st.info(text["no_heading"])

        elif speed is None:
            st.info(text["no_speed_heading"])

        elif speed <= 8:
            st.info(text["slow_heading"])

        else:
            try:
                _, initial_stop, _ = calculate_safe_speed_and_physics(
                    base_speed,
                    math.inf,
                    weather,
                    zone,
                    speed
                )

                horizon = max(
                    150.0,
                    initial_stop * 2 + speed / 3.6 * 5
                )

                G, tree, edges = road_index()

                matched_path = path_ahead(
                    G,
                    tree,
                    edges,
                    lat,
                    lon,
                    heading,
                    accuracy,
                    horizon
                )

                if matched_path:
                    curve = next_curve(matched_path)

            except Exception as exc:
                reject_gps(
                    text["road_error"].format(detail=str(exc))
                )

        if matched_path:
            st.caption(text["curve_status"])

        elif heading is not None and (speed is None or speed > 8):
            st.info(text["road_uncertain"])

        if speed is None:
            clear_pending_alerts(st.session_state, "road:")
            st.info(text["no_speed"])
            dispatch_pending()

        else:
            curve_radius = (
                curve[1] if curve is not None else math.inf
            )

            safe, stopping_distance, risk = (
                calculate_safe_speed_and_physics(
                    base_speed,
                    curve_radius,
                    weather,
                    zone,
                    speed
                )
            )

            # Send current GPS readings to the main App.py dashboard.
            st.session_state["gps_telemetry"] = {
                "speed": speed,
                "lat": lat,
                "lon": lon,
                "gps_accuracy": accuracy,
                "safe_speed": safe,
                "stopping_distance": stopping_distance,
                "risk": risk,
                "curve_radius": curve_radius,
                "curve_distance": (
                    curve[0] if curve is not None else None
                ),
                "timestamp": time.time()
            }

            values = [
                round(speed),
                safe,
                stopping_distance,
                risk
            ]

            labels = [
                text["speed_label"],
                text["safe_label"],
                text["stopping_label"],
                text["risk_label"]
            ]

            for col, label, value in zip(
                st.columns(4), labels, values
            ):
                col.metric(label, value)

            is_overspeeding = speed > safe

            road_event = generate_road_risk_event(
                safe_speed=safe,
                current_speed=speed,
                risk_score=risk,
                stopping_distance=stopping_distance,
                curve_distance=curve[0] if curve is not None else None,
                gps_valid=True,
            )

            if road_event:
                event_kind = road_event["kind"]
                message = text.get(event_kind, text["speed"])
                if road_event["curve_distance"] is not None:
                    message += f" ({road_event['curve_distance']:.0f} m)"
                st.error("⚠️ " + message)

                if audio:
                    enqueue_alert(
                        st.session_state,
                        road_event,
                        message,
                        "Hindi (हिंदी)" if lang == "hi" else "English",
                    )

            dispatch_pending()

        # Display only the currently validated GPS location.
        m = folium.Map([lat, lon], zoom_start=16)

        folium.Circle(
            [lat, lon],
            radius=accuracy
        ).add_to(m)

        folium.Marker(
            [lat, lon],
            tooltip=text["map_label"],
            popup=text["map_popup"].format(
                accuracy=f"{accuracy:g}"
            )
        ).add_to(m)

        components.html(m.get_root().render(), height=300, scrolling=False)

    panel()
