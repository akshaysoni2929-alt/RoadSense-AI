
import math
import threading
from pathlib import Path

import cv2


_MODEL_INFERENCE_LOCK = threading.RLock()


def get_yolo_model():
    # Delay PyTorch/Ultralytics initialization until the user actually starts
    # inference. This keeps app startup and the upload request lightweight.
    from ultralytics import YOLO

    weights = Path(__file__).resolve().parent / "yolov8n.pt"
    if not weights.is_file():
        raise FileNotFoundError(
            f"YOLOv8-Nano weights are missing: {weights.name}"
        )
    return YOLO(str(weights))


def get_voice_alert_text(
    road_type,
    safe_speed,
    lang_choice,
    close_hazard=None,
    current_speed=None,
    risk_score=None,
    stopping_distance=None,
    curve_distance=None,
    curve_radius=None,
):
    messages = {
        "Hindi (हिंदी)": {
            "hazard": "सावधान! आगे {hazard} है। कृपया गति कम करें।",
            "road": "सावधान! आगे {road} है। गति {speed} km/h से कम रखें।",
            "physics": " गति {current} km/h, सुरक्षित सीमा {safe} km/h, जोखिम {risk}% और रुकने की दूरी {stopping} m है।",
            "curve": " आगे मोड़ {distance} m पर है; उसकी त्रिज्या {radius} m है।"
        },
        "English": {
            "hazard": "Caution! {hazard} detected ahead. Please reduce your speed.",
            "road": "Caution! {road} ahead. Keep your speed below {speed} kilometers per hour.",
            "physics": " Speed is {current} km/h, safe limit {safe} km/h, risk index {risk}%, and calculated stopping distance {stopping} m.",
            "curve": " A curve is {distance} m ahead with a calculated radius of {radius} m."
        },
        "Marathi (मराठी)": {
            "hazard": "Savdhan! Pudhe {hazard} disat aahe. Veg kami kara.",
            "road": "Savdhan! Pudhe {road} aahe. Veg {speed} peksha kami theva.",
            "physics": " Veg {current} km/h, surakshit maryada {safe} km/h, jokhim {risk}% ani thambnyache antar {stopping} m aahe.",
            "curve": " Pudhe valan {distance} m var aahe; trijya {radius} m aahe."
        },
        "Tamil (தமிழ்)": {
            "hazard": "Echarikkai! Munnal {hazard} ullathu. Vegathai kuraikkavum.",
            "road": "Echarikkai! Munnal {road} ullathu. Vegathai {speed} kku keezhe vaikkavum.",
            "physics": " Vegam {current} km/h, paadhukaappana varambu {safe} km/h, aabathu {risk}%, niruththa vendiya thooram {stopping} m.",
            "curve": " Munnal valaivu {distance} m-il ullathu; athan aaram {radius} m."
        },
        "Telugu (తెలుగు)": {
            "hazard": "Jagratha! Mundu {hazard} undi. Vegam tagginchandi.",
            "road": "Jagratha! Mundu {road} undi. Vegam {speed} kanna takkuvaga unchandi.",
            "physics": " Vegam {current} km/h, surakshita parimiti {safe} km/h, pramadam {risk}%, aapadaniki dooram {stopping} m.",
            "curve": " Mundu malupu {distance} m daggara undi; vyaasaardham {radius} m."
        }
    }

    selected = messages.get(
        lang_choice,
        messages["Hindi (हिंदी)"]
    )

    if close_hazard:
        alert = selected["hazard"].format(
            hazard=close_hazard
        )
        physics_values = {}
        for name, value in (
            ("current", current_speed),
            ("safe", safe_speed),
            ("risk", risk_score),
            ("stopping", stopping_distance),
        ):
            try:
                number = float(value)
            except (TypeError, ValueError, OverflowError):
                continue
            if math.isfinite(number):
                physics_values[name] = (
                    f"{number:.1f}" if name == "stopping"
                    else f"{number:.0f}"
                )

        if len(physics_values) == 4:
            alert += selected["physics"].format(**physics_values)

        try:
            curve_distance_value = float(curve_distance)
            curve_radius_value = float(curve_radius)
        except (TypeError, ValueError, OverflowError):
            curve_distance_value = curve_radius_value = math.nan
        if (
            math.isfinite(curve_distance_value)
            and curve_distance_value >= 0
            and math.isfinite(curve_radius_value)
            and curve_radius_value > 0
        ):
            alert += selected["curve"].format(
                distance=f"{curve_distance_value:.0f}",
                radius=f"{curve_radius_value:.1f}",
            )
        return alert

    return selected["road"].format(
        road=road_type,
        speed=safe_speed
    )


def process_video_frame(
    frame,
    model,
    current_speed,
    safe_speed,
    stopping_dist,
    is_overspeeding,
    risk_score=None,
    curve_radius=None,
    curve_distance=None,
):
    frame = cv2.resize(frame, (720, 405))

    target_classes = [0, 1, 2, 3, 5, 7]

    # The Streamlit resource cache can share one model between sessions. Keep
    # inference serialized and explicitly use CPU on Community Cloud.
    with _MODEL_INFERENCE_LOCK:
        results = model(
            frame,
            classes=target_classes,
            conf=0.4,
            verbose=False,
            device="cpu",
        )

    close_obstacle_label = None
    detected_events = []

    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(
                int,
                box.xyxy[0]
            )

            cls_id = int(box.cls[0])
            label = model.names[cls_id]

            box_height = y2 - y1

            # Approximate visual estimate, not calibrated distance.
            estimated_distance = round(
                3800 / max(box_height, 1),
                1
            )

            try:
                stopping_value = float(stopping_dist)
            except (TypeError, ValueError, OverflowError):
                stopping_value = 0.0
            if not math.isfinite(stopping_value) or stopping_value < 0:
                stopping_value = 0.0

            if estimated_distance < max(25.0, stopping_value * 0.6):
                color = (0, 0, 255)

                tag = (
                    f"CAUTION: {label.upper()} "
                    f"(EST. {estimated_distance}m)"
                )

                close_obstacle_label = label

                detected_events.append({
                    "label": label.upper(),
                    "dist": estimated_distance,
                    "distance_type": "estimated"
                })

            else:
                color = (0, 255, 140)

                tag = (
                    f"{label} "
                    f"(EST. {estimated_distance}m)"
                )

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            cv2.rectangle(
                frame,
                (x1, max(y1 - 22, 0)),
                (x1 + len(tag) * 9, y1),
                color,
                -1
            )

            cv2.putText(
                frame,
                tag,
                (x1 + 4, max(y1 - 6, 14)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 0, 0),
                2
            )

    # ADAS cockpit overlay
    overlay = frame.copy()

    cv2.rectangle(
        overlay,
        (12, 12),
        (650, 108),
        (10, 15, 25),
        -1
    )

    cv2.addWeighted(
        overlay,
        0.78,
        frame,
        0.22,
        0,
        frame
    )

    has_road_telemetry = (
        current_speed is not None and safe_speed is not None
    )
    alert_active = (
        (has_road_telemetry and is_overspeeding)
        or (
            has_road_telemetry
            and risk_score is not None
            and risk_score >= 70
        )
        or close_obstacle_label is not None
    )

    status_color = (
        (0, 60, 255)
        if alert_active
        else (0, 255, 140)
    )

    cv2.rectangle(
        frame,
        (12, 12),
        (18, 108),
        status_color,
        -1
    )

    if has_road_telemetry:
        cv2.putText(
            frame,
            f"GPS SPEED: {current_speed} km/h | SAFE: {safe_speed} km/h",
            (28, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )

        status_text = (
            "SLOW DOWN!" if alert_active
            else "ROAD RISK WITHIN LIMIT"
        )
        risk_label = risk_score if risk_score is not None else "—"
        stop_label = stopping_dist if stopping_dist is not None else "—"
        cv2.putText(
            frame,
            f"STOP: {stop_label}m | RISK: {risk_label}% | {status_text}",
            (28, 63),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            status_color,
            2
        )
    else:
        cv2.putText(
            frame,
            "NO SYNCHRONIZED GPS TELEMETRY | YOLO OBJECT DETECTION",
            (28, 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            1
        )
        cv2.putText(
            frame,
            "CLOSE OBJECT DETECTED" if close_obstacle_label else "OBJECT SCAN",
            (28, 72),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            status_color,
            2
        )

    try:
        valid_curve = (
            curve_distance is not None
            and curve_radius is not None
            and math.isfinite(float(curve_distance))
            and math.isfinite(float(curve_radius))
            and float(curve_distance) >= 0
            and float(curve_radius) > 0
        )
    except (TypeError, ValueError, OverflowError):
        valid_curve = False

    if valid_curve and has_road_telemetry:
        cv2.putText(
            frame,
            f"CURVE AHEAD: {float(curve_distance):.0f}m | RADIUS: {float(curve_radius):.1f}m",
            (28, 92),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            status_color,
            1
        )

    return (
        cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
        close_obstacle_label,
        detected_events
    )
