
import cv2
from ultralytics import YOLO


def get_yolo_model():
    return YOLO("yolov8n.pt")


def get_voice_alert_text(
    road_type,
    safe_speed,
    lang_choice,
    close_hazard=None
):
    messages = {
        "Hindi (हिंदी)": {
            "hazard": "सावधान! आगे {hazard} है। कृपया गति कम करें।",
            "road": "सावधान! आगे {road} है। गति {speed} km/h से कम रखें।"
        },
        "English": {
            "hazard": "Caution! {hazard} detected ahead. Please reduce your speed.",
            "road": "Caution! {road} ahead. Keep your speed below {speed} kilometers per hour."
        },
        "Marathi (मराठी)": {
            "hazard": "Savdhan! Pudhe {hazard} disat aahe. Veg kami kara.",
            "road": "Savdhan! Pudhe {road} aahe. Veg {speed} peksha kami theva."
        },
        "Tamil (தமிழ்)": {
            "hazard": "Echarikkai! Munnal {hazard} ullathu. Vegathai kuraikkavum.",
            "road": "Echarikkai! Munnal {road} ullathu. Vegathai {speed} kku keezhe vaikkavum."
        },
        "Telugu (తెలుగు)": {
            "hazard": "Jagratha! Mundu {hazard} undi. Vegam tagginchandi.",
            "road": "Jagratha! Mundu {road} undi. Vegam {speed} kanna takkuvaga unchandi."
        }
    }

    selected = messages.get(
        lang_choice,
        messages["Hindi (हिंदी)"]
    )

    if close_hazard:
        return selected["hazard"].format(
            hazard=close_hazard
        )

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
    is_overspeeding
):
    frame = cv2.resize(frame, (720, 405))

    target_classes = [0, 1, 2, 3, 5, 7]

    results = model(
        frame,
        classes=target_classes,
        conf=0.4,
        verbose=False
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

            if estimated_distance < max(
                25.0,
                stopping_dist * 0.6
            ):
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
        (430, 82),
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

    alert_active = (
        is_overspeeding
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
        (18, 82),
        status_color,
        -1
    )

    cv2.putText(
        frame,
        f"SPEED: {current_speed} km/h | SAFE: {safe_speed} km/h",
        (28, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1
    )

    status_text = (
        "SLOW DOWN!" if alert_active
        else "ROAD CLEAR"
    )

    cv2.putText(
        frame,
        f"STOPPING DIST: {stopping_dist}m | {status_text}",
        (28, 63),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        status_color,
        2
    )

    return (
        cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
        close_obstacle_label,
        detected_events
    )
