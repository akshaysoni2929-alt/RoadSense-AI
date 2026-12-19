
import math


# =========================================================
# 1. GPS COORDINATES -> LOCAL METRES
# =========================================================

def gps_to_local_metres(points):
    """
    Convert GPS coordinates (latitude, longitude)
    into local X/Y coordinates in metres.

    Suitable for small road segments.
    """

    if len(points) < 3:
        raise ValueError("At least 3 GPS points are required.")

    lat0 = sum(p[0] for p in points) / len(points)
    lon0 = sum(p[1] for p in points) / len(points)

    earth_radius = 6371000.0
    lat0_rad = math.radians(lat0)

    local_points = []

    for lat, lon in points:
        x = earth_radius * math.radians(lon - lon0) * math.cos(lat0_rad)
        y = earth_radius * math.radians(lat - lat0)

        local_points.append((x, y))

    return local_points


# =========================================================
# 2. MENGER CURVATURE / RADIUS
# =========================================================

def calculate_menger_radius(p1, p2, p3):
    """
    Calculate circumradius using three points.

    Radius = (a * b * c) / (4 * Area)

    Collinear points represent a straight road.
    """

    def distance(a, b):
        return math.hypot(
            b[0] - a[0],
            b[1] - a[1]
        )

    a = distance(p1, p2)
    b = distance(p2, p3)
    c = distance(p1, p3)

    # Degenerate geometry
    if min(a, b, c) < 1e-6:
        return None

    # Triangle area using cross product
    cross = (
        (p2[0] - p1[0]) * (p3[1] - p1[1])
        - (p2[1] - p1[1]) * (p3[0] - p1[0])
    )

    area = abs(cross) / 2.0

    # Almost straight / collinear road
    if area < 1e-6:
        return math.inf

    radius = (a * b * c) / (4.0 * area)

    return round(radius, 2)


# =========================================================
# 3. CURVE RADIUS FROM GPS ROAD GEOMETRY
# =========================================================

def calculate_turn_radius_from_gps(points):
    """
    Accept GPS points:
    [(latitude, longitude), ...]

    Uses the middle three points to estimate
    local road curvature.

    Returns radius in metres.
    """

    if len(points) < 3:
        raise ValueError("Minimum 3 GPS points required.")

    local_points = gps_to_local_metres(points)

    middle = len(local_points) // 2

    # Select three consecutive points
    if middle == len(local_points) - 1:
        middle -= 1

    p1 = local_points[middle - 1]
    p2 = local_points[middle]
    p3 = local_points[middle + 1]

    return calculate_menger_radius(p1, p2, p3)


# =========================================================
# 4. LEGACY SIMULATOR MODE
# =========================================================

def calculate_turn_radius(road_type):
    """
    Existing simulator preserved for App.py compatibility.

    These are synthetic demonstration coordinates,
    NOT actual road measurements.
    """

    if road_type == "Straight Highway":
        p1, p2, p3 = (0, 0), (100, 1), (200, 2)

    elif road_type == "Moderate Curve":
        p1, p2, p3 = (0, 0), (100, 22), (180, 68)

    else:
        p1, p2, p3 = (0, 0), (55, 38), (85, 98)

    radius = calculate_menger_radius(p1, p2, p3)

    return round(radius, 1) if math.isfinite(radius) else math.inf


# =========================================================
# 5. EXISTING SAFE SPEED & PHYSICS ENGINE
# =========================================================

def calculate_safe_speed_and_physics(
    base_speed,
    radius,
    weather,
    zone,
    current_speed
):

    # Existing heuristic preserved for now
    w_curve = 1.0 if radius > 150 else (
        0.7 if radius > 50 else 0.45
    )

    w_weather = 1.0 if weather == "Clear Day" else 0.72

    w_zone = 0.5 if zone == "Village / School Cluster" else 1.0

    safe_speed = max(
        int(base_speed * w_curve * w_weather * w_zone),
        25
    )

    # Stopping Sight Distance
    speed_ms = current_speed / 3.6

    friction = 0.7 if weather == "Clear Day" else 0.42

    reaction_time = 1.5
    gravity = 9.81

    stopping_distance = (
        speed_ms * reaction_time
        + (speed_ms ** 2) / (2 * friction * gravity)
    )

    stopping_distance = round(stopping_distance, 1)

    # Existing prototype risk heuristic
    speed_ratio = current_speed / max(safe_speed, 1)

    risk_score = min(
        int(max(0, (speed_ratio - 0.75) * 120)),
        99
    )

    return safe_speed, stopping_distance, risk_score
