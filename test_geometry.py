
import math

from speed_engine import (
    calculate_menger_radius,
    calculate_turn_radius_from_gps,
    calculate_turn_radius
)

# Test 1: Straight line
straight = calculate_menger_radius(
    (0, 0), (50, 0), (100, 0)
)

print("Straight road:", straight)

# Test 2: Curved geometry
curve = calculate_menger_radius(
    (0, 0), (50, 30), (100, 0)
)

print("Curved road radius:", curve, "metres")

# Test 3: GPS coordinates
gps_points = [
    (22.62400, 75.80200),
    (22.62430, 75.80230),
    (22.62460, 75.80200)
]

gps_radius = calculate_turn_radius_from_gps(gps_points)

print("GPS curve radius:", gps_radius, "metres")

# Test 4: Old simulator compatibility
print("Old simulator:", calculate_turn_radius("Sharp Blind Turn"))
