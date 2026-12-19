
import osmnx as ox
import geopandas as gpd
import pandas as pd
import re

from pathlib import Path
from collections import Counter
from shapely.geometry import LineString, MultiLineString

from speed_engine import calculate_menger_radius


# =========================================
# ROAD SENSE AI - OSM ENGINE
# =========================================

BASE_DIR = Path(__file__).resolve().parent

CACHE_DIR = BASE_DIR / "data" / "osm"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

CACHE_FILE = CACHE_DIR / "indore_dewas_nh52.graphml"
GEOJSON_FILE = CACHE_DIR / "nh52_segments.geojson"
CSV_FILE = CACHE_DIR / "nh52_curvature.csv"

NH52_BBOX = (
    75.85,
    22.90,
    75.98,
    22.98
)

ox.settings.use_cache = True
ox.settings.log_console = False


# =========================================
# 1. LOAD OR DOWNLOAD NETWORK
# =========================================

def get_road_network(force_download=False):

    if CACHE_FILE.exists() and not force_download:

        try:
            print("Loading local OSM cache...")

            graph = ox.load_graphml(CACHE_FILE)

            print("Offline cache loaded successfully!")

            return graph, "Loaded from offline cache"

        except Exception as error:
            print("Cache loading failed:", error)

    try:
        print("Connecting to OpenStreetMap...")
        print("Downloading road network...")

        graph = ox.graph_from_bbox(
            bbox=NH52_BBOX,
            network_type="drive",
            simplify=True,
            retain_all=True
        )

        ox.save_graphml(graph, CACHE_FILE)

        print("OSM data saved successfully!")

        return graph, "Downloaded from OpenStreetMap"

    except Exception as error:

        print("OSM download failed:", error)

        return None, f"Download failed: {error}"


# =========================================
# 2. NETWORK STATISTICS
# =========================================

def get_network_stats(graph):

    if graph is None:
        return None

    total_length = sum(
        data.get("length", 0)
        for _, _, data in graph.edges(data=True)
    )

    return {
        "nodes": len(graph.nodes),
        "edges": len(graph.edges),
        "total_road_length_km": round(
            total_length / 1000, 2
        )
    }


# =========================================
# 3. NH52 REFERENCE CHECK
# =========================================

def is_nh52_ref(value):

    if value is None:
        return False

    values = value if isinstance(value, list) else [value]

    for item in values:

        if re.search(
            r"\bNH[\s-]*52\b",
            str(item).upper()
        ):
            return True

    return False


# =========================================
# 4. ROAD IDENTIFICATION
# =========================================

def identify_roads(graph):

    refs = Counter()
    names = Counter()

    for _, _, data in graph.edges(data=True):

        road_ref = data.get("ref")
        road_name = data.get("name")

        if road_ref:

            values = (
                road_ref
                if isinstance(road_ref, list)
                else [road_ref]
            )

            for ref in values:
                refs[str(ref)] += 1

        if road_name:

            values = (
                road_name
                if isinstance(road_name, list)
                else [road_name]
            )

            for name in values:
                names[str(name)] += 1

    print("\nROAD REFERENCES")
    print("----------------------------")

    for ref, count in refs.most_common(20):
        print(f"{ref}: {count} edges")

    print("\nROAD NAMES")
    print("----------------------------")

    for name, count in names.most_common(20):
        print(f"{name}: {count} edges")

    print("\nNH52 MATCHES")
    print("----------------------------")

    for ref, count in refs.items():

        if is_nh52_ref(ref):
            print(f"{ref}: {count} edges")


# =========================================
# 5. FETCH NH52 ROAD FEATURES
# =========================================

def extract_nh52_geometry(graph):

    print("\nFETCHING NH52 ROAD FEATURES")
    print("----------------------------")

    try:

        features = ox.features_from_bbox(
            bbox=NH52_BBOX,
            tags={"ref": "NH52"}
        )

        if features.empty:

            print("No exact NH52 feature returned.")
            print("Trying graph-based extraction...")

            edges = ox.graph_to_gdfs(
                graph,
                nodes=False,
                edges=True
            )

            nh52 = edges[
                edges["ref"].apply(is_nh52_ref)
            ].copy()

        else:

            nh52 = features[
                features.geometry.geom_type.isin(
                    ["LineString", "MultiLineString"]
                )
            ].copy()

            if "ref" in nh52.columns:

                nh52 = nh52[
                    nh52["ref"].apply(is_nh52_ref)
                ].copy()

        if nh52.empty:

            print("NH52 geometry not found.")
            return None

        nh52 = nh52.to_crs("EPSG:4326")

        nh52.to_file(
            GEOJSON_FILE,
            driver="GeoJSON"
        )

        print("NH52 features found:", len(nh52))

        for index, geometry in enumerate(nh52.geometry):

            if geometry is None or geometry.is_empty:
                continue

            if geometry.geom_type == "LineString":

                print(
                    f"Feature {index}: "
                    f"{len(geometry.coords)} coordinates"
                )

            elif geometry.geom_type == "MultiLineString":

                for line_index, line in enumerate(geometry.geoms):

                    print(
                        f"Feature {index}, Line {line_index}: "
                        f"{len(line.coords)} coordinates"
                    )

        print("GeoJSON saved:", GEOJSON_FILE)

        return nh52

    except Exception as error:

        print("NH52 extraction error:", error)
        return None


# =========================================
# 6. CALCULATE CURVATURE
# =========================================

def calculate_nh52_curvature():

    if not GEOJSON_FILE.exists():

        print("GeoJSON file not found!")
        return

    print("\nCALCULATING NH52 CURVATURE")
    print("----------------------------")

    roads = gpd.read_file(GEOJSON_FILE)

    if roads.empty:

        print("No road geometry available.")
        return

    projected_crs = roads.estimate_utm_crs()

    if projected_crs is None:

        print("Could not determine projected CRS.")
        return

    roads = roads.to_crs(projected_crs)

    results = []

    print("\nGEOMETRY DEBUG")
    print("----------------------------")

    for segment_id, geometry in enumerate(roads.geometry):

        if geometry is None or geometry.is_empty:
            continue

        if isinstance(geometry, LineString):

            lines = [geometry]

        elif isinstance(geometry, MultiLineString):

            lines = list(geometry.geoms)

        else:
            continue

        for line_index, line in enumerate(lines):

            coords = list(line.coords)

            print(
                f"Segment {segment_id}, "
                f"Line {line_index}, "
                f"Points: {len(coords)}"
            )

            if len(coords) < 3:

                print("Skipping: Need at least 3 real coordinates.")
                continue

            for i in range(len(coords) - 2):

                p1 = coords[i]
                p2 = coords[i + 1]
                p3 = coords[i + 2]

                radius = calculate_menger_radius(
                    p1, p2, p3
                )

                if radius is not None:

                    results.append({
                        "segment": segment_id,
                        "line": line_index,
                        "point_index": i,
                        "radius_m": radius
                    })

    df = pd.DataFrame(
        results,
        columns=[
            "segment",
            "line",
            "point_index",
            "radius_m"
        ]
    )

    df.to_csv(CSV_FILE, index=False)

    print("\nCURVATURE RESULTS")
    print("----------------------------")

    print("Total curvature points:", len(df))

    if df.empty:

        print("No valid curvature points.")
        print("Actual OSM geometry needs further investigation.")

    else:

        finite = df[
            df["radius_m"].apply(
                lambda value: pd.notna(value)
                and value != float("inf")
            )
        ]

        print("Finite radius points:", len(finite))

        if not finite.empty:

            print(
                "Minimum radius:",
                round(finite["radius_m"].min(), 2),
                "metres"
            )

            print(
                "Maximum radius:",
                round(finite["radius_m"].max(), 2),
                "metres"
            )

    print("CSV saved:", CSV_FILE)


# =========================================
# 7. MAIN TEST
# =========================================

if __name__ == "__main__":

    print("\nROAD SENSE AI - OSM TEST")
    print("================================")

    graph, status = get_road_network(
        force_download=True
    )

    print("\nStatus:", status)

    if graph is not None:

        stats = get_network_stats(graph)

        print("\nNETWORK STATISTICS")
        print("----------------------------")

        print("Nodes:", stats["nodes"])
        print("Edges:", stats["edges"])

        print(
            "Total road length:",
            stats["total_road_length_km"],
            "km"
        )

        identify_roads(graph)

        nh52_geometry = extract_nh52_geometry(graph)

        if (
            nh52_geometry is not None
            and not nh52_geometry.empty
        ):

            calculate_nh52_curvature()

        print("\n================================")
        print("OSM ENGINE TEST COMPLETED")
        print("================================")

    else:

        print("\nOSM ENGINE COULD NOT LOAD DATA")
