# RoadSense-AI 🚗
### AI-Powered Road Safety Monitoring System

RoadSense-AI is an AI-powered road safety prototype designed to help identify potential road hazards and provide drivers with timely warnings. It combines computer vision, GPS telemetry, OpenStreetMap road geometry, mathematical curve analysis, and physics-based speed calculations in a unified Streamlit dashboard.

The project focuses on improving awareness of road conditions, particularly on rural roads and highways where visibility, sharp curves, and unexpected obstacles can create safety risks.

---

## 🚀 Key Features

### 1. AI-Based Object Detection
- Uses **YOLOv8 Nano** for real-time object detection.
- Integrates **OpenCV** for video and webcam processing.
- Supports live webcam-based detection and video input.
- Detects road-related objects and potential hazards.
- Connects detected hazards to the shared alert system.

### 2. GPS-Based Live Driving
- Supports browser-based GPS positioning.
- Includes an architecture for paired Android phone GPS through the GPS bridge.
- Validates GPS coordinates, accuracy, and timestamp freshness.
- Uses GPS telemetry for road matching and live driving calculations.
- Displays relevant location and driving information on the dashboard.

### 3. OpenStreetMap Road Integration
- Uses **OSMnx** and OpenStreetMap road-network data.
- Includes locally stored road-network data for the Indore region and NH52.
- Uses road geometry for curve-related analysis.
- Connects GPS positions with available road-network information.
- Includes road geometry datasets in the `data/osm/` directory.

### 4. Menger Curvature Analysis
RoadSense-AI uses Menger curvature to estimate road curvature from geometric points.

The mathematical relationship is:

\[
\kappa = \frac{4A}{abc}
\]

Where:
- \(\kappa\) = Menger curvature
- \(A\) = Area of the triangle formed by three points
- \(a,b,c\) = Lengths of the triangle's sides

The corresponding curve radius is:

\[
R = \frac{1}{|\kappa|}
\]

For a straight or nearly straight road, the estimated radius approaches infinity.

This calculation helps the system identify curved road sections and use their geometry in safe-speed calculations.

### 5. Physics-Based Safe Speed Calculation
The system combines road curvature and driving conditions to estimate safe-speed information.

It uses stopping-distance physics:

\[
d = vt + \frac{v^2}{2\mu g}
\]

Where:
- \(d\) = Estimated stopping distance
- \(v\) = Vehicle speed
- \(t\) = Reaction time
- \(\mu\) = Friction coefficient
- \(g\) = Gravitational acceleration

The physics engine also considers available road and driving-condition inputs to calculate:
- Estimated safe speed
- Stopping distance
- Risk score
- Overspeed status

These are prototype estimates, not certified driving instructions.

### 6. Centralized Alert Coordination
RoadSense-AI uses a shared alert coordinator to manage different warning events.

- Combines road-risk and AI vision alert events.
- Assigns priorities to alert events.
- Applies event-specific cooldowns to reduce repeated warnings.
- Maintains a queue for pending alerts.
- Gives higher-priority events preference when multiple alerts are waiting.
- Avoids dispatching another alert while the speech system is busy.
- Rejects road-risk events when GPS information is invalid or stale.

### 7. Multilingual Voice Alerts
- Uses browser-based text-to-speech for spoken warnings.
- Connects YOLO hazard detections with voice alerts.
- Supports spoken road-risk warnings.
- Uses the centralized alert coordinator to manage alert timing and priority.

### 8. Interactive Streamlit Dashboard
- Live driving dashboard.
- AI vision monitoring panel.
- GPS and road telemetry display.
- Curve-radius and safe-speed information.
- Risk and overspeed indicators.
- Responsive layout improvements for mobile screens.
- Dashboard updates using incoming telemetry.

---

## 🧠 System Architecture

The application is divided into separate Python modules so that detection, GPS processing, road geometry, physics calculations, and alert management can work together.

```text
                    RoadSense-AI
                         |
                  Streamlit App
                     App.py
                         |
       +-----------------+------------------+
       |                 |                  |
   AI Vision          Live GPS          Dashboard
       |                 |                  |
 vision_engine.py   live_drive.py       Streamlit UI
       |                 |
    YOLOv8           GPS Processing
       |                 |
    OpenCV          Road Matching
       |                 |
       |             OSM Data
       |                 |
       |            Curvature Analysis
       |                 |
       |             speed_engine.py
       |                 |
       +----------+------+
                  |
          alert_coordinator.py
                  |
          Priority Alert Queue
                  |
          Browser Voice Alerts
```

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core application logic |
| Streamlit | Interactive web dashboard |
| YOLOv8 Nano | Object detection |
| OpenCV | Image and video processing |
| OSMnx | OpenStreetMap road-network processing |
| GeoPandas | Geospatial data handling |
| Shapely | Geometric calculations |
| NumPy | Mathematical calculations |
| Pandas | Data processing |
| HTML / JavaScript | Browser GPS component |
| Git & GitHub | Version control and source hosting |
| Streamlit Community Cloud | Web application deployment |

---

## 📁 Project Structure

```text
RoadSense-AI/
│
├── App.py
├── live_drive.py
├── vision_engine.py
├── speed_engine.py
├── osm_engine.py
├── gps_bridge.py
├── alert_coordinator.py
│
├── gps_component/
│   └── index.html
│
├── data/
│   └── osm/
│       ├── indore_dewas_nh52.graphml
│       ├── indore_madhya_pradesh_india.graphml
│       ├── nh52_curvature.csv
│       └── nh52_segments.geojson
│
├── yolov8n.pt
├── alert.mp3
├── PHONE_GPS_SETUP.md
│
├── test_alert_coordinator.py
├── test_geometry.py
├── test_gps_bridge.py
│
├── requirements.txt
├── packages.txt
└── .streamlit/
    └── config.toml
```

---

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/akshaysoni2929-alt/RoadSense-AI.git
```

### 2. Navigate to the project directory

```bash
cd RoadSense-AI
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the application

```bash
streamlit run App.py
```

The application will open in your browser.

---

## 🧪 Testing

The project includes separate test files for important modules:

| Test File | Purpose |
|---|---|
| `test_alert_coordinator.py` | Alert priority, cooldown, and queue behaviour |
| `test_geometry.py` | Geometric and curvature calculations |
| `test_gps_bridge.py` | GPS bridge functionality |

Run the tests using:

```bash
pytest -v
```

---

## 🌐 Deployment

RoadSense-AI is deployed using **Streamlit Community Cloud** and connected to its GitHub repository.

The application can be updated by pushing changes to the connected GitHub branch. Streamlit Community Cloud then rebuilds the application.

---

## ⚠️ Current Scope and Limitations

- RoadSense-AI is a prototype intended for development and demonstration.
- Safe-speed and stopping-distance outputs are estimates based on available inputs and assumptions.
- GPS accuracy and availability depend on the device, browser permissions, and connection.
- Paired-phone GPS functionality depends on the configured GPS bridge being reachable.
- Cloud-hosted applications have limitations when accessing a visitor's local hardware, such as a webcam, directly through server-side OpenCV.
- Detection performance depends on lighting, camera quality, model limitations, and input video conditions.
- This system is not a certified vehicle safety system and should not replace driver judgement or established road-safety equipment.

---

## 🎯 Project Objective

The objective of RoadSense-AI is to bring together computer vision, GPS-based road monitoring, geometric road analysis, and physics-based calculations to create a unified road-safety awareness platform.

By combining these technologies, the project explores how AI and real-time telemetry can help identify potential hazards and communicate useful warnings to drivers.

---

**Developed as an AI-based road safety project.**

**Repository:** [RoadSense-AI on GitHub](https://github.com/akshaysoni2929-alt/RoadSense-AI)
