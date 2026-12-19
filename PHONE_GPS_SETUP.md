# RoadSense-AI: laptop + Android GPS prototype

## Local/private connection choice

Use Tailscale on the laptop and phone, then Tailscale Serve for private HTTPS. It is encrypted and reachable only by devices signed into your tailnet. A raw LAN HTTP address is not suitable because Android browser geolocation requires a secure HTTPS context. A public relay/cloud GPS database is unnecessary for this prototype and would expose location data to another service.

The Python GPS bridge binds only to `127.0.0.1:8765`; it is not a public listener. Tailscale Serve forwards private HTTPS requests to this local bridge. Pairing uses a one-time code and a temporary bearer token; fixes remain in memory and are not written to disk.

## Setup

1. Install Tailscale on the Windows laptop and Android phone, sign both into the same private tailnet, and enable HTTPS certificates in the tailnet admin settings.
2. From this project folder, create/activate a Python virtual environment and install dependencies:

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   ```

3. In a PowerShell window, expose the local bridge privately:

   ```powershell
   tailscale serve --bg 8765
   ```

   Get the laptop's HTTPS MagicDNS name from Tailscale. Set it for the Streamlit process, without a trailing slash:

   ```powershell
   $env:ROADSENSE_PHONE_URL = "https://laptop-name.example.ts.net"
   ```

4. Start the dashboard:

   ```powershell
   streamlit run App.py
   ```

5. Turn on GPS Mode, select the paired Android phone, create a code, then open `https://laptop-name.example.ts.net/phone` on the phone. Enter the code, pair, and tap **Start GPS sharing**. Allow location access while using the page.

6. On the laptop dashboard, choose **This browser** to use the existing local-browser GPS path. The Android feed is used only when the paired-phone source is selected.

To stop private forwarding later, use `tailscale serve reset` on the laptop. Pair codes expire after two minutes; phone tokens expire after twelve hours. Create a new pairing code when either expires.

## Files and local data

Keep `yolov8n.pt` and `data/osm/indore_madhya_pradesh_india.graphml` in their existing project locations. The app also uses the NH52 CSV/GeoJSON in `data/osm/`. Local webcam capture requires a laptop camera and browser access to the Streamlit page. Tailscale and Android GPS sharing are independent from YOLO/webcam processing.

## Focused checks

Run pairing/validation tests with `python -m unittest test_gps_bridge -v`. Then verify the bridge locally, phone pairing and a real GPS fix, OSM matching on a reliable fix, and finally YOLO/video and combined dashboard operation. The phone and Tailscale steps require physical devices and cannot be simulated by the unit test.
