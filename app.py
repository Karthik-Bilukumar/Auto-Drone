"""
============================================================
 Flask Backend  –  Paint-Drone Control Server
============================================================

Runs on the laptop.  Connects to a single ESP32-CAM board at
192.168.4.1 which acts as WiFi AP, MJPEG streamer, and relay
controller all in one.

Endpoints:
  GET  /               → serves the web UI (static/index.html)
  GET  /video_feed     → proxies MJPEG stream from ESP32-CAM
  POST /capture        → grabs one frame, runs paint detection,
                         returns base64 image + 8×12 boolean grid
  POST /spray_sequence → accepts list of cells, executes the
                         spray sequence with SSE progress events

Run:
  pip install -r requirements.txt
  python app.py
============================================================
"""

import cv2
import numpy as np
import base64
import time
import json
import requests
from flask import Flask, Response, request, jsonify, send_from_directory
from flask_cors import CORS

# ── PaintDetector class (provided detection algorithm) ──────
# Copied verbatim from the existing MASTER_paint_drone.py.
# It analyses a camera frame and produces a binary mask of
# white / unpainted regions.


class PaintDetector:
    """Detects unpainted (white) areas in a camera frame."""

    def __init__(self):
        # CLAHE = Contrast-Limited Adaptive Histogram Equalisation.
        # It enhances local contrast so we can detect whites more
        # reliably in uneven lighting.
        self.clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))

    def detect_whites(self, frame, sensitivity=50):
        """
        Run multi-method white detection on *frame*.

        Parameters
        ----------
        frame : np.ndarray   BGR image from the camera.
        sensitivity : int    0–100; higher = more aggressive detection.

        Returns
        -------
        dict with keys:
            'regions'       – list of detected region dicts
            'combined_mask' – uint8 binary mask (255 = white)
        """
        h, w = frame.shape[:2]

        # Convert to several colour spaces
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        hsv  = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        gray_enhanced = self.clahe.apply(gray)
        lab  = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l_enhanced = self.clahe.apply(lab[:, :, 0])

        # --- Method 1: Adaptive threshold ---
        adaptive_mask = cv2.adaptiveThreshold(
            gray_enhanced, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            blockSize=51,
            C=-5 - (sensitivity // 10)
        )

        # --- Method 2: Relative brightness threshold ---
        mean_brightness = gray.mean()
        threshold = max(50, mean_brightness - 20 + (sensitivity // 2))
        _, relative_mask = cv2.threshold(gray, int(threshold), 255,
                                         cv2.THRESH_BINARY)

        # --- Method 3: Low saturation + not dark ---
        s_channel = hsv[:, :, 1]
        v_channel = hsv[:, :, 2]
        max_saturation = 40 + sensitivity
        min_brightness = max(30, 80 - sensitivity)
        low_sat  = (s_channel < max_saturation).astype(np.uint8) * 255
        not_dark = (v_channel > min_brightness).astype(np.uint8) * 255
        saturation_mask = cv2.bitwise_and(low_sat, not_dark)

        # --- Method 4: Otsu auto-threshold ---
        _, otsu_mask = cv2.threshold(gray_enhanced, 0, 255,
                                      cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # --- Method 5: LAB L-channel threshold ---
        l_mean = l_enhanced.mean()
        l_threshold = max(80, l_mean - 10 + (sensitivity // 3))
        _, lab_mask = cv2.threshold(l_enhanced, int(l_threshold), 255,
                                     cv2.THRESH_BINARY)

        # --- Method 6: Blurred brightness threshold ---
        blurred = cv2.GaussianBlur(gray, (21, 21), 0)
        blur_threshold = max(40, blurred.mean() - 15 + (sensitivity // 2))
        _, blur_mask = cv2.threshold(blurred, int(blur_threshold), 255,
                                      cv2.THRESH_BINARY)

        # --- Weighted combination of all methods ---
        combined = np.zeros_like(gray, dtype=np.float32)
        combined += adaptive_mask.astype(np.float32)   * 0.30
        combined += relative_mask.astype(np.float32)   * 0.20
        combined += saturation_mask.astype(np.float32) * 0.25
        combined += otsu_mask.astype(np.float32)       * 0.10
        combined += lab_mask.astype(np.float32)        * 0.10
        combined += blur_mask.astype(np.float32)       * 0.05

        combined = np.clip(combined, 0, 255).astype(np.uint8)
        _, combined_mask = cv2.threshold(combined, 100, 255,
                                          cv2.THRESH_BINARY)

        # --- Morphological clean-up ---
        kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        kernel_large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN,
                                          kernel_small)
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE,
                                          kernel_large)

        # --- Extract region info from contours ---
        regions = []
        contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_SIMPLE)
        min_area = (w * h) * 0.005  # Ignore tiny blobs

        for contour in contours:
            area = cv2.contourArea(contour)
            if area < min_area:
                continue

            x, y, rw, rh = cv2.boundingRect(contour)
            hull = cv2.convexHull(contour)
            hull_area = cv2.contourArea(hull)
            solidity = area / hull_area if hull_area > 0 else 0
            roi_gray = gray[y:y + rh, x:x + rw]
            roi_sat  = s_channel[y:y + rh, x:x + rw]

            # Confidence score from several features
            size_score    = min(1.0, area / (w * h * 0.1))
            sat_score     = 1.0 - (roi_sat.mean() / 255)
            uniform_score = 1.0 - min(1.0, roi_gray.std() / 50)
            confidence = (size_score * 0.25 + solidity * 0.25 +
                          sat_score * 0.30 + uniform_score * 0.20)

            regions.append({
                'box':        (x, y, rw, rh),
                'center':     (x + rw // 2, y + rh // 2),
                'confidence': confidence,
                'contour':    contour
            })

        regions.sort(key=lambda r: r['confidence'], reverse=True)
        return {'regions': regions, 'combined_mask': combined_mask}


# ── Grid builder helper ─────────────────────────────────────

GRID_ROWS = 8
GRID_COLS = 12


def build_grid_from_mask(mask):
    """
    Divide *mask* into an 8×12 grid and decide which cells are
    "unpainted" (≥ 40 % white pixels).

    Returns a list-of-lists (8 rows × 12 cols) of booleans.
    """
    h, w = mask.shape[:2]
    cell_w = max(1, w // GRID_COLS)
    cell_h = max(1, h // GRID_ROWS)

    # Extra morphological clean-up specific to grid building
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    clean = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, kernel)

    grid = []
    for r in range(GRID_ROWS):
        row = []
        for c in range(GRID_COLS):
            x0 = c * cell_w
            y0 = r * cell_h
            # Last column/row stretches to the edge
            x1 = w if c == GRID_COLS - 1 else (c + 1) * cell_w
            y1 = h if r == GRID_ROWS - 1 else (r + 1) * cell_h
            cell = clean[y0:y1, x0:x1]
            if cell.size == 0:
                row.append(False)
                continue
            filled = float(np.count_nonzero(cell)) / float(cell.size)
            row.append(filled >= 0.4)  # 40 % threshold
        grid.append(row)
    return grid


# ── ESP32-CAM address (single board: AP + camera + relay) ───

ESP32_URL = "http://192.168.4.1"   # ESP32-CAM is the AP itself

# ── Flask application ───────────────────────────────────────

app = Flask(__name__, static_folder="static")
CORS(app)  # Allow cross-origin requests from the browser

# Instantiate the paint detector once at startup
detector = PaintDetector()

# Track when data was last received from ESP32-CAM.
# Used by /ping so the browser can check connectivity without
# hitting the ESP32 directly (which fails during streaming
# because the ESP32's WebServer is single-threaded).
import threading
_esp32_lock = threading.Lock()
_last_esp32_contact = 0.0   # time.time() of last successful byte


# ─────────────────────────────────────────
#  GET /  –  Serve the web UI
# ─────────────────────────────────────────
@app.route("/")
def index():
    return send_from_directory("static", "index.html")


# ─────────────────────────────────────────
#  GET /video_feed  –  Proxy MJPEG stream
# ─────────────────────────────────────────
@app.route("/video_feed")
def video_feed():
    """
    Proxy the MJPEG stream from the ESP32-CAM so the browser
    can display it without running into CORS issues.
    """
    def generate():
        global _last_esp32_contact
        try:
            # Open a streaming connection to the camera
            resp = requests.get(f"{ESP32_URL}/stream",
                                stream=True, timeout=10)
            # Forward the raw bytes to the browser
            for chunk in resp.iter_content(chunk_size=4096):
                with _esp32_lock:
                    _last_esp32_contact = time.time()
                yield chunk
        except requests.exceptions.RequestException as e:
            print(f"[video_feed] Stream error: {e}")
            return

    return Response(
        generate(),
        mimetype="multipart/x-mixed-replace; boundary=----frame"
    )


# ─────────────────────────────────────────
#  GET /ping  –  ESP32 connectivity check
# ─────────────────────────────────────────
@app.route("/ping")
def ping():
    """
    Report whether the ESP32-CAM is reachable.  Because the
    ESP32's WebServer is single-threaded and blocked while
    streaming MJPEG, we can't hit its /ping during a stream.
    Instead we check whether the video proxy received data
    recently (within 5 s).  If no stream is active, we try
    a direct HTTP ping as fallback.
    """
    global _last_esp32_contact
    with _esp32_lock:
        age = time.time() - _last_esp32_contact

    # Stream is actively delivering frames → ESP32 is online
    if age < 5:
        return jsonify({"status": "ok", "source": "stream"})

    # No active stream – try a direct ping (will work when
    # nobody is connected to /stream)
    try:
        r = requests.get(f"{ESP32_URL}/ping", timeout=2)
        if r.ok:
            with _esp32_lock:
                _last_esp32_contact = time.time()
            return jsonify({"status": "ok", "source": "direct"})
    except requests.exceptions.RequestException:
        pass

    return jsonify({"status": "offline"}), 503


# ─────────────────────────────────────────
#  POST /capture  –  Grab frame & detect
# ─────────────────────────────────────────
@app.route("/capture", methods=["POST"])
def capture():
    """
    Grab a single JPEG frame via the ESP32-CAM's dedicated
    /capture_frame endpoint (avoids conflicting with the
    active MJPEG /stream connection), run the PaintDetector,
    and return:
      - base64-encoded JPEG of the captured frame
      - 8×12 boolean grid of detected unpainted cells
      - count of active cells
    """
    try:
        # Use dedicated single-frame endpoint instead of parsing stream
        resp = requests.get(f"{ESP32_URL}/capture_frame", timeout=10)

        if resp.status_code != 200:
            return jsonify({"error": "Camera capture failed"}), 502

        jpeg_bytes = resp.content

        # Decode JPEG into OpenCV image
        np_arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if frame is None:
            return jsonify({"error": "Frame decode failed"}), 500

        # Run detection
        results = detector.detect_whites(frame, sensitivity=50)
        mask = results["combined_mask"]
        grid = build_grid_from_mask(mask)
        cell_count = sum(cell for row in grid for cell in row)

        _, jpeg_encoded = cv2.imencode(".jpg", frame,
                                        [cv2.IMWRITE_JPEG_QUALITY, 90])
        b64_image = base64.b64encode(jpeg_encoded.tobytes()).decode("utf-8")

        return jsonify({
            "image":      b64_image,
            "grid":       grid,
            "cell_count": cell_count
        })

    except requests.exceptions.RequestException as e:
        return jsonify({"error": f"Camera connection failed: {e}"}), 502
    except Exception as e:
        return jsonify({"error": f"Capture failed: {e}"}), 500


# ─────────────────────────────────────────
#  POST /spray_sequence  –  Execute spray run (SSE)
# ─────────────────────────────────────────
@app.route("/spray_sequence", methods=["POST"])
def spray_sequence():
    """
    Accepts a JSON body: {"cells": [[row, col], [row, col], ...]}
    Executes the spray sequence one cell at a time and streams
    progress to the browser via Server-Sent Events (SSE).

    Event data format (JSON strings):
      {"status":"moving",   "cell":i, "total":n, "row":r, "col":c}
      {"status":"spraying", "cell":i}
      {"status":"done",     "cell":i}
      {"status":"complete", "total":n}
    """
    # Parse the cell list from the request body
    data = request.get_json(force=True)
    cells = data.get("cells", [])

    if not cells:
        return jsonify({"error": "No cells provided"}), 400

    def generate():
        n = len(cells)  # Total cells to spray

        for i, (row, col) in enumerate(cells):
            # ── Step 1: Tell the user to move to this cell ──
            event = json.dumps({
                "status": "moving",
                "cell":   i + 1,
                "total":  n,
                "row":    row,
                "col":    col
            })
            yield f"data: {event}\n\n"

            # Wait 3 seconds so the person can reposition
            time.sleep(3)

            # ── Step 2: Fire the spray ──
            event = json.dumps({
                "status": "spraying",
                "cell":   i + 1
            })
            yield f"data: {event}\n\n"

            # Send the spray command to the ESP32-CAM
            try:
                resp = requests.post(
                    f"{ESP32_URL}/spray",
                    json={"duration_ms": 800},
                    timeout=5
                )
                resp.raise_for_status()
            except requests.exceptions.RequestException as e:
                # If communication fails, log it but continue
                print(f"[spray_sequence] Spray error at cell "
                      f"({row},{col}): {e}")

            # Wait for the spray to finish (800 ms + small buffer)
            time.sleep(1.0)

            # ── Step 3: Mark this cell as done ──
            event = json.dumps({
                "status": "done",
                "cell":   i + 1
            })
            yield f"data: {event}\n\n"

        # ── All cells finished ──
        event = json.dumps({
            "status": "complete",
            "total":  n
        })
        yield f"data: {event}\n\n"

    return Response(
        generate(),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",          # Disable Nginx buffering
            "Access-Control-Allow-Origin": "*",
        }
    )


# ── Main entry point ────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 56)
    print("  Paint-Drone Flask Backend")
    print(f"  ESP32-CAM : {ESP32_URL}")
    print("  Web UI    : http://0.0.0.0:5000")
    print("=" * 56)
    # debug=False in production; set True during development
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)