#!/usr/bin/env python3
"""HOUND Detector - YOLOv8n face/pet detection on the body.

Polls the MJPEG camera stream (port 8084), runs YOLOv8n inference at 1 Hz.
While lock-screen active: detects faces/pets, writes to /tmp/hound-detection.json.
While unlocked: idle (zero CPU).

Communication:
  - Listens for start/stop signals on local TCP port 18765
  - Writes detection results to /tmp/hound-detection.json (polled by voice-bridge)
  - Bridge broadcasts faceDetected events to HUD clients

Motion alert support:
  - "motionAlertOn" command: sets flag to keep YOLO running continuously
  - "motionAlertOff" command: clears flag, detector stops on next "stop"
  - "stop" respects motion alert flag: ignores stop if flag is set

The detector-server runs as a systemd user service on the body.
"""
import asyncio
import json
import os
import sys
import time
from pathlib import Path

# Add the venv to the path so we can import torch/ultralytics
VENV_PATH = "/opt/ollie-body/hound-wake-venv"
if os.path.isdir(VENV_PATH):
    venv_lib = os.path.join(VENV_PATH, "lib", "python3.13", "site-packages")
    if venv_lib not in sys.path:
        sys.path.insert(0, venv_lib)

import cv2
import numpy as np
import torch
from ultralytics import YOLO

try:
    import face_recognition
except ImportError:
    pass  # face verify optional — falls back to any-person match

# Configuration
MJPEG_URL = "http://localhost:8084/"  # MJPEG stream from hound-mjpeg service
MODEL_PATH = "/opt/ollie-body/models/yolov8n.pt"
CONTROL_PORT = 18765  # Local TCP for start/stop signals
INFERENCE_INTERVAL = 1.0  # 1 Hz polling while active
CONFIDENCE_THRESHOLD = 0.6
DETECTION_FILE = "/tmp/hound-detection.json"

# JPEG markers (for grabbing a single frame from the multipart MJPEG stream)
SOI = b"\xff\xd8"
EOI = b"\xff\xd9"

# YOLO classes of interest (COCO)
FACE_CLASSES = {0}       # person
PET_CLASSES = {16}       # dog


class DetectorState:
    """Shared state for the detector - always a single mutable object."""
    def __init__(self):
        self.running = False
        self.model = None
        self.last_result = None
        self.last_inference_time = 0
        self.motion_alert_on = False  # Keep running even after "stop"


state = DetectorState()


def load_model():
    """Load YOLOv8n model once."""
    print(f"Detector: loading model from {MODEL_PATH}", flush=True)
    try:
        model = YOLO(MODEL_PATH)
        print("Detector: model loaded successfully", flush=True)
        return model
    except Exception as e:
        print(f"Detector: model load error: {e}", flush=True)
        return None


def run_inference(frame):
    """Run YOLOv8n inference on a single frame. Returns detection dict."""
    if state.model is None:
        return None
    
    try:
        results = state.model(frame, verbose=False, conf=0.25)
        detections = []
        
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            
            for box in boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                xyxy = box.xyxy[0].cpu().numpy()
                
                # Filter by our target classes
                if cls_id not in FACE_CLASSES and cls_id not in PET_CLASSES:
                    continue
                
                if conf < CONFIDENCE_THRESHOLD:
                    continue
                
                label = "face" if cls_id in FACE_CLASSES else "pet"
                detections.append({
                    "class": label,
                    "confidence": conf,
                    "bbox": {
                        "x": int(xyxy[0]),
                        "y": int(xyxy[1]),
                        "w": int(xyxy[2] - xyxy[0]),
                        "h": int(xyxy[3] - xyxy[1]),
                    }
                })
        
        return detections if detections else None
    except Exception as e:
        print(f"Detector: inference error: {e}", flush=True)
        return None


def write_detection(result: dict):
    """Write detection result to shared file for bridge to poll."""
    try:
        tmp = DETECTION_FILE + ".tmp"
        with open(tmp, 'w') as f:
            json.dump(result, f)
        os.rename(tmp, DETECTION_FILE)
    except Exception as e:
        print(f"Detector: file write error: {e}", flush=True)


FACE_ENCODINGS_DIR = os.environ.get("FACE_ENCODINGS_DIR", "/home/ollie/.hound/face_refs")
FACE_MATCH_THRESHOLD = 0.6

# Lazy-load encodings on first call (avoid startup cost)
_cached_encodings = None


def _load_face_encodings():
    """Load pre-computed face encodings from .npy files. Lazy-loaded."""
    global _cached_encodings
    if _cached_encodings is not None:
        return _cached_encodings
    try:
        encs = []
        if os.path.isdir(FACE_ENCODINGS_DIR):
            for fname in sorted(os.listdir(FACE_ENCODINGS_DIR)):
                if fname.endswith('.npy'):
                    full_path = os.path.join(FACE_ENCODINGS_DIR, fname)
                    encoding = np.load(full_path)
                    name = fname.replace('.npy', '')
                    encs.append((name, encoding))
        _cached_encodings = encs
    except Exception as e:
        print(f"Detector: face encoding load error: {e}", flush=True)
        _cached_encodings = []
    return _cached_encodings


def _verify_face(frame, encodings):
    """
    Encode faces from frame and compare to reference encodings.
    Returns (match, identity, distance).
    """
    try:
        snap_encs = face_recognition.face_encodings(frame)
        if not snap_encs:
            # frame too small or no face found — fall back to any-person match
            # (YOLO already detected a face; we just can't verify identity at this res)
            print("Detector: face_recognition found no face in frame (likely low res), using any-person match", flush=True)
            return True, "unknown", 0.0
        snap_enc = snap_encs[0]

        best_name = None
        best_dist = None
        for name, ref_enc in encodings:
            dist = face_recognition.face_distance([ref_enc], snap_enc)[0]
            if best_dist is None or dist < best_dist:
                best_dist = dist
                best_name = name

        if best_dist is None:
            # No encodings loaded or comparison failed
            return False, "none", 999
        match = bool(best_dist < FACE_MATCH_THRESHOLD)  # numpy bool → Python bool for json.dump
        return match, best_name if match else "other", float(best_dist)
    except Exception as e:
        print(f"Detector: face verify error: {e}", flush=True)
        return False, "none", 999


def process_frame(frame):
    """Process a single frame: run inference, check for face match."""
    if state.running is False:
        return


    # Run inference
    detections = run_inference(frame)

    if detections:
        # Take the highest confidence detection
        best = max(detections, key=lambda d: d["confidence"])

        if best["class"] == "face":
            if state.motion_alert_on:
                # Motion alert mode: YOLO-only, skip face verification.
                # Face verification runs only during face scan mode
                # (when motion_alert_on is False).
                print("Detector: face detected (motion alert, YOLO-only)", flush=True)
                result = {
                    "type": "faceDetected",
                    "status": f"{best['class']}_found",
                    "confidence": best["confidence"],
                    "label": best["class"],
                    "boundingBox": best["bbox"],
                    "match": True,
                    "identity": "unknown",
                    "distance": 0.0
                }
            else:
                # Face scan mode: run face verification
                encodings = _load_face_encodings()
                if encodings:
                    match, identity, dist = _verify_face(frame, encodings)
                    result = {
                        "type": "faceDetected",
                        "status": f"{best['class']}_found",
                        "confidence": best["confidence"],
                        "label": best["class"],
                        "boundingBox": best["bbox"],
                        "match": match,
                        "identity": identity,
                        "distance": round(dist, 4)
                    }
                else:
                    # No encodings loaded — fall back to any-person match
                    print("Detector: no face encodings loaded, using any-person match", flush=True)
                    result = {
                        "type": "faceDetected",
                        "status": f"{best['class']}_found",
                        "confidence": best["confidence"],
                        "label": best["class"],
                        "boundingBox": best["bbox"],
                        "match": True,
                        "identity": "unknown",
                        "distance": 0.0
                    }
        else:
            result = {
                "type": "faceDetected",
                "status": f"{best['class']}_found",
                "confidence": best["confidence"],
                "label": best["class"],
                "boundingBox": best["bbox"],
                "match": False,
                "identity": "none",
                "distance": 0.0
            }

        state.last_result = result

        # Write to shared file for bridge to poll
        write_detection(result)


class MJPEGStream:
    """Single persistent connection to the MJPEG stream; grab frames off it.

    The mjpeg server spawns ONE camera encoder per connection, so we must
    hold exactly one connection for the detector's lifetime (reconnecting
    only on drop). Grabbing a frame = reading the next SOI..EOI segment.
    """

    def __init__(self, url: str, timeout: float = 5.0):
        self.url = url
        self.timeout = timeout
        self.r = None
        self.buf = b""

    def _ensure(self):
        import socket
        import urllib.request

        if self.r is None:
            self.r = urllib.request.urlopen(self.url, timeout=self.timeout)
            # A frozen stream (C920 USB link suspension) never sends data,
            # so conn.read() would block forever and wedge the detector in
            # a stale-frame loop. A socket read timeout turns that into a
            # reconnect attempt instead.
            try:
                self.r.fp._sock.settimeout(self.timeout)
            except AttributeError:
                pass
            self.buf = b""

    def _reset(self):
        try:
            if self.r is not None:
                self.r.close()
        except Exception:
            pass
        self.r = None
        self.buf = b""

    def grab(self) -> bytes | None:
        """Return the next JPEG frame from the stream, or None on failure."""
        import urllib.error

        t0 = time.time()
        while True:
            self._ensure()
            conn = self.r
            if conn is None:
                return None
            try:
                chunk = conn.read(65536)
            except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
                chunk = b""
            if not chunk:
                self._reset()
                if time.time() - t0 > self.timeout:
                    return None
                continue
            self.buf += chunk
            s = self.buf.find(SOI)
            if s < 0:
                if len(self.buf) > 10 * 1024 * 1024:
                    self.buf = b""
                if time.time() - t0 > self.timeout:
                    return None
                continue
            if len(self.buf) < s + 4:
                continue
            e = self.buf.find(EOI, s + 2)
            if e < 0:
                if time.time() - t0 > self.timeout:
                    return None
                continue
            frame = self.buf[s:e + 2]
            self.buf = self.buf[e + 2:]
            return frame

    def close(self):
        self._reset()


_STREAM = MJPEGStream(MJPEG_URL)


def fetch_frame():
    """Fetch a single frame from the MJPEG stream (shared connection, no ffmpeg)."""
    try:
        data = _STREAM.grab()
        if not data or len(data) < 100:
            return None
        arr = np.frombuffer(data, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception as e:
        print(f"Detector: frame fetch error: {e}", flush=True)
        return None


async def control_handler(reader, writer):
    """Handle start/stop/motion alert commands from the HUD via bridge WS."""
    addr = writer.get_extra_info("peername")
    print(f"Detector: control connection from {addr}", flush=True)
    
    try:
        while True:
            data = await reader.readline()
            if not data:
                break
            
            cmd = data.decode().strip().lower()
            if cmd == "start":
                # Fresh stream connection on every arm: a persistent
                # connection backlogs data while idle, so the first frame
                # after a long idle is minutes stale (stale-frame
                # auto-unlock bug, 2026-10-01). A new connection starts
                # at the live tail.
                _STREAM.close()
                state.running = True
                print("Detector: started (fresh stream)", flush=True)
            elif cmd == "stop":
                if state.motion_alert_on:
                    # Motion alert active: keep detector running
                    print("Detector: stopped (motion alert active, keeping YOLO)", flush=True)
                else:
                    state.running = False
                    state.last_result = None
                    # Drop the stream connection while idle: zero CPU and
                    # zero backlog between arms.
                    _STREAM.close()
                    # Clear detection file
                    try:
                        if os.path.exists(DETECTION_FILE):
                            os.unlink(DETECTION_FILE)
                    except:
                        pass
                    print("Detector: stopped", flush=True)
            elif cmd == "motionalerton":
                state.motion_alert_on = True
                state.running = True
                print("Detector: motion alert ON (continuous YOLO)", flush=True)
            elif cmd == "motionalertoff":
                state.motion_alert_on = False
                print("Detector: motion alert OFF", flush=True)
            else:
                print(f"Detector: unknown command: {cmd}", flush=True)
    except Exception as e:
        print(f"Detector: control error: {e}", flush=True)
    finally:
        writer.close()
        try:
            await writer.wait_closed()
        except:
            pass


async def main():
    """Main loop: load model, start detection."""
    # Load model
    state.model = load_model()
    if state.model is None:
        print("Detector: FATAL - could not load model, exiting", flush=True)
        sys.exit(1)
    
    # Start control server
    server = await asyncio.start_server(control_handler, "127.0.0.1", CONTROL_PORT)
    print(f"Detector: control server on :{CONTROL_PORT}", flush=True)
    
    # Main detection loop
    last_inference = 0
    print("Detector: running (1Hz polling, waiting for start signal)", flush=True)
    
    while True:
        now = time.monotonic()
        
        # Pause YOLO while motion alert is recording: release the MJPEG
        # stream so ffmpeg (motion-alert.py) can grab frames exclusively.
        # The signal file is written by the recorder when it starts,
        # removed when it finishes.
        if os.path.exists("/tmp/hound-recording"):
            _STREAM.close()
            await asyncio.sleep(0.1)
            continue
        
        if state.running and (now - last_inference) >= INFERENCE_INTERVAL:
            # Fetch frame + infer OFF the event loop (fetch can block up to
            # 5s, inference ~0.3-1s on CPU) — control_handler must stay
            # responsive so "stop" always lands.
            last_inference = now
            frame = await asyncio.to_thread(fetch_frame)
            if frame is not None:
                await asyncio.to_thread(process_frame, frame)
            else:
                # Frame fetch failed (stream down or FROZEN) — clear any
                # stale detection so a dead freeze can't hold a stale
                # match:true file that the bridge would re-broadcast.
                if state.last_result is not None:
                    state.last_result = None
                    try:
                        if os.path.exists(DETECTION_FILE):
                            os.unlink(DETECTION_FILE)
                    except:
                        pass
                print("Detector: frame fetch failed — stream down/frozen",
                      flush=True)
        
        await asyncio.sleep(0.05)  # Small sleep to avoid busy-wait


def cleanup():
    """Clean up resources."""
    print("Detector: cleaning up", flush=True)
    try:
        if os.path.exists(DETECTION_FILE):
            os.unlink(DETECTION_FILE)
    except:
        pass


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
    finally:
        cleanup()
