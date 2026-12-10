#!/usr/bin/env python3
"""Motion alert recording controller.

Grabs frames from the MJPEG stream (http://127.0.0.1:8084/) and records a 10s clip
when a face is detected. Manages clip counting and storage rotation.

Usage:
  motion-alert.py          # Record one 10s clip (standalone test)
  motion-alert.py --loop   # Continuous polling mode (used by bridge)
"""

import os
import signal
import subprocess
import sys
import time
import glob
import argparse
from datetime import datetime

RECORDINGS_DIR = os.path.expanduser("~/.hound/recordings")
MJPEG_URL = "http://127.0.0.1:8084/"
CLIP_DURATION = 10  # seconds
MAX_CLIPS = 100
MAX_SIZE_GB = 10
# FFmpeg processes MJPEG at ~9fps on the body; 10s clip takes ~17s wall-clock
RECORD_TIMEOUT = 30  # seconds

_recording = False
_stop_signal = False


def handle_sigterm(signum, frame):
    """Finish current clip on SIGTERM."""
    global _recording, _stop_signal
    _recording = False
    _stop_signal = True
    sys.exit(0)


signal.signal(signal.SIGTERM, handle_sigterm)


def ensure_dir():
    """Create recordings directory if it doesn't exist."""
    os.makedirs(RECORDINGS_DIR, exist_ok=True)


def rotate_clips():
    """Remove oldest clips if count > MAX_CLIPS or total size > MAX_SIZE_GB."""
    ensure_dir()

    # Count-based rotation
    clips = sorted(glob.glob(os.path.join(RECORDINGS_DIR, "*.mp4")))
    while len(clips) > MAX_CLIPS:
        oldest = clips.pop(0)
        try:
            os.remove(oldest)
        except OSError:
            break

    # Size-based rotation (fallback)
    if clips:
        total_size = sum(os.path.getsize(c) for c in clips)
        max_bytes = MAX_SIZE_GB * 1024 * 1024 * 1024
        while total_size > max_bytes and clips:
            oldest = clips.pop(0)
            try:
                total_size -= os.path.getsize(oldest)
                os.remove(oldest)
            except OSError:
                break


def get_clip_count():
    """Return the number of .mp4 files in the recordings directory."""
    ensure_dir()
    clips = glob.glob(os.path.join(RECORDINGS_DIR, "*.mp4"))
    return len(clips)


def record_clip():
    """Record a 10-second clip from the MJPEG stream. Returns True on success.

    Uses the MJPEG stream at http://127.0.0.1:8084/ which is already running
    and serving frames from /dev/video0, so we don't need direct v4l2 access.

    Signals the detector to pause YOLO by writing /tmp/hound-recording so
    ffmpeg can grab the MJPEG stream exclusively (no contention with YOLO).
    """
    global _recording
    _recording = True

    # Signal detector to pause YOLO — release MJPEG stream for ffmpeg
    with open("/tmp/hound-recording", "w") as f:
        f.write("1")
    print("[motion-alert] YOLO paused, recording starting...", flush=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    clip_path = os.path.join(RECORDINGS_DIR, f"person_{timestamp}_1.mp4")
    try:
        cmd = [
            "ffmpeg",
            "-y",
            "-reconnect", "1",
            "-reconnect_streamed", "1",
            "-reconnect_at_eof", "1",
            "-i", MJPEG_URL,
            "-movflags", "faststart",
            "-t", str(CLIP_DURATION),
            "-c:v", "libx264",
            "-preset", "ultrafast",
            "-crf", "28",
            "-r", "15",
            clip_path,
        ]

        result = subprocess.run(
            cmd,
            capture_output=True,
            timeout=RECORD_TIMEOUT,
        )
        _recording = False

        # Check stderr for useful info
        if result.returncode != 0:
            stderr = result.stderr.decode('utf-8', errors='replace')[:500]
            print(f"[motion-alert] ffmpeg exit {result.returncode}: {stderr}", flush=True)

        # Verify clip was created (allow partial if timeout hit but file exists)
        if os.path.exists(clip_path) and os.path.getsize(clip_path) > 1000:
            rotate_clips()
            return True
        else:
            print(f"[motion-alert] Clip failed: {clip_path} missing or empty ({os.path.getsize(clip_path) if os.path.exists(clip_path) else 0} bytes)", flush=True)
            return False
    except subprocess.TimeoutExpired:
        _recording = False
        # FFmpeg may have written a partial file before timing out
        if os.path.exists(clip_path) and os.path.getsize(clip_path) > 1000:
            rotate_clips()
            print(f"[motion-alert] ffmpeg timed out but wrote partial clip ({os.path.getsize(clip_path)} bytes)", flush=True)
            return True
        print(f"[motion-alert] ffmpeg timed out recording {clip_path}", flush=True)
        return False
    except FileNotFoundError:
        _recording = False
        print(f"[motion-alert] ffmpeg not found", flush=True)
        return False
    except Exception as e:
        _recording = False
        print(f"[motion-alert] Recording error: {e}", flush=True)
        return False
    finally:
        # Remove the signal file so detector resumes YOLO
        try:
            os.unlink("/tmp/hound-recording")
            print("[motion-alert] YOLO resumed", flush=True)
        except FileNotFoundError:
            pass


def poll_mode():
    """Continuous polling mode: wait for detection events from stdin."""
    ensure_dir()
    count = 0

    for line in sys.stdin:
        if _stop_signal:
            break
        line = line.strip()
        if line == "DETECT":
            if record_clip():
                count += 1
                print(f"[motion-alert] Clip #{count} recorded. Total clips: {get_clip_count()}", flush=True)
        elif line == "STOP":
            break

    print(f"[motion-alert] Poll mode ended. Total clips: {get_clip_count()}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--loop", action="store_true", help="Poll mode: read DETECT/STOP from stdin")
    args = parser.parse_args()

    if args.loop:
        poll_mode()
    else:
        # Standalone test mode: record one clip
        ensure_dir()
        success = record_clip()
        count = get_clip_count()
        print(f"[motion-alert] Record {'success' if success else 'failed'}. Total clips: {count}", flush=True)
        sys.exit(0 if success else 1)
