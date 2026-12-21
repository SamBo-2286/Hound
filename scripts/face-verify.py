#!/opt/ollie-body/hound-wake-venv/bin/python3
"""
Face verification utility for HOUND lock screen and motion alerts.
Takes a snapshot from MJPEG stream and compares to stored reference encodings.

Usage:
  # Compare a live MJPEG snapshot against enrolled references:
  python3 face-verify.py --snapshot-url http://localhost:8084/ --encodings /home/ollie/.hound/face_refs/

  # Compare a saved JPEG image against enrolled references:
  python3 face-verify.py --image /path/to/photo.jpg --encodings /home/ollie/.hound/face_refs/

  # Compare a saved JPEG against a single reference image (legacy):
  python3 face-verify.py --image /path/to/photo.jpg --reference /home/ollie/.hound/face_ref.jpg

Returns:
  0 if match (writes /tmp/face-match.json with match=true, identity="owner")
  1 if no match (writes /tmp/face-match.json with match=false, identity="other"/"none")
  2 if error (no face found, missing files, etc.)
"""
import sys
import json
import os
import argparse

try:
    import face_recognition
except ImportError:
    print("face-recognition not installed", file=sys.stderr)
    sys.exit(2)

try:
    import cv2
    import numpy as np
except ImportError:
    print("cv2 or numpy not installed", file=sys.stderr)
    sys.exit(2)

SOI = b'\xff\xd8'
EOI = b'\xff\xd9'
BUF_SIZE = 4096
MAX_BUF = 5 * 1024 * 1024  # 5MB cap
FACE_MATCH_THRESHOLD = 0.6  # Same as original


def grab_frame_from_mjpeg(url, timeout=5):
    """Grab a single complete JPEG frame from a persistent MJPEG stream."""
    import urllib.request
    req = urllib.request.Request(url, headers={'Connection': 'close'})
    try:
        response = urllib.request.urlopen(req, timeout=timeout)
    except Exception as e:
        print(f"Failed to open stream: {e}", file=sys.stderr)
        return None

    try:
        response.fp._sock.settimeout(timeout)
    except AttributeError:
        pass

    buf = b''
    while len(buf) < MAX_BUF:
        try:
            chunk = response.read(BUF_SIZE)
        except Exception:
            print("Read timeout, reconnecting...", file=sys.stderr)
            response.close()
            try:
                response = urllib.request.urlopen(req, timeout=timeout)
                try:
                    response.fp._sock.settimeout(timeout)
                except AttributeError:
                    pass
                buf = b''
                continue
            except Exception:
                print("Failed to reconnect", file=sys.stderr)
                return None
        if not chunk:
            break
        buf += chunk

        start = buf.find(SOI)
        if start < 0:
            continue
        end = buf.find(EOI, start)
        if end >= start + 2:
            jpeg_data = buf[start:end + 2]
            frame = cv2.imdecode(np.frombuffer(jpeg_data, np.uint8), cv2.IMREAD_COLOR)
            if frame is not None:
                response.close()
                return frame
            else:
                buf = buf[end + 2:]

    response.close()
    return None


def load_encodings(encodings_dir):
    """Load pre-computed face encodings from .npy files. Returns list of (name, encoding)."""
    encs = []
    for fname in sorted(os.listdir(encodings_dir)):
        if fname.endswith('.npy'):
            full_path = os.path.join(encodings_dir, fname)
            encoding = np.load(full_path)
            name = fname.replace('.npy', '')
            encs.append((name, encoding))
    return encs


def load_reference_image(ref_path):
    """Load a single reference image and return its encoding."""
    img = face_recognition.load_image_file(ref_path)
    encs = face_recognition.face_encodings(img)
    if not encs:
        raise ValueError(f"No face found in reference image: {ref_path}")
    return encs[0]


def verify_against_encodings(snapshot_enc, ref_encodings):
    """
    Compare snapshot encoding against a list of reference encodings.
    Returns (match, identity_name, best_distance).
    """
    best_name = None
    best_dist = None
    for name, ref_enc in ref_encodings:
        dist = face_recognition.face_distance([ref_enc], snapshot_enc)[0]
        if best_dist is None or dist < best_dist:
            best_dist = dist
            best_name = name
    if best_dist is None:
        return False, "none", 999
    return best_dist < FACE_MATCH_THRESHOLD, best_name, float(best_dist)


def verify(snapshot_url=None, image_path=None, reference_path=None, encodings_dir=None):
    """
    Grab snapshot and compare to reference face.

    Args:
        snapshot_url: MJPEG stream URL (use with --encodings)
        image_path: Path to a saved JPEG image
        reference_path: Path to a single reference image (legacy mode)
        encodings_dir: Directory with pre-computed .npy encoding files

    Returns: (match: bool, identity: str, distance: float, reason: str)
    """
    if encodings_dir:
        # New mode: compare against pre-encoded references
        if snapshot_url:
            frame = grab_frame_from_mjpeg(snapshot_url)
            if frame is None:
                return False, "none", 0.0, "No frame from MJPEG stream"
        elif image_path:
            frame = cv2.imread(image_path)
            if frame is None:
                return False, "none", 0.0, f"Failed to load image: {image_path}"
        else:
            return False, "none", 0.0, "Must provide --snapshot-url or --image"

        snapshot_enc = face_recognition.face_encodings(frame)
        if not snapshot_enc:
            return False, "none", 0.0, "No face found in snapshot"
        snapshot_enc = snapshot_enc[0]

        ref_encodings = load_encodings(encodings_dir)
        if not ref_encodings:
            return False, "none", 0.0, "No encoding files found"

        match, identity, dist = verify_against_encodings(snapshot_enc, ref_encodings)
        reason = f"Match with {identity}" if match else f"No match (distance: {dist:.3f}, threshold: {FACE_MATCH_THRESHOLD})"
        return match, identity if match else ("owner" if dist < 0.8 else "other"), dist, reason

    elif reference_path:
        # Legacy mode: compare against a single reference image
        if snapshot_url:
            frame = grab_frame_from_mjpeg(snapshot_url)
            if frame is None:
                return False, "none", 0.0, "No frame from MJPEG stream"
        elif image_path:
            frame = cv2.imread(image_path)
            if frame is None:
                return False, "none", 0.0, f"Failed to load image: {image_path}"
        else:
            return False, "none", 0.0, "Must provide --snapshot-url or --image"

        try:
            ref_enc = load_reference_image(reference_path)
        except Exception as e:
            return False, "none", 0.0, f"Failed to load reference: {e}"

        snap_encs = face_recognition.face_encodings(frame)
        if not snap_encs:
            return False, "none", 0.0, "No face found in snapshot"
        snap_enc = snap_encs[0]

        result = face_recognition.compare_faces([ref_enc], snap_enc, tolerance=FACE_MATCH_THRESHOLD)
        distance = face_recognition.face_distance([ref_enc], snap_enc)[0]
        match = bool(result[0])
        reason = "Match" if match else f"No match (distance: {distance:.3f})"
        return match, "owner" if match else "other", float(distance), reason

    return False, "none", 0.0, "Must provide --encodings or --reference"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Verify face in snapshot against reference(s).'
    )
    parser.add_argument('--snapshot-url', default='http://localhost:8084/')
    parser.add_argument('--image', help='Path to a saved JPEG image')
    parser.add_argument('--reference', help='Path to a single reference image (legacy)')
    parser.add_argument('--encodings', help='Directory with pre-computed .npy encoding files')
    args = parser.parse_args()

    match, identity, dist, reason = verify(
        snapshot_url=args.snapshot_url,
        image_path=args.image,
        reference_path=args.reference,
        encodings_dir=args.encodings
    )

    result = {
        "match": match,
        "identity": identity,
        "distance": round(dist, 4),
        "reason": reason
    }
    with open('/tmp/face-match.json', 'w') as f:
        json.dump(result, f)

    print(f"Result: {json.dumps(result)}")
    sys.exit(0 if match else 1)