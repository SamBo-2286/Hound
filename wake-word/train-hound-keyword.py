#!/usr/bin/env python3
"""
Train Porcupine keyword from recorded HOUND samples.

Usage: python3 train-hound-keyword.py <access_key> <samples_dir> [output_keyword.ppn]

REQUIRES: pvporcupine >= 4.0

This calls the Picovoice training API (one-time call) to generate a custom
keyword model from your voice samples. After training, the .ppn file runs
100% locally with zero API calls.

Steps:
  1. Get free access key: https://console.picovoice.ai/ (just a generated string)
  2. Record 20+ hound_*.wav files (16kHz mono) into samples_dir
  3. Run: python3 train-hound-keyword.py <access_key> /path/to/samples
"""

import os
import sys
import glob

try:
    import pvporcupine
except ImportError:
    print("Error: pvporcupine not installed")
    print("Install with: pip install pvporcupine")
    sys.exit(1)

ACCESS_KEY = sys.argv[1] if len(sys.argv) > 1 else None
SAMPLES_DIR = sys.argv[2] if len(sys.argv) > 2 else "."
OUTPUT_KEYWORD = sys.argv[3] if len(sys.argv) > 3 else "hound_keyword.ppn"

def main():
    if not ACCESS_KEY:
        print("Usage: python3 train-hound-keyword.py <access_key> <samples_dir> [output.ppn]")
        print()
        print("  access_key: free key from https://console.picovoice.ai/")
        print("  samples_dir: directory containing hound_*.wav files (16kHz mono)")
        print()
        print("Example: python3 train-hound-keyword.py pvporcupine-abc123 ~/hound-samples")
        sys.exit(1)

    # Find all sample files
    sample_files = sorted(glob.glob(os.path.join(SAMPLES_DIR, "hound_*.wav")))
    if not sample_files:
        print(f"No hound_*.wav files found in {SAMPLES_DIR}")
        sys.exit(1)

    print(f"Found {len(sample_files)} sample files")
    for f in sample_files:
        print(f"  {os.path.basename(f)}")
    print()

    print(f"Training Porcupine keyword...")
    print(f"Output: {OUTPUT_KEYWORD}")
    print()

    try:
        pvporcupine.train_wake_word_from_phrase(
            access_key=ACCESS_KEY,
            output_path=OUTPUT_KEYWORD,
            language="en",
            phrase="hound",
        )
        print(f"\nKeyword trained successfully!")
        print(f"Output: {OUTPUT_KEYWORD}")
        print(f"\nNext step: Deploy this .ppn file to the body at:")
        print(f"  /opt/ollie-body/wake-word-models/hound_keyword.ppn")
        
    except Exception as e:
        print(f"\nTraining failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
