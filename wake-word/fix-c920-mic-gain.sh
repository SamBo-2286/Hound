#!/usr/bin/env bash
# Fix C920 mic gain — PulseAudio base volume was 15%/-50dB (effectively muted)
# Set to +20dB so TV-distance speech is detectable
pactl set-source-volume alsa_input.usb-046d_HD_Pro_Webcam_C920_487FFE6F-02.analog-stereo +20dB
