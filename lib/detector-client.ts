/**
 * Detector Client — browser-side face detection control
 *
 * The body's detector-server.py (systemd user service `detector.service`)
 * runs YOLOv8n on the camera feed at 1 Hz ONLY while it has received a
 * "start" command; it is fully idle otherwise. Results are written to
 * /tmp/hound-detection.json, polled by the voice bridge, and broadcast to
 * HUD clients as { type: "faceDetected", status, label, confidence, match }.
 *
 * This hook only exposes the latest detection result (for the lock-screen label).
 * It never starts/stops the detector and never unlocks: hound-hud.tsx derives the
 * detectorCommand from lockState (lib/lock-fsm.ts) and turns a match into an event.
 *
 * Design: the WS message arrives at hound-hud.tsx (which owns the socket)
 * and is dispatched as the "hound-detection-event" CustomEvent; this hook
 * listens for that event.
 */

import { useState, useEffect } from "react"

interface DetectionResult {
  status: string
  confidence: number
  label?: string
  match?: boolean
}

interface DetectorClientHooks {
  detection: DetectionResult
}

const NO_DETECTION: DetectionResult = { status: "no_detection", confidence: 0 }

export function useDetector(): DetectorClientHooks {
  const [detection, setDetection] = useState<DetectionResult>(NO_DETECTION)

  // Listen for faceDetected events relayed from the bridge WS handler (label only).
  // The lock state machine (hound-hud.tsx) decides what a match means; this hook
  // never unlocks anything and never starts or stops the detector.
  useEffect(() => {
    const handler = (evt: Event) => {
      const msg = (evt as CustomEvent).detail as Record<string, unknown> | undefined
      if (!msg || msg.type !== "faceDetected") return
      setDetection({
        status: (msg.status as string) ?? "no_detection",
        confidence: (msg.confidence as number) ?? 0,
        label: msg.label as string | undefined,
        match: msg.match === true,
      })
    }
    window.addEventListener("hound-detection-event", handler as EventListener)
    return () => window.removeEventListener("hound-detection-event", handler as EventListener)
  }, [])

  return { detection }
}
