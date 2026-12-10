"use client"

import { useEffect, useRef, useCallback } from "react"
import { useHudStateField } from "./hound-hud-state"
import { usePollBatch } from "../lib/poll-batch"

const SERVICES = [
  { name: "HUD", port: 3000, key: "hud" },
  { name: "BRIDGE", port: 8092, key: "bridge" },
  { name: "WHISPER", port: 8090, key: "whisper" },
  { name: "TTS", port: 8091, key: "tts" },
  { name: "MJPEG", port: 8084, key: "mjpeg" },
  { name: "DETECTOR", port: 18765, key: "detector" },
]

const POLL_INTERVAL = 10_000

function PanelTitle({
  title,
  right,
  rightColor,
  isLight,
}: {
  title: string
  right?: string
  rightColor?: string
  isLight?: boolean
}) {
  return (
    <div
      style={{
        position: "absolute",
        left: "2.5%",
        right: "2.5%",
        top: "2.7%",
        height: "8.5%",
        borderBottom: isLight ? `1px solid var(--hound-red-a28)` : `1px solid rgba(232,35,42,.25)`,
        color: "var(--hound-red-500)",
        fontSize: "clamp(10px, 1.1cqw, 17px)",
        lineHeight: "1",
        letterSpacing: "0.3px",
        textShadow: `0 0 7px var(--hound-red-a22)`,
        zIndex: 5,
        display: "flex",
        alignItems: "center",
        justifyContent: "space-between",
      }}
    >
      <span>{title}</span>
      {right && (
        <span
          style={{
            float: "right",
            fontSize: "0.95em",
            color: rightColor || "#e8232a",
          }}
        >
          {right}
        </span>
      )}
    </div>
  )
}

export function ServiceHealth() {
  const SERVICE_FIELDS = ['services', 'setServices', 'addToast', 'theme'] as const

  const { services, setServices, addToast, theme } = useHudStateField(
    SERVICE_FIELDS,
    (s) => ({ services: s.services, setServices: s.setServices, addToast: s.addToast, theme: s.theme }),
  )
  const isLight = theme === "light"
  const deadRef = useRef(false)

  // Track previous service state for change detection
  const prevServices = useRef<Record<string, 'healthy' | 'unhealthy' | 'offline'>>({})

  const checkFn = useCallback(async () => {
    try {
      const r = await fetch("/api/services", { cache: "no-store" })
      if (deadRef.current) return
      if (!r.ok) throw new Error(`HTTP ${r.status}`)
      const data = await r.json()
      setServices(data)

      // Detect changes: find services that became unhealthy or offline
      const unhealthy: string[] = []
      const mjpegOffline: boolean = data['mjpeg'] === 'offline' || data['mjpeg'] === 'unhealthy'

      for (const svc of SERVICES) {
        const prev = prevServices.current[svc.key]
        const current = data[svc.key]
        if (prev !== current) {
          if (current === 'unhealthy' || current === 'offline') {
            unhealthy.push(svc.name)
          }
        }
      }

      if (unhealthy.length > 0) {
        // MJPEG offline = error toast; other unhealthy = warning toast
        if (mjpegOffline) {
          addToast("error", `CAMERA OFFLINE`)
        } else {
          addToast("warning", `UNHEALTHY: ${unhealthy.join(", ")}`)
        }
      }

      // Update previous state (only for services that were already tracked)
      for (const svc of SERVICES) {
        if (prevServices.current[svc.key] !== undefined) {
          prevServices.current[svc.key] = data[svc.key]
        }
      }
    } catch {
      if (deadRef.current) return
      const offline: Record<string, 'healthy' | 'unhealthy' | 'offline'> = {}
      SERVICES.forEach((svc) => {
        offline[svc.key] = "offline"
      })
      setServices(offline)

      // Detect change from previous state → toast for all-offline scenario
      const prev = prevServices.current
      const anyChange = SERVICES.some(
        (svc) => prev[svc.key] !== undefined && prev[svc.key] !== 'offline'
      )
      if (anyChange) {
        addToast("error", `ALL SERVICES OFFLINE`)
      }

      // Update previous state for all services on failure
      SERVICES.forEach((svc) => {
        prevServices.current[svc.key] = 'offline'
      })
    }
  }, [setServices, addToast])

  usePollBatch(10000, checkFn)

  useEffect(() => {
    checkFn()
    return () => {
      deadRef.current = true
    }
  }, [checkFn])

  /* Light: white=OK / orange=FAIL (approved 2026-11-26). Dark: exact legacy values. */
  const COLORS: Record<string, string> = isLight
    ? {
        healthy: "var(--hound-red-400)",   /* dot: white = healthy */
        unhealthy: "var(--hound-red-500)", /* dot: orange = bad */
        offline: "var(--hound-red-a35)",   /* dot: dim orange */
      }
    : {
        healthy: "#4ade4a",                /* legacy: green OK */
        unhealthy: "#e8232a",
        offline: "rgba(232,35,42,0.2)",
      }

  const LABEL_COLORS: Record<string, string> = isLight
    ? {
        healthy: "var(--hound-red-500)",   /* OK = orange */
        unhealthy: "var(--hound-red-400)", /* FAIL = white */
        offline: "var(--hound-red-300)",   /* -- = darker white */
      }
    : {
        healthy: "#4ade4a",                /* legacy: green OK */
        unhealthy: "#e8232a",
        offline: "rgba(232,35,42,0.2)",
      }

  const LABELS: Record<string, string> = {
    healthy: "OK",
    unhealthy: "FAIL",
    offline: "--",
  }

  const renderDot = (status: string) => {
    return (
      <div style={{ display: "flex", alignItems: "center", gap: "0.8cqw" }}>
        <div
          style={{
            width: "clamp(9px, 0.75cqw, 15px)",
            height: "clamp(9px, 0.75cqw, 15px)",
            borderRadius: "50%",
            background: COLORS[status] || COLORS.offline,
            boxShadow:
              status === "healthy"
                ? isLight ? "0 0 8px rgba(240,233,228,0.53)" : "0 0 8px rgba(74,222,74,0.53)"
                : status === "unhealthy"
                ? isLight ? "0 0 8px var(--hound-red-a55)" : "0 0 8px rgba(232,35,42,0.53)"
                : "none",
          }}
        />
        <span
          style={{
            color: LABEL_COLORS[status] || LABEL_COLORS.offline,
            fontSize: "0.95em",
            fontFamily: "var(--font-vt323)",
          }}
        >
          {LABELS[status] || "--"}
        </span>
      </div>
    )
  }

  return (
    <div className="panel" style={{ padding: "7.5% 4% 3%" }}>
      <PanelTitle title="BODY SERVICES" isLight={isLight} />
      {SERVICES.map((svc) => {
        const status = services?.[svc.key] || "offline"
        return (
          <div
            key={svc.name}
            style={{
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
              height: "15%",
              fontSize: "clamp(11px, 1.1cqw, 16px)",
            }}
          >
            <span
              style={{
                color: isLight ? "var(--hound-red-400)" : "#e8232a",
                textShadow: isLight ? "0 0 6px rgba(240,233,228,0.22)" : "0 0 6px rgba(232,35,42,0.33)",
                fontFamily: "var(--font-dot-gothic)",
              }}
            >
              {svc.name}
            </span>
            {renderDot(status)}
          </div>
        )
      })}
    </div>
  )
}
