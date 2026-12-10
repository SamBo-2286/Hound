"use client"

import { useEffect, useState, useRef, useCallback } from "react"
import { useHudStateField } from "./hound-hud-state"
import { usePollBatch } from "../lib/poll-batch"

interface RecordingItem {
  filename: string
  date: string
  time: string
  size: number
  valid: boolean
}

function formatSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1048576) return `${(bytes / 1024).toFixed(0)} KB`
  return `${(bytes / 1048576).toFixed(1)} MB`
}

function parseFilename(name: string): { date: string; time: string } {
  const match = name.match(/person_(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})_\d/)
  if (match) {
    return {
      date: `${match[1]}-${match[2]}-${match[3]}`,
      time: `${match[4]}:${match[5]}:${match[6]}`,
    }
  }
  return { date: "--", time: "--" }
}

function PanelTitle({
  title,
  right,
  rightColor,
}: {
  title: string
  right?: string
  rightColor?: string
}) {
  return (
    <div
      style={{
        position: "absolute",
        left: "2.5%",
        right: "2.5%",
        top: "2.7%",
        height: "8.5%",
        borderBottom: `1px solid rgba(232,35,42,.25)`,
        color: "#e8232a",
        fontSize: "clamp(9px, 1.05cqw, 16px)",
        lineHeight: "1",
        letterSpacing: "0.3px",
        textShadow: `0 0 7px rgba(232,35,42,.22)`,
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
            fontSize: "0.85em",
            color: rightColor || "#e8232a",
          }}
        >
          {right}
        </span>
      )}
    </div>
  )
}

export function RecordingsPanel() {
  const RECORDING_FIELDS = ['displayPayload', 'setClip'] as const

  const { displayPayload, setClip } = useHudStateField(
    RECORDING_FIELDS,
    (s) => ({ displayPayload: s.displayPayload, setClip: s.setClip }),
  )
  const [recordings, setRecordings] = useState<RecordingItem[]>([])
  const [loading, setLoading] = useState(true)
  const deadRef = useRef(false)

  const fetchListFn = useCallback(async () => {
    try {
      const r = await fetch("/api/recordings/list", { cache: "no-store" })
      if (deadRef.current) return
      if (r.ok) {
        const data = await r.json()
        setRecordings(data)
      }
    } catch {
      // Network error — keep current list
    } finally {
      if (!deadRef.current) setLoading(false)
    }
  }, [])

  usePollBatch(60000, fetchListFn)

  useEffect(() => {
    fetchListFn()
    return () => {
      deadRef.current = true
    }
  }, [fetchListFn])

  const handleSelectClip = useCallback(
    (filename: string) => {
      setClip(filename)
    },
    [setClip],
  )

  const handleCloseClip = useCallback(() => {
    setClip(null)
  }, [setClip])

  // Video player view (clip selected)
  if (displayPayload) {
    return (
      <div style={{ position: "absolute", inset: "12% 4% 8%" }}>
        <video
          src={`/api/recordings/play/${encodeURIComponent(displayPayload)}`}
          controls
          autoPlay
          style={{
            width: "100%",
            height: "100%",
            objectFit: "contain",
            background: "#020607",
          }}
        />
        <button
          onClick={handleCloseClip}
          style={{
            position: "absolute",
            top: "0.5cqw",
            right: "0.5cqw",
            background: "rgba(232,35,42,0.8)",
            border: "none",
            color: "#f2ecc0",
            cursor: "pointer",
            fontSize: "clamp(8px, 0.8cqw, 12px)",
            padding: "0.3cqw 0.6cqw",
            zIndex: 10,
            fontFamily: "var(--font-vt323)",
          }}
        >
          ✕
        </button>
        <div
          style={{
            position: "absolute",
            bottom: "0.5cqw",
            left: "0.5cqw",
            fontSize: "clamp(7px, 0.65cqw, 10px)",
            color: "rgba(232,35,42,0.6)",
          }}
        >
          {displayPayload}
        </div>
      </div>
    )
  }

  // List view
  return (
    <div className="recording-list" style={{ position: "absolute", inset: "12% 4% 8%", overflow: "auto" }}>
      {loading ? (
        <div style={{ opacity: 0.3, fontSize: "clamp(8px, 0.75cqw, 12px)", padding: "1cqw" }}>
          LOADING RECORDINGS...
        </div>
      ) : recordings.length === 0 ? (
        <div style={{ opacity: 0.3, fontSize: "clamp(8px, 0.75cqw, 12px)", padding: "1cqw" }}>
          NO RECORDINGS
        </div>
      ) : (
        recordings.map((rec) => {
          const { date, time } = parseFilename(rec.filename)
          const displayName = rec.filename
            .replace("person_", "")
            .replace("_1.mp4", "")
            .replace(/(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})/, "$1-$2-$3 $4:$5:$6")
          return (
            <div
              key={rec.filename}
              className="recording-item"
              onClick={() => handleSelectClip(rec.filename)}
              style={{
                display: "flex",
                alignItems: "center",
                gap: "0.5cqw",
                padding: "0.4cqw 0",
                borderBottom: "1px solid rgba(232,35,42,0.15)",
                fontSize: "clamp(7px, 0.65cqw, 10px)",
                cursor: "pointer",
                opacity: 0.8,
              }}
            >
              <span style={{ color: "#e8232a", fontSize: "0.9em" }}>▶</span>
              <span
                style={{
                  flex: 1,
                  overflow: "hidden",
                  textOverflow: "ellipsis",
                  whiteSpace: "nowrap",
                }}
              >
                {displayName}
              </span>
              <span style={{ opacity: 0.5 }}>{date} {time}</span>
              <span style={{ opacity: 0.5, minWidth: "4cqw", textAlign: "right" }}>
                {formatSize(rec.size)}
              </span>
            </div>
          )
        })
      )}
    </div>
  )
}
