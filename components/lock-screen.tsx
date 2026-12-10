"use client"

/**
 * HOUND Lock Screen — overlay after 120s idle.
 * Pure display: what shows (scan spinner, password field) comes from props that
 * hound-hud.tsx derives from lib/lock-fsm.ts. Only a correct password calls onUnlocked.
 *
 * Layout: one centered block — identity row (dog left of HOUND wordmark) directly
 * above the center slot (clock / scanner / password) — with a status line pinned
 * near the bottom. The row's width stays within the clock's width.
 */

import { useEffect, useState, useRef, useCallback } from "react"
import { useHudState } from "./hound-hud-state"
import { useDetector } from "../lib/detector-client"
import { usePollBatch } from "../lib/poll-batch"

const IDLE_TIMEOUT_MS = 120_000 // 120 seconds

interface Props {
  isLocked: boolean
  onUnlocked: () => void
  faceScan?: boolean
  showPassword?: boolean
  theme: 'dark' | 'light'
}

export function LockScreen({ isLocked, onUnlocked, faceScan, showPassword, theme }: Props) {
  const passwordRef = useRef("")
  const [time, setTime] = useState("")
  const [error, setError] = useState("")
  const [detectionLabel, setDetectionLabel] = useState<string | null>(null)
  const inputRef = useRef<HTMLInputElement>(null)

  // Motion-rec indicator state
  const s = useHudState()

  // Latest detection result, for the label only. Starting/stopping the detector and
  // deciding what a face match means are done in hound-hud.tsx via lib/lock-fsm.ts.
  const { detection } = useDetector()

  // Update detection label for display
  useEffect(() => {
    if (detection.status === "face_found" || detection.status === "pet_found" || detection.status === "unknown_face") {
      setDetectionLabel(detection.label || detection.status)
    } else {
      setDetectionLabel(null)
    }
  }, [detection])

  // Clock — update every second
  const clockFn = useCallback(() => {
    const now = new Date()
    setTime(now.toLocaleTimeString("en-US", { hour: "2-digit", minute: "2-digit" }))
  }, [])

  usePollBatch(1000, clockFn)

  useEffect(() => {
    // Fire once immediately
    clockFn()
  }, [clockFn])

  // Focus password input when the password field appears
  useEffect(() => {
    if (isLocked && showPassword && inputRef.current) {
      inputRef.current.focus()
    }
  }, [isLocked, showPassword])

  // Handle password submission
  const handleSubmit = useCallback(async (e: React.FormEvent) => {
    e.preventDefault()
    setError("")
    const hash = await sha256(passwordRef.current)

    try {
      // Check if hash is stored on server
      const checkR = await fetch("/api/password")
      if (!checkR.ok) throw new Error("API error")
      const check = await checkR.json()

      if (!check.hasPassword) {
        // First time: set the password hash
        const setR = await fetch("/api/password", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ type: "set", hash }),
        })
        const setResult = await setR.json()
        if (setResult.ok) {
          onUnlocked()
        } else {
          setError("SETUP FAILED")
        }
        return
      }

      // Existing user: verify against server-stored hash
      const verifyR = await fetch("/api/password", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ type: "verify", hash }),
      })
      const verifyResult = await verifyR.json()

      if (verifyResult.ok) {
        onUnlocked()
      } else {
        setError("INCORRECT PASSWORD")
        passwordRef.current = ""
      }
    } catch {
      setError("SYSTEM ERROR")
    }
  }, [onUnlocked])

  if (!isLocked) return null

  return (
    <div
      className="fixed inset-0 z-50 flex flex-col items-center"
      style={{ background: "rgba(0,2,3,0.97)", paddingBottom: "8vh" }}
    >
      {/* CENTER BLOCK — identity row directly above the center slot, centered as a unit */}
    {/* REC ring + inner dot — top-right, visible only when feature is ON */}
    {s.motionAlertPreference && (
      <div
        className="motion-rec-indicator"
        style={{
          position: "absolute",
          top: "3vh",
          right: "3vw",
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
          pointerEvents: "none",
        }}
      >
        <div
          className="motion-rec-ring"
          style={{
            width: "24px",
            height: "24px",
            borderRadius: "50%",
            border: "2px solid",
            borderColor: s.motionAlertActive
              ? "var(--hound-red-500)"
              : "var(--hound-red-a42)",
            background: "transparent",
          }}
        />
        <div
          className="motion-rec-dot"
          style={{
            position: "absolute",
            width: "8px",
            height: "8px",
            borderRadius: "50%",
            background: s.motionAlertActive
              ? "var(--hound-red-500)"
              : "var(--hound-red-a42)",
            ...(s.motionAlertActive ? { animation: "pulse 2s ease-in-out infinite" } : {}),
          }}
        />
      </div>
    )}

      <div className="flex flex-1 flex-col items-center justify-center">
        {/* IDENTITY: dog (true 215:262 proportion) to the left of the HOUND wordmark;
            the whole row fits within the clock's width (205px box / 197px ink) */}
        <div className="flex items-end justify-center" style={{ gap: "14px" }}>
          <img
            src="/images/hound-dog-clip.png"
            alt="HOUND"
            style={{ imageRendering: "pixelated", height: "48px", width: "auto", aspectRatio: "215 / 262", marginBottom: "2px" }}
          />
          <div className="relative" style={{ fontSize: "34px" }}>
            <span
              className="font-[family-name:var(--font-archivo-black)] tracking-[0.04em]"
              style={{
                color: "var(--hound-cream-400)",
                textShadow: `0 0 20px var(--hound-cream-a66)`,
                lineHeight: "0.82",
                display: "block",
                whiteSpace: "nowrap",
              }}
            >
              HOUND
            </span>
            <sup
              className="font-[family-name:var(--font-vt323)] leading-none"
              style={{
                fontSize: "0.26em",
                color: "var(--hound-cream-400)",
                position: "absolute",
                top: "1em",
                right: "-1em",
                letterSpacing: "0.04em",
              }}
            >
              oo
            </sup>
          </div>
        </div>

        {/* CENTER SLOT: exactly one of clock (idle) / scanner (scanning) / password (pass),
            directly below the identity row (ink gap ≈ the original 22px) */}
        <div className="flex flex-col items-center justify-center" style={{ marginTop: "8px" }}>
        {faceScan ? (
          <div
            className="flex flex-col items-center gap-2"
            style={{
              paddingTop: "14px",
              fontSize: "clamp(8px, 0.7cqw, 11px)",
              color: "var(--hound-orange-400)",
              fontFamily: "var(--font-vt323)",
            }}
          >
            <div style={{
              width: "24px",
              height: "24px",
              borderRadius: "50%",
              border: `2px solid var(--hound-orange-400)`,
              borderTopColor: "transparent",
              animation: "spin 1s linear infinite",
            }} />
            <span>SCANNING...</span>
          </div>
        ) : showPassword ? (
          <form onSubmit={handleSubmit} className="w-full max-w-xs px-8">
            <div className="mb-4 text-center text-[0.85rem] uppercase tracking-wider" style={{ color: theme === "light" ? "var(--hound-red-400)" : "rgba(232,35,42,0.7)" }}>
              ENTER PASSWORD TO UNLOCK
            </div>
            <input
              ref={inputRef}
              type="password"
              value={passwordRef.current}
              onChange={(e) => { passwordRef.current = e.target.value }}
              className="w-full text-center outline-none"
              style={{
                background: "rgba(3,8,9,0.8)",
                border: `1px solid var(--hound-red-a42)`,
                borderRadius: "3px",
                color: "var(--hound-red-300)",
                fontSize: "clamp(12px, 1.5cqw, 20px)",
                padding: "8px 12px",
                letterSpacing: "0.2em",
              }}
              placeholder="••••••••"
              autoComplete="off"
              autoFocus
            />
            <div className="mt-4 flex justify-center">
              <button
                type="submit"
                className="w-full"
                style={{
                  background: "var(--hound-red-a12)",
                  border: `1px solid var(--hound-red-a42)`,
                  borderRadius: "3px",
                  color: "var(--hound-red-500)",
                  fontSize: "clamp(10px, 1.2cqw, 16px)",
                  padding: "8px 16px",
                  letterSpacing: "0.15em",
                  cursor: "pointer",
                }}
                onMouseEnter={(e) => (e.currentTarget.style.background = "var(--hound-red-a22)")}
                onMouseLeave={(e) => (e.currentTarget.style.background = "var(--hound-red-a12)")}
              >
                UNLOCK
              </button>
            </div>
            {error && (
              <div className="mt-3 text-center" style={{ color: "var(--hound-red-500)", fontSize: "0.75rem" }}>
                {error}
              </div>
            )}
          </form>
        ) : (
          <>
            <div
              className="font-[family-name:var(--font-vt323)]"
              style={{
                fontSize: "clamp(28px, 6cqw, 64px)",
                lineHeight: "1",
                color: "var(--hound-red-500)",
                textShadow: `0 0 24px var(--hound-red-a80)`,
              }}
            >
              {time}
            </div>
            <div
              className="mt-3 text-center text-[0.85rem] uppercase tracking-wider"
              style={{ color: theme === "light" ? "var(--hound-red-400)" : "rgba(232,35,42,0.7)" }}
            >
              AWAITING INPUT
            </div>
          </>
        )}
        </div>
      </div>

      {/* STATUS: pinned near the bottom */}
      <div
        className="text-center text-[0.65rem] uppercase tracking-widest"
        style={{ color: theme === "light" ? "var(--hound-red-300)" : "rgba(216,75,75,0.35)" }}
      >
        HOUND SYSTEM LOCKED
        <br />
        STANDBY
      </div>

      {/* Animations */}
      <style>{`
        @keyframes spin {
          to { transform: rotate(360deg); }
        }
      `}</style>
    </div>
  )
}

/**
 * Simple SHA-256 hash function using Web Crypto API
 */
async function sha256(message: string): Promise<string> {
  const encoder = new TextEncoder()
  const data = encoder.encode(message)
  return crypto.subtle.digest("SHA-256", data).then((hash) => {
    return Array.from(new Uint8Array(hash))
      .map((b) => b.toString(16).padStart(2, "0"))
      .join("")
  })
}
