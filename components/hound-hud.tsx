"use client";

/**
 * HOUND HUD — Main full-bleed layout
 * 3×3 grid + footer, full-bleed viewport with cqw/cqh units.
 * Replaces the placeholder in hound-screen.tsx.
 *
 * FIX (2026-09-19): Changed gridTemplateRows from percentage tracks
 * ("36.4% 18.2% 39.4%") to fr tracks ("36.4fr 18.2fr 39.4fr"). The old
 * percentage tracks collapsed because percentage grid tracks resolve
 * against the container's base height (auto/0 when parent is flex-1),
 * causing all rows to shrink-wrap and stack at the top. fr tracks always
 * resolve against the real container height, so panels now fill the
 * entire screen correctly.
 */

import { useEffect, useRef, useLayoutEffect, useState, useCallback, memo } from "react"
import { useHudState, useHudStateField, getBridgeWs, type DisplayMode } from "./hound-hud-state"
import { usePollBatch } from "../lib/poll-batch"
import { HoundAvatar } from "./hound-avatar"
import { VaultGraph } from "./vault-graph"
import { LockScreen } from "./lock-screen"
import { step, effectsFor, isLockedState, type LockState, type LockEvent } from "../lib/lock-fsm"
import { ToastSystem } from "./toast-system"
import { type ToastType } from "../lib/toast-manager"
import { ServiceHealth } from "./service-health"
import { RecordingsPanel } from "./recordings-panel"
import { handleVoiceCommand, type VoiceCommandType } from "../lib/voice-commands"

const IDLE_TIMEOUT_MS = 120_000 // 120 seconds
const SCAN_TIMEOUT_MS = 10_000     // SCANNING -> WAITING if no face match
const PASSWORD_IDLE_MS = 30_000    // PASSWORD -> WAITING if nobody types
const WS_RECONNECT_BASE = 1000  // ms
const WS_RECONNECT_MAX = 30000  // ms
const WS_RECONNECT_MAX_ATTEMPTS = 20

const DEPLOY_MARKER = "lock-fsm-wired"

export function HudFullBleed() {
  const s = useHudState()
  const frameRef = useRef(1)
  const [frame, setFrame] = useState(1)
  // ONE lock variable decides everything (lib/lock-fsm.ts). Never set it directly: call dispatchLock().
  const [lockState, setLockState] = useState<LockState>("UNLOCKED")
  const lockStateRef = useRef<LockState>("UNLOCKED")  // sync copy for the WS closure
  const faceEnabledRef = useRef(s.faceUnlockEnabled)
  faceEnabledRef.current = s.faceUnlockEnabled
  const [bridgeGen, setBridgeGen] = useState(0)       // +1 on every bridge (re)connect
  const isLocked = isLockedState(lockState)
  const [wsDisconnected, setWsDisconnected] = useState(false)
  const lastActivityRef = useRef(Date.now())
  const previousLockStateRef = useRef<LockState>("UNLOCKED")  // track prev state for motion alert guard
  const motionBaselineRef = useRef<number | null>(null)  // clips on disk when the current lock period began (null = no period in flight)

  // The ONLY place lockState changes. Events that do not apply in the current state are ignored by step().
  const dispatchLock = useCallback((event: LockEvent) => {
    const prev = lockStateRef.current
    const next = step(prev, event, faceEnabledRef.current)
    if (next === prev) return
    previousLockStateRef.current = prev  // track transition source for motion alert guard
    lockStateRef.current = next
    setLockState(next)
    // Motion toast baseline: a lock period begins UNLOCKED -> WAITING. Snapshot clips on disk.
    if (prev === "UNLOCKED" && next === "WAITING") {
      motionBaselineRef.current = s.motionAlertCount
    }
    // Unlock toast: fire once when transitioning from PASSWORD -> UNLOCKED
    if (prev === "PASSWORD" && next === "UNLOCKED") {
      s.addToast("success", "UNLOCKED")
      // Motion toast: clips recorded during the lock period are ready to review.
      const baseline = motionBaselineRef.current
      const count = s.motionAlertCount
      if (baseline !== null && count > baseline && !s.motionAlertDismissed) {
        s.addToast("warning", `MOTION RECORDED — ${count - baseline} CLIP(S) READY`)
      }
      motionBaselineRef.current = null
    }
    s.setIsLocked(isLockedState(next))
    if (prev === "UNLOCKED") s.setCameraOn(false)
    if (next === "UNLOCKED") {
      s.setCameraOn(true)
      // Reset the idle clock, or the next 2 s tick would re-lock instantly.
      lastActivityRef.current = Date.now()
      s.setIdleMs(0)
    }
    s.appendMessage("system", `LOCK ${prev} -> ${next} [${DEPLOY_MARKER}]`)
  }, [s])

  // Password accepted by the lock screen. Only counts while lockState is PASSWORD.
  const handleUnlock = useCallback(() => dispatchLock("PASSWORD_OK"), [dispatchLock])

  // Idle timeout tracking — moved here so it always runs (not gated by lock state)
  const resetIdle = useCallback(() => {
    lastActivityRef.current = Date.now()
    s.setIdleMs(0)
  }, [s])

  const checkIdle = useCallback(() => {
    const idle = Date.now() - lastActivityRef.current
    s.setIdleMs(idle)

    if (idle >= IDLE_TIMEOUT_MS) {
      dispatchLock("IDLE_TIMEOUT")  // ignored unless UNLOCKED
    }
  }, [s, dispatchLock])

  usePollBatch(2000, checkIdle)

  useEffect(() => {
    window.addEventListener("mousemove", resetIdle)
    window.addEventListener("keydown", resetIdle)
    window.addEventListener("click", resetIdle)
    window.addEventListener("touchstart", resetIdle)

    checkIdle()
    return () => {
      window.removeEventListener("mousemove", resetIdle)
      window.removeEventListener("keydown", resetIdle)
      window.removeEventListener("click", resetIdle)
      window.removeEventListener("touchstart", resetIdle)
    }
  }, [resetIdle, checkIdle])

  // Frame counter: increments during thinking/speaking, resets to 1
  const tickFrame = useCallback(() => {
    const st = s.avatarState
    if (st === "thinking" || st === "speaking" || st === "talking") {
      frameRef.current = (frameRef.current % 4) + 1
    } else {
      frameRef.current = 1
    }
    setFrame(frameRef.current)
  }, [s.avatarState])

  usePollBatch(1000, tickFrame)

  useEffect(() => {
    tickFrame()
  }, [tickFrame])

  // WebSocket connection to voice bridge for wake word and speech events
  const bridgeRef = useRef<WebSocket | null>(null)
  const attemptRef = useRef(0)
  const reconnectTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null)

  const attemptReconnect = useCallback(() => {
    const wsUrl = `ws://${window.location.hostname}:8092`
    const ws = new WebSocket(wsUrl)
    bridgeRef.current = ws
    s.setBridgeWs(ws)

    ws.onopen = () => {
      if (attemptRef.current > 0) {
        s.addToast("warning", "VOICE BRIDGE RECONNECTED")
      }
      attemptRef.current = 0
      setWsDisconnected(false)
      if (reconnectTimerRef.current) {
        clearTimeout(reconnectTimerRef.current)
        reconnectTimerRef.current = null
      }
      ws.send(JSON.stringify({ type: "registerHud" }))
      s.appendMessage("system", "VOICE BRIDGE CONNECTED")
      setBridgeGen((g) => g + 1)  // re-sends the lock-derived controls (level-triggered effect below)
    }

    ws.onclose = () => {
      s.appendMessage("system", "VOICE BRIDGE DISCONNECTED")
      setWsDisconnected(true)
      scheduleReconnect()
    }

    ws.onmessage = (evt) => {
      try {
        const msg = JSON.parse(evt.data)
        if (msg.type === "wakeWord") {
          const conf = (msg.score as number) ?? (msg.confidence as number) ?? 0
          const pct = (conf * 100).toFixed(0)
          // A wake word only counts while WAITING. Silently ignore in every other state.
          if (lockStateRef.current !== "WAITING") {
            return
          }
          s.appendMessage("system", `WAKE WORD DETECTED (confidence: ${pct}%)`)
          dispatchLock("WAKE_WORD")
        } else if (msg.type === "speechActive") {
          s.setWaveState(msg.active ? "speaking" : "idle")
        } else if (msg.type === "avatar") {
          s.setAvatarState(msg.state)
        } else if (msg.type === "chat_reply") {
          s.tryAppendMessage("model", msg.data)
        } else if (msg.type === "tts_audio") {
          // Bridge synthesized a voice reply: base64 WAV -> blob -> play.
          // Avatar state "speaking" is the engine's talking animation.
          try {
            s.setAvatarState("speaking")
            const bytes = atob(msg.data ?? msg.audio)
            const arr = new Uint8Array(bytes.length)
            for (let i = 0; i < bytes.length; i++) arr[i] = bytes.charCodeAt(i)
            const url = URL.createObjectURL(new Blob([arr], { type: "audio/wav" }))
            const audio = new Audio(url)
            audio.onended = () => {
              s.setAvatarState("idle")
              URL.revokeObjectURL(url)
            }
            audio.onerror = () => {
              s.appendMessage("system", "TTS PLAYBACK FAILED (audio blocked?)")
              s.setAvatarState("idle")
              URL.revokeObjectURL(url)
            }
            void audio.play()
          } catch (e) {
            s.appendMessage("system", "TTS PLAYBACK ERROR")
            s.setAvatarState("idle")
          }
        } else if (msg.type === "faceDetected") {
          // Body detector result: feed the lock screen label, and tell the lock state machine.
          window.dispatchEvent(new CustomEvent("hound-detection-event", { detail: msg }))
          if (msg.match === true) dispatchLock("FACE_MATCH")  // ignored unless SCANNING
        } else if (msg.type === "faceMatch") {
          if (msg.match === true) dispatchLock("FACE_MATCH")
        } else if (msg.type === "unlocked") {
          // A bridge "unlocked" message must NOT unlock. Only a correct password does.
          s.appendMessage("system", "BRIDGE 'unlocked' MESSAGE IGNORED")
        } else if (msg.type === "cameraActive") {
          s.setCameraActive(msg.active)
        } else if (msg.type === "cameraFrame") {
          // Frame URL stored if HUD wants to display it
          console.log("[hud] camera frame received", msg.data)
        } else if (msg.type === "motionAlertState") {
          // Motion alert toggle state change
          s.setMotionAlertActive(msg.active as boolean)
        } else if (msg.type === "motionAlertCount") {
          // New clip recorded — update count
          s.setMotionAlertCount(msg.count as number)
          // Dismiss any existing banner when a new clip is recorded
          s.setMotionAlertDismissed(false)
          // Lazy baseline: first count seen while locked (page load / WS (re)connect mid-lock).
          if (motionBaselineRef.current === null && isLockedState(lockStateRef.current)) {
            motionBaselineRef.current = msg.count as number
          }
        } else if (msg.type === "toast") {
          const level = msg.data?.level ?? "info"
          const message = msg.data?.message ?? msg.data ?? ""
          s.addToast(level as ToastType, message)
        } else if (msg.type === "sentiment") {
          s.setSentiment(msg.data as "positive" | "neutral" | "uncertain" | "negative")
        } else if (msg.type === "voiceCommand") {
          const cmd = msg.data?.command as VoiceCommandType | undefined
          if (cmd) {
            handleVoiceCommand(cmd, s, dispatchLock)
          }
        }
      } catch (e) {
        console.error("Bridge message parse error:", e)
      }
    }

    ws.onerror = () => {
      scheduleReconnect()
    }
  }, [s, dispatchLock])

  const scheduleReconnect = useCallback(() => {
    if (attemptRef.current >= WS_RECONNECT_MAX_ATTEMPTS) {
      console.log("[WS] Max reconnect attempts reached")
      return
    }
    const delay = Math.min(
      WS_RECONNECT_BASE * Math.pow(2, attemptRef.current),
      WS_RECONNECT_MAX
    )
    console.log(`[WS] Reconnecting in ${delay}ms (attempt ${attemptRef.current + 1})`)
    attemptRef.current++
    reconnectTimerRef.current = setTimeout(() => {
      attemptReconnect()
    }, delay)
  }, [])

  useEffect(() => {
    attemptReconnect()

    return () => {
      if (reconnectTimerRef.current) {
        clearTimeout(reconnectTimerRef.current)
        reconnectTimerRef.current = null
      }
      if (bridgeRef.current) {
        bridgeRef.current.onclose = null // prevent onclose -> scheduleReconnect on unmount
        bridgeRef.current.close()
      }
    }
  }, [])

  // Level-triggered controls: whenever lockState changes OR the bridge (re)connects, tell the
  // bridge what the wake word and face detector must be doing in this state. These are the ONLY
  // wakeWordControl / detectorCommand sends in the HUD.
  useEffect(() => {
    const ws = bridgeRef.current
    if (!ws || ws.readyState !== WebSocket.OPEN) return
    const fx = effectsFor(lockState)
    ws.send(JSON.stringify({ type: "wakeWordControl", command: fx.wakeWord }))
    ws.send(JSON.stringify({ type: "detectorCommand", command: fx.detector }))
  }, [lockState, bridgeGen])

  // Timeouts: SCANNING -> WAITING after 10 s; PASSWORD -> WAITING after 30 s with no input.
  useEffect(() => {
    if (lockState !== "SCANNING" && lockState !== "PASSWORD") return
    const enteredAt = Date.now()
    let id: ReturnType<typeof setTimeout>
    const arm = (ms: number) => {
      id = setTimeout(() => {
        if (lockState === "PASSWORD") {
          const lastInput = lastActivityRef.current
          const quiet = Date.now() - lastInput
          if (lastInput > enteredAt && quiet < PASSWORD_IDLE_MS) {
            arm(PASSWORD_IDLE_MS - quiet)  // someone is typing: wait again
            return
          }
        }
        s.appendMessage("system", lockState === "SCANNING" ? "FACE SCAN TIMEOUT" : "PASSWORD SCREEN TIMEOUT")
        dispatchLock(lockState === "SCANNING" ? "SCAN_TIMEOUT" : "PASSWORD_IDLE")
      }, ms)
    }
    arm(lockState === "SCANNING" ? SCAN_TIMEOUT_MS : PASSWORD_IDLE_MS)
    return () => clearTimeout(id)
  }, [lockState, s, dispatchLock])

  // Motion alert toggle — stores preference; actual command sent when lock screen appears.
  // Only send motionAlertOn when entering WAITING state (lock screen), not while unlocked.
  const sendMotionAlert = useCallback(
    (on: boolean) => {
      // While unlocked: just store the preference, don't start/stop recording.
      // Recording starts when lock screen appears (WAITING state) via useEffect below.
      if (!isLocked) {
        s.setMotionAlertPreference(on)
        return
      }
      // While locked: both send the command and update local active state.
      s.setMotionAlertActive(on)
      const ws = bridgeRef.current
      if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({
          type: "detectorCommand",
          command: on ? "motionAlertOn" : "motionAlertOff",
        }))
      }
    },
    [isLocked, s],
  )

  // When lock screen appears (entering WAITING), activate motion alert if preference is ON.
  // When lock screen dismisses (leaving WAITING), deactivate it.
  useEffect(() => {
    if (lockState !== "WAITING") return
    const ws = bridgeRef.current
    if (!ws || ws.readyState !== WebSocket.OPEN) return
    // Only send motionAlertOn if preference was set (not default false)
    if (s.motionAlertPreference && s.motionAlertActive !== true) {
      ws.send(JSON.stringify({
        type: "detectorCommand",
        command: "motionAlertOn",
      }))
    }
  }, [lockState, s.motionAlertPreference, s.motionAlertActive])

  // When leaving WAITING state, send motionAlertOff — but ONLY on clean logout
  // (WAITING→UNLOCKED via password). Don't kill motion alert during SCANNING or
  // PASSWORD transitions (face scan bounces): wake word handler already stops it,
  // and the bridge dedupe timeout handles re-triggering for stationary faces.
  useEffect(() => {
    if (previousLockStateRef.current !== "WAITING" || lockState !== "UNLOCKED") return
    const ws = bridgeRef.current
    if (!ws || ws.readyState !== WebSocket.OPEN) return
    if (s.motionAlertActive) {
      ws.send(JSON.stringify({
        type: "detectorCommand",
        command: "motionAlertOff",
      }))
    }
  }, [lockState, s.motionAlertActive])

  // Theme class on main-HUD container only (lock screen stays dark)

  return (
    <div
      className="fixed inset-0 flex items-center justify-center bg-black"
      style={{ containerType: "size" }}
    >
      {/* Outer HUD frame */}
      <div
        className={`relative ${s.theme === 'light' ? 'theme-light ' : ''}bg-background text-foreground`}
        style={{
          width: "100vw",
          height: "100vh",
          background: "var(--hound-bg-deep)",
          border: "2px solid rgba(17,27,29,1)",
          borderRadius: "34px 42px 38px 44px",
          boxShadow:
            "0 0 0 1px #071012 inset, 0 0 24px rgba(0,0,0,.9) inset, 0 0 70px rgba(0,0,0,.95)",
          overflow: "hidden",
          containerType: "size",
        }}
      >
        {/* CRT scanlines overlay */}
        <div
          className="scanlines pointer-events-none absolute inset-0 z-30"
          aria-hidden="true"
        />

        {/* Screen area — flex column: [grid (100% of flex space)] + [footer (auto)] */}
        <div
          className="relative flex flex-col"
          style={{
            height: "100%",
            padding: "2.3cqw 2.25cqw 1.65cqw",
            gap: "1.7cqh",
            boxSizing: "border-box",
          }}
        >
          {/* Main grid — 3 cols × 3 rows, uses fr tracks (not %) */}
          <div
            className="flex-1 min-h-0 grid"
            style={{
              gridTemplateColumns: "23.25% 1fr 28.95%",
              gridTemplateRows: "36.4fr 18.2fr 39.4fr",
              columnGap: "1.23cqw",
              rowGap: "1.7cqh",
            }}
          >
            {/* Row 1 */}
            <HudLogoPanel />
            <HudAvatarPanel avatarState={s.avatarState} frame={frame} theme={s.theme} s={s} />
            <HudCameraPanel cameraOn={s.cameraOn} />

            {/* Row 2 */}
            <ServiceHealth />
            <HudWaveformPanel waveState={s.waveState} micOn={s.micOn} />
            {/* Camera already spans into this row */}

            {/* Row 3 */}
            <HudControlPanel
              cameraOn={s.cameraOn}
              toggleCamera={s.toggleCamera}
              micOn={s.micOn}
              toggleMic={s.toggleMic}
              faceUnlockEnabled={s.faceUnlockEnabled}
              setFaceUnlockEnabled={s.setFaceUnlockEnabled}
              motionAlertActive={s.motionAlertActive}
              motionAlertPreference={s.motionAlertPreference}
              setMotionAlertActive={s.setMotionAlertActive}
              sendMotionAlert={sendMotionAlert}
              displayVault={s.displayVault}
              clearLog={s.clearLog}
              displayMode={s.displayMode}
              setDisplayMode={s.setDisplayMode}
              theme={s.theme}
              toggleTheme={s.toggleTheme}
            />
            <HudChatPanel log={s.log} sendHoundMessage={s.sendHoundMessage} theme={s.theme} />
            <HudDisplayPanel displayMode={s.displayMode} displayPayload={s.displayPayload} />
          </div>

          {/* Footer */}
          <footer
            className="flex items-center justify-between"
            style={{
              border: `2px solid var(--hound-red-a42)`,
              borderRadius: "3px 7px 10px 5px",
              padding: "0 1.5cqw 0 1.5cqw",
              fontSize: "clamp(7px, 0.7cqw, 11px)",
              letterSpacing: "0.2px",
              color: "var(--hound-red-400)",
            }}
          >
            <span>
              HOUND&nbsp;&nbsp;//&nbsp;&nbsp;HOUND SYSTEM&nbsp;&nbsp;//&nbsp;&nbsp;v1.0.0
            </span>
            { s.cameraActive && (
              <span style={{ opacity: 0.6, fontFamily: "var(--font-vt323)" }}>
                <span style={{ color: "var(--hound-green-400)" }}>📷 </span>
                CAMERA ACTIVE
              </span>
            )}
            <span>
              SAME MIND&nbsp;&nbsp;//&nbsp;&nbsp;DIFFERENT INTERFACE
            </span>
          </footer>
        </div>

        {/* Idle indicator (top-right corner, only when unlocked) */}
        {!isLocked && s.idleMs > 0 && (
          <div
            className="absolute z-20"
            style={{
              right: "1.5cqw",
              top: "1.5cqw",
              fontSize: "clamp(6px, 0.55cqw, 9px)",
              color: "rgba(216,75,75,0.35)",
              fontFamily: "var(--font-vt323)",
              letterSpacing: "0.1em",
            }}
          >
            IDLE: {Math.floor(s.idleMs / 60000)}m{s.idleMs % 60000 >= 1000 ? `${Math.floor((s.idleMs % 60000) / 1000)}s` : ""}
          </div>
        )}

        {/* Reconnecting indicator + Lock screen */}
        <div className="relative">
          {wsDisconnected && (
            <div className="reconnecting-indicator">
              <span>RECONNECTING... (attempt {attemptRef.current + 1})</span>
            </div>
          )}
          <LockScreen isLocked={isLocked} onUnlocked={handleUnlock} faceScan={lockState === "SCANNING"} showPassword={lockState === "PASSWORD"} theme={s.theme} />
        </div>

        {/* Toast notifications */}
        <ToastSystem />

        {/* Screensaver idle tracking removed — idle logic now in HudFullBleed (always runs) */}
      </div>
    </div>
  )
}

/* ─── Logo (top-left) ─── */
const HudLogoPanel = memo(function HudLogoPanel() {
  return (
    <div className="panel">
      <div
        className="absolute inset-[0.5%] flex flex-col items-center justify-center"
        style={{ containerType: "size" }}
      >
        {/* Dog — slightly larger, fills more of the panel */}
        <img
          src="/images/hound-dog-clip.png"
          alt="HOUND logo"
          className="max-w-full max-h-[55%] object-contain"
          style={{ imageRendering: "pixelated", transform: "translateX(-4.6%) translateY(-4px)" }}
        />
        {/* HOUND wordmark — slightly bigger, nearly touching panel edges */}
        <div
          className="mt-[0.1%] text-center leading-[0.82]"
          style={{ containerType: "size", width: "100%" }}
        >
          <span className="relative inline-block whitespace-nowrap" style={{ fontSize: "clamp(22px, 21cqw, 110px)" }}>
            <span
              className="font-[family-name:var(--font-archivo-black)] tracking-[0.04em]"
              style={{
                color: "var(--hound-cream-400)",
                textShadow: `0 0 20px var(--hound-cream-a66)`,
                lineHeight: "0.82",
                display: "block",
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
          </span>
        </div>
      </div>
    </div>
  )
})

/* ─── Control (bottom-left) ─── */
const HudControlPanel = memo(function HudControlPanel({ cameraOn, toggleCamera, micOn, toggleMic, faceUnlockEnabled, setFaceUnlockEnabled, motionAlertActive, motionAlertPreference, setMotionAlertActive, sendMotionAlert, displayVault, clearLog, displayMode, setDisplayMode, theme, toggleTheme }: { cameraOn: boolean; toggleCamera: () => void; micOn: boolean; toggleMic: () => void; faceUnlockEnabled: boolean; setFaceUnlockEnabled: (v: boolean) => void; motionAlertActive: boolean; motionAlertPreference: boolean; setMotionAlertActive: (v: boolean) => void; sendMotionAlert: (on: boolean) => void; displayVault: () => void; clearLog: () => void; displayMode: string; setDisplayMode: (m: DisplayMode) => void; theme: 'dark' | 'light'; toggleTheme: () => void }) {
  const buttons = [
    { label: `CAMERA: ${cameraOn ? "ON" : "OFF"}`, action: toggleCamera, on: cameraOn },
    { label: `MIC: ${micOn ? "ON" : "OFF"}`, action: toggleMic, on: micOn },
    { label: motionAlertPreference ? "● MOTION ON" : "○ MOTION OFF", action: () => { const next = !motionAlertPreference; sendMotionAlert(next); }, on: motionAlertPreference },
    { label: `FACE UNLOCK: ${faceUnlockEnabled ? "ON" : "OFF"}`, action: () => setFaceUnlockEnabled(!faceUnlockEnabled), on: faceUnlockEnabled },
    { label: "DISPLAY", action: displayVault, on: false },
    { label: "CLEAR LOG", action: clearLog, on: false },
    { label: `THEME: ${theme === 'light' ? 'LIGHT' : 'DARK'}`, action: toggleTheme, on: theme === 'light' },
    { label: "RECORDINGS", action: () => setDisplayMode("recordings"), on: displayMode === "recordings" },
  ]

  return (
    <div className="panel relative">
      <PanelTitle title="CONTROL" />

      <div
        className="grid"
        style={{
          position: "absolute",
          inset: "12% 4% 10%",
          gridTemplateColumns: "1fr 1fr",
          gridTemplateRows: "repeat(4, 1fr)",
          gap: "6px",
        }}
      >
        {buttons.map((b, i) => (
          <button
            key={i}
            onClick={b.action}
            className="ctrl"
            style={b.on ? { background: "var(--hound-red-a12)" } : {}}
            onMouseEnter={(e) => {
              if (!b.on) {
                ;(e.currentTarget as HTMLButtonElement).style.background =
                  "var(--hound-red-a08)"
              }
            }}
            onMouseLeave={(e) => {
              if (!b.on) {
                ;(e.currentTarget as HTMLButtonElement).style.background =
                  "rgba(3,8,9,.75)"
              }
            }}
          >
            {b.label}
          </button>
        ))}
      </div>

      <div
        style={{
          position: "absolute",
          left: "4%",
          right: "4%",
          bottom: "2%",
          fontSize: "clamp(6px, 0.56cqw, 9px)",
          opacity: 0.6,
          whiteSpace: "nowrap",
          color: "var(--hound-red-400)",
        }}
      >
        HOUND // LOCAL CONTROL INTERFACE
      </div>
    </div>
  )
})

/* ─── Avatar (top-center) ─── */
const HudAvatarPanel = memo(function HudAvatarPanel({
  avatarState,
  frame,
  theme,
  s,
}: {
  avatarState: string
  frame: number
  theme: 'dark' | 'light'
  s: ReturnType<typeof useHudState>
}) {
  return (
    <div className="panel relative" style={{ display: "flex", flexDirection: "column", alignItems: "center" }}>
      <PanelTitle
        title="HOUND AI AVATAR"
        right={avatarState.toUpperCase()}
      />

      {/* Inner frame with corner brackets */}
      <div
        className="relative"
        style={{
          position: "absolute",
          left: "2.7%",
          right: "2.7%",
          top: "13%",
          bottom: "10.5%",
          border: `2px solid var(--hound-red-a42)`,
        }}
      >
        <CornerBracket pos="tl" />
        <CornerBracket pos="tr" />
        <CornerBracket pos="bl" />
        <CornerBracket pos="br" />
      </div>

      {/* Avatar face — centered in the panel cell */}
      <div
        style={{
          position: "absolute",
          left: "2.7%",
          right: "2.7%",
          top: "13%",
          bottom: "10.5%",
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
          zIndex: 2,
          pointerEvents: "none",
        }}
      >
        <HoundAvatar state={avatarState} />
      </div>

      {/* Sentiment indicator */}
      {s.sentiment !== "neutral" && (
        <div
          className="sentiment-dot"
          style={{
            position: "absolute",
            top: "10%",
            right: "4%",
            width: "0.8cqw",
            height: "0.8cqw",
            borderRadius: "50%",
            background: {
              positive: "var(--hound-green-400)",
              uncertain: "var(--hound-orange-400)",
              negative: "var(--hound-red-500)",
            }[s.sentiment] || "transparent",
            boxShadow: {
              positive: "0 0 4px var(--hound-green-400)",
              uncertain: "0 0 4px var(--hound-orange-400)",
              negative: "0 0 4px var(--hound-red-500)",
            }[s.sentiment] || "none",
            opacity: 0.8,
          }}
        />
      )}

      {/* Footer */}
      <div
        className="absolute flex justify-between"
        style={{
          left: "2.8%",
          right: "2.8%",
          bottom: "3%",
          fontSize: "clamp(8px, 0.86cqw, 13px)",
          color: theme === "light" ? "var(--hound-red-300)" : "rgba(216,75,75,0.7)",
        }}
      >
        <span>ANIMATION: {avatarState.toUpperCase()}</span>
        <span>FRAME {frame} / 4</span>
      </div>
    </div>
  )
})

/* ─── Waveform (mid-center) ─── */
const HudWaveformPanel = memo(function HudWaveformPanel({ waveState, micOn }: { waveState: string; micOn: boolean }) {
  const bars = [
    0.25, 0.45, 0.7, 0.9, 0.7, 1, 0.8, 0.55,
    0.95, 0.7, 0.42, 0.8, 0.98, 0.65, 0.45, 0.8,
    0.35, 0.65, 0.9, 0.55, 0.3, 0.7, 0.95, 0.58,
    0.42, 0.75, 0.95, 0.52, 0.3, 0.6, 0.82, 0.46,
    0.25, 0.55, 0.7, 0.38,
  ]

  const isLive =
    waveState === "speaking" ||
    waveState === "thinking" ||
    micOn

  return (
    <div className="panel relative">
      <PanelTitle title="SPEAKING ANIMATION (MOUTH SYNC)" />

      {/* Bars */}
      <div
        className="absolute flex items-center justify-center gap-[3px]"
        style={{ left: "3%", right: "3%", top: "28%", bottom: "12%" }}
      >
        {bars.map((h, i) => (
          <span
            key={i}
            className="absolute"
            style={{
              left: `${(i / bars.length) * 100}%`,
              width: "3px",
              height: `${h * 100}%`,
              background: "var(--hound-red-500)",
              boxShadow: `0 0 5px rgba(233,74,74,.42)`,
              opacity: isLive ? 0.92 : 0.35,
              transformOrigin: "center",
              animation: isLive
                ? `wave 680ms ease-in-out infinite alternate`
                : "none",
              animationDelay: `${i * 50}ms`,
              transition: "opacity 0.3s ease",
            }}
          />
        ))}
      </div>

      {/* Status */}
      <div
        style={{
          position: "absolute",
          left: "3%",
          bottom: "4%",
          fontSize: "clamp(7px, 0.72cqw, 11px)",
          opacity: 0.7,
          color: "var(--hound-red-400)",
        }}
      >
        AUDIO: {micOn
          ? "MONITOR"
          : waveState === "idle"
            ? "IDLE"
            : waveState.toUpperCase()}`
      </div>
    </div>
  )
})

/* ─── Chat (bottom-center) ─── */
const HudChatPanel = memo(function HudChatPanel({ log, sendHoundMessage, theme }: { log: ReturnType<typeof useHudState>["log"]; sendHoundMessage: ReturnType<typeof useHudState>["sendHoundMessage"]; theme: 'dark' | 'light' }) {
  const logRef = useRef<HTMLDivElement>(null)
  const inputRef = useRef<HTMLTextAreaElement>(null)

  // Auto-scroll
  useLayoutEffect(() => {
    if (logRef.current) {
      logRef.current.scrollTop = logRef.current.scrollHeight
    }
  }, [log.length])

  const submit = () => {
    const val = inputRef.current?.value || ""
    if (val.trim()) {
      sendHoundMessage(val)
      if (inputRef.current) inputRef.current.value = ""
    }
  }

  return (
    <div className="panel relative">
      <PanelTitle title="MODEL PROCESS / OUTPUT" />

      {/* Log */}
      <div
        ref={logRef}
        className="absolute overflow-auto"
        style={{
          top: "12%",
          bottom: "15%",
          left: "3%",
          right: "3%",
          fontSize: "clamp(8px, 0.73cqw, 12px)",
          lineHeight: "1.45",
          scrollbarWidth: "thin",
          scrollbarColor: "var(--hound-red-a42) transparent",
        }}
      >
        {log.map((m, i) => (
          <div
            key={i}
            className="mb-[0.7cqh]"
            style={{
              whiteSpace: "pre-wrap",
              wordBreak: "break-word",
              opacity: m.type === "system" ? 0.55 : 1,
              color:
                theme === "light"
                  ? "var(--hound-red-400)"
                  : m.type === "model"
                  ? "var(--hound-red-600)"
                  : m.type === "user"
                  ? "var(--hound-red-400)"
                  : "rgba(216,75,75,0.7)",
            }}
          >
            {m.text}
          </div>
        ))}
      </div>

      {/* Input row */}
      <div
        className="absolute flex gap-[6px]"
        style={{ left: "3%", right: "3%", bottom: "3%", height: "9%" }}
      >
        <textarea
          ref={inputRef}
          className="flex-1 resize-none outline-none border"
          style={{
            border: `1px solid var(--hound-red-a42)`,
            background: "var(--hound-bg-subtle)",
            color: "var(--hound-red-300)",
            fontSize: "clamp(7px, 0.67cqw, 11px)",
            padding: "5px 7px",
          }}
          rows={1}
          placeholder="TYPE DIRECTLY TO OTTO..."
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault()
              submit()
            }
          }}
        />
        <button
          onClick={submit}
          className="ctrl"
          style={{ width: "12%", minWidth: "48px" }}
        >
          SEND
        </button>
      </div>
    </div>
  )
})

/* ─── Camera (top-right, spans rows 1-2 via grid-area in the style tag) ─── */
const HudCameraPanel = memo(function HudCameraPanel({ cameraOn }: { cameraOn: boolean }) {
  const [camDead, setCamDead] = useState(false)
  const prevCamDeadRef = useRef(false)
  const CAMERA_FIELDS = ['addToast'] as const

  const { addToast } = useHudStateField(
    CAMERA_FIELDS,
    (s) => ({ addToast: s.addToast }),
  )
  // Camera feed — ref-based to avoid 30s interval that burns MJPEG client slots
  // (each refresh created a new /api/cam → :8084 connection, causing 503s for ffmpeg).
  const camSrcRef = useRef("/api/cam")
  const [camSrc, setCamSrc] = useState("/api/cam")

  // Track stream health: onError fires when the MJPEG stream dies.
  useEffect(() => {
    if (!cameraOn) return
    setCamDead(false)
  }, [cameraOn])

  // Camera offline toast — fires once when camDead becomes true
  useEffect(() => {
    if (camDead && !prevCamDeadRef.current) {
      addToast("error", "CAMERA OFFLINE")
    }
    prevCamDeadRef.current = camDead
  }, [camDead, addToast])

  const offline = !cameraOn || camDead

  return (
    <div
      className="panel relative"
      style={{ gridColumn: 3, gridRow: "1 / span 2" }}
    >
      <PanelTitle
        title="CAMERA FEED"
        right={offline ? "OFFLINE" : "LIVE"}
        rightColor={offline ? "var(--hound-red-500)" : "var(--hound-green-400)"}
      />

      {cameraOn && (
        <img
          src={camSrcRef.current}
          alt="Camera feed"
          className="absolute inset-[3px] w-[calc(100%-6px)] h-[calc(100%-6px)] object-cover"
          style={{
            filter: "contrast(1.02) saturate(0.55)",
            opacity: camDead ? 0 : 1,
          }}
          onError={() => setCamDead(true)}
          onLoad={() => setCamDead(false)}
        />
      )}

      {offline && (
        <div
          className="absolute inset-0 flex items-center justify-center"
          style={{
            fontSize: "clamp(8px, 0.75cqw, 12px)",
            opacity: 0.45,
            color: "var(--hound-red-500)",
          }}
        >
          CAMERA OFFLINE
        </div>
      )}
    </div>
  )
})

/* ─── Display (bottom-right) ─── */
const HudDisplayPanel = memo(function HudDisplayPanel({ displayMode, displayPayload }: { displayMode: string; displayPayload: string | null }) {
  const title =
    displayMode === "web"
      ? "WEB VIEW"
      : displayMode === "recordings"
        ? "RECORDINGS"
        : "DISPLAY"

  return (
    <div className="panel relative">
      <PanelTitle title={title} />

      {/* Box-in-box content area — keeps content clear of title bar and footer */}
      <div
        style={{
          position: "absolute",
          inset: "12% 4% 8%",
          overflow: "hidden",
        }}
      >
        {/* Graph mode */}
        {displayMode === "graph" && <VaultGraph />}

        {/* Web iframe */}
        {displayMode === "web" && displayPayload && (
          <iframe
            className="w-full h-full"
            title="HOUND web display"
            src={displayPayload}
            style={{
              background: "var(--hound-bg-deep)",
              filter: "saturate(0.6) contrast(0.95)",
              width: "100%",
              height: "100%",
              border: "none",
            }}
          />
        )}

        {/* Recordings mode */}
        {displayMode === "recordings" && <RecordingsPanel />}
      </div>
    </div>
  )
})

/* ─── Helpers ─── */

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
        borderBottom: `1px solid var(--hound-red-a25)`,
        color: "var(--hound-red-500)",
        fontSize: "clamp(9px, 1.05cqw, 16px)",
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
            fontSize: "0.85em",
            color: rightColor || "var(--hound-red-500)",
          }}
        >
          {right}
        </span>
      )}
    </div>
  )
}

function CornerBracket({ pos }: { pos: "tl" | "tr" | "bl" | "br" }) {
  const styles: Record<string, React.CSSProperties> = {
    tl: { left: -2, top: -2, borderLeft: `2px solid var(--hound-red-500)`, borderTop: `2px solid var(--hound-red-500)` },
    tr: { right: -2, top: -2, borderRight: `2px solid var(--hound-red-500)`, borderTop: `2px solid var(--hound-red-500)` },
    bl: { left: -2, bottom: -2, borderLeft: `2px solid var(--hound-red-500)`, borderBottom: `2px solid var(--hound-red-500)` },
    br: { right: -2, bottom: -2, borderRight: `2px solid var(--hound-red-500)`, borderBottom: `2px solid var(--hound-red-500)` },
  }
  return (
    <i
      className="corner"
      style={{
        position: "absolute",
        width: 17,
        height: 17,
        pointerEvents: "none",
        ...styles[pos],
      }}
    />
  )
}
