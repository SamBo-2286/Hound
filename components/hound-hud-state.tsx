"use client"

/**
 * HOUND HUD Shared State Module
 * Mirrors the layout HTML's window.HOUND API for future drop-in comms phase.
 *
 * API surface:
 *   setAvatarState, setThinking, setOutput
 *   displayWeb, displayVault, setClip
 *   sendMessage, appendMessage, clearLog, toggleCamera, toggleMic
 *   setServices
 */

import { useState, useRef, useCallback, useEffect } from "react"
import { type Toast, type ToastType, generateId, MAX_TOASTS } from "../lib/toast-manager"

// Per-field version tracking for fine-grained re-render control.
// Each setter bumps only its own field's version counter.
// Used by useHudStateField to subscribe to specific fields only.
const fieldVersions = new Map<string, number>()

// Module-level API reference — shared by useHudStateField for fine-grained
// selectors. useHudState writes the stable API object here each render;
// useHudStateField polls fieldVersions and reads apiRef.current for values.
const apiRef: { current: HudApi | null } = { current: null }

// Conversation history persistence (Card: Conversation History)
const HISTORY_KEY = "hound_conversations"
const MAX_MESSAGES = 50
const MAX_CHARS = 500
const BRIDGE_DEDUP_WINDOW = 10

function truncate(s: string, max: number): string {
  return s.length > max ? s.slice(0, max) + "..." : s
}


export type DisplayMode = "graph" | "web" | "recordings"
type VoiceState = "idle" | "listening" | "thinking" | "speaking"

interface HUDState {
  avatarState: string
  waveState: string
  displayMode: DisplayMode
  displayPayload: string | null
  cameraOn: boolean
  micOn: boolean
  micActive: boolean
  voiceState: VoiceState
  log: Array<{ type: string; text: string }>
  lastPayload: string | null
  idleMs: number
  isLocked: boolean
  faceScan: boolean
  faceScanTimer: ReturnType<typeof setTimeout> | null
  faceUnlockEnabled: boolean
  bridgeWs: WebSocket | null
  cameraActive: boolean
  mediaRecorder: MediaRecorder | null
  mediaStream: MediaStream | null
  motionAlertActive: boolean
  motionAlertCount: number
  motionAlertDismissed: boolean
  motionAlertPreference: boolean
  services: Record<string, 'healthy' | 'unhealthy' | 'offline'>
  toasts: Toast[]
  sentiment: 'positive' | 'neutral' | 'uncertain' | 'negative'
  theme: 'dark' | 'light'
}

const defaultLog: Array<{ type: string; text: string }> = [
  { type: "system", text: "HOUND // MAIN HUD ONLINE" },
  { type: "system", text: "MODEL CHANNEL READY" },
]

// Load persisted history synchronously (before bridge can connect)
let initialLog = defaultLog
if (typeof window !== "undefined") {
  const saved = localStorage.getItem(HISTORY_KEY)
  if (saved) {
    try {
      const parsed = JSON.parse(saved)
      if (Array.isArray(parsed) && parsed.length > 0) {
        initialLog = parsed.map((m: { type: string; text: string; timestamp?: number }) => ({
          type: m.type,
          text: m.text,
        }))
      }
    } catch {
      // corrupt — use default log
    }
  }
}

const HUD: HUDState = {
  avatarState: "idle",
  waveState: "idle",
  displayMode: "graph",
  displayPayload: null,
  cameraOn: true,
  micOn: false,
  micActive: false,
  voiceState: "idle",
  log: initialLog,
  lastPayload: null,
  idleMs: 0,
  isLocked: false,
  faceScan: false,
  faceScanTimer: null,
  faceUnlockEnabled: true,
  bridgeWs: null,
  mediaRecorder: null,
  mediaStream: null,
  cameraActive: false,
  motionAlertActive: false,
  motionAlertCount: 0,
  motionAlertDismissed: false,
  motionAlertPreference: false,
  services: {},
  toasts: [],
  sentiment: "neutral",
  theme: "dark",   // dark is default
}

export interface HudApi {
  tick: number
  avatarState: string
  waveState: string
  displayMode: DisplayMode
  displayPayload: string | null
  cameraOn: boolean
  micOn: boolean
  micActive: boolean
  voiceState: VoiceState
  log: Array<{ type: string; text: string }>
  lastPayload: string | null
  idleMs: number
  isLocked: boolean
  faceScan: boolean
  faceUnlockEnabled: boolean
  bridgeWs: WebSocket | null
  cameraActive: boolean
  motionAlertActive: boolean
  motionAlertCount: number
  motionAlertDismissed: boolean
  motionAlertPreference: boolean
  services: Record<string, 'healthy' | 'unhealthy' | 'offline'>
  setServices: (s: Record<string, 'healthy' | 'unhealthy' | 'offline'>) => void
  setAvatarState: (s: string) => void
  setWaveState: (s: string) => void
  setDisplayMode: (m: DisplayMode) => void
  displayWeb: (url: string) => void
  displayVault: () => void
  setClip: (filename: string | null) => void
  setCameraOn: (on: boolean) => void
  appendMessage: (type: string, text: string) => void
  tryAppendMessage: (type: string, text: string) => void
  clearLog: () => void
  toggleCamera: () => void
  toggleMic: () => void
  sendHoundMessage: (text: string) => void
  setThinking: (text: string) => void
  setOutput: (text: string) => void
  setIdleMs: (ms: number) => void
  setIsLocked: (locked: boolean) => void
  setFaceScan: (active: boolean) => void
  startFaceScanTimer: (onTimeout: () => void) => void
  setFaceUnlockEnabled: (on: boolean) => void
  setBridgeWs: (ws: WebSocket | null) => void
  setCameraActive: (v: boolean) => void
  setMotionAlertActive: (v: boolean) => void
  setMotionAlertCount: (v: number) => void
  setMotionAlertDismissed: (v: boolean) => void
  setMotionAlertPreference: (v: boolean) => void
  toasts: Toast[]
  sentiment: 'positive' | 'neutral' | 'uncertain' | 'negative'
  theme: 'dark' | 'light'
  addToast: (type: ToastType, message: string) => void
  removeToast: (id: string) => void
  setSentiment: (s: 'positive' | 'neutral' | 'uncertain' | 'negative') => void
  setTheme: (t: 'dark' | 'light') => void
  toggleTheme: () => void
}

// Live accessor for the shared bridge WebSocket (used by lib/detector-client
// to send detectorCommand start/stop without creating new object identities).
export function getBridgeWs(): WebSocket | null {
  return HUD.bridgeWs
}

// Fine-grained selector hook — subscribes only to selected fields.
// Each field has its own version counter in fieldVersions.
// The hook polls field versions and re-renders only when a selected
// field's version has changed.
//
// HOW IT WORKS:
// 1. Each setter bumps its own field's version in fieldVersions Map
// 2. useHudStateField polls fieldVersions at 50ms intervals
// 3. When a selected field's version changes, the hook triggers a re-render
// 4. The select() function reads the latest field values from apiRef.current
//
// CRITICAL: This hook reads from the module-level apiRef,
// not the raw HUD state, so it gets current values including setters.
// The select() function returns a new object each render, allowing
// React to detect changes.
//
// IMPORTANT: Callers must define `fields` as a `const` outside the
// component so the reference stays stable across renders. The hook's
// useEffect only re-runs when the reference changes (i.e., not on
// every render).
export function useHudStateField<T>(
  fields: readonly string[],
  select: (state: HudApi) => T,
): T {
  const [, setTick] = useState(0)
  const lastVersions = useRef<Map<string, number>>(new Map())
  const fieldsRef = useRef(fields)
  fieldsRef.current = fields

  useEffect(() => {
    // Initialize last-known versions
    for (const f of fields) {
      lastVersions.current.set(f, fieldVersions.get(f) || 0)
    }

    // Poll for version changes
    const id = setInterval(() => {
      const currentFields = fieldsRef.current
      let changed = false
      for (const f of currentFields) {
        const current = fieldVersions.get(f) || 0
        const last = lastVersions.current.get(f) || 0
        if (current !== last) {
          changed = true
          break
        }
      }
      if (changed) {
        // Update all last-known versions
        for (const f of currentFields) {
          lastVersions.current.set(f, fieldVersions.get(f) || 0)
        }
        setTick((t) => t + 1)
      }
    }, 50)

    return () => clearInterval(id)
  }, [fields])  // Only re-runs if the fields array reference changes

  // Read selected fields — always gets latest values from the api object
  // (not the raw HUD state), which has both live state fields and setter refs.
  return select(apiRef.current!)
}

export function useHudState(): HudApi {
  const ref = useRef(HUD)

  const [tick, setTick] = useState(0)
  const force = useCallback(() => setTick((t) => t + 1), [])

  const setAvatarState = useCallback(
    (s: string) => {
      ref.current.avatarState = s
      fieldVersions.set('avatarState', (fieldVersions.get('avatarState') || 0) + 1)
      force()
    },
    [force],
  )

  const setWaveState = useCallback(
    (s: string) => {
      ref.current.waveState = s
      fieldVersions.set('waveState', (fieldVersions.get('waveState') || 0) + 1)
      force()
    },
    [force],
  )

  const setDisplayMode = useCallback(
    (m: DisplayMode) => {
      ref.current.displayMode = m
      ref.current.displayPayload = null
      fieldVersions.set('displayMode', (fieldVersions.get('displayMode') || 0) + 1)
      fieldVersions.set('displayPayload', (fieldVersions.get('displayPayload') || 0) + 1)
      force()
    },
    [force],
  )

  const displayWeb = useCallback(
    (url: string) => {
      ref.current.displayMode = "web"
      ref.current.displayPayload = url
      fieldVersions.set('displayMode', (fieldVersions.get('displayMode') || 0) + 1)
      fieldVersions.set('displayPayload', (fieldVersions.get('displayPayload') || 0) + 1)
      force()
    },
    [force],
  )

  const displayVault = useCallback(() => {
    ref.current.displayMode = "graph"
    ref.current.displayPayload = null
    fieldVersions.set('displayMode', (fieldVersions.get('displayMode') || 0) + 1)
    fieldVersions.set('displayPayload', (fieldVersions.get('displayPayload') || 0) + 1)
    force()
  }, [force])

  const appendMessage = useCallback(
    (type: string, text: string) => {
      ref.current.log = [...ref.current.log, { type, text }]
      fieldVersions.set('log', (fieldVersions.get('log') || 0) + 1)
      force()
      // Persist last MAX_MESSAGES (truncated) to localStorage
      const toSave = ref.current.log.slice(-MAX_MESSAGES).map((m) => ({
        type: m.type,
        text: truncate(m.text, MAX_CHARS),
        timestamp: Date.now(),
      }))
      localStorage.setItem(HISTORY_KEY, JSON.stringify(toSave))
    },
    [force],
  )

  const tryAppendMessage = useCallback(
    (type: string, text: string) => {
      // Dedup against last payload (full payload comparison — avoids truncation mismatch)
      if (text === ref.current.lastPayload) return
      appendMessage(type, text)
      ref.current.lastPayload = text
    },
    [appendMessage],
  )

  const clearLog = useCallback(() => {
    localStorage.removeItem(HISTORY_KEY)
    ref.current.log = [{ type: "system", text: "HOUND // LOG CLEARED" }]
    force()
  }, [force])

  const toggleCamera = useCallback(() => {
    ref.current.cameraOn = !ref.current.cameraOn
    force()
  }, [force])

  const setCameraOn = useCallback(
    (on: boolean) => {
      // Panel visibility only. The MJPEG encoder is ALWAYS-ON (guide Card 1):
      // we never send cameraCommand to the body.
      ref.current.cameraOn = on
      fieldVersions.set('cameraOn', (fieldVersions.get('cameraOn') || 0) + 1)
      force()
    },
    [force],
  )

  const setBridgeWs = useCallback((ws: WebSocket | null) => {
    ref.current.bridgeWs = ws
    force()
  }, [force])

  const setCameraActive = useCallback((v: boolean) => {
    ref.current.cameraActive = v
    force()
  }, [force])

  const setMotionAlertActive = useCallback(
    (v: boolean) => {
      ref.current.motionAlertActive = v
      force()
    },
    [force],
  )

  const setMotionAlertCount = useCallback(
    (v: number) => {
      ref.current.motionAlertCount = v
      force()
    },
    [force],
  )

  const setMotionAlertDismissed = useCallback(
    (v: boolean) => {
      ref.current.motionAlertDismissed = v
      force()
    },
    [force],
  )

  const setMotionAlertPreference = useCallback(
    (v: boolean) => {
      ref.current.motionAlertPreference = v
      force()
    },
    [force],
  )

  const setClip = useCallback(
    (filename: string | null) => {
      ref.current.displayPayload = filename
      fieldVersions.set('displayPayload', (fieldVersions.get('displayPayload') || 0) + 1)
      force()
    },
    [force],
  )

  const setServices = useCallback(
    (s: Record<string, 'healthy' | 'unhealthy' | 'offline'>) => {
      ref.current.services = s
      fieldVersions.set('services', (fieldVersions.get('services') || 0) + 1)
      force()
    },
    [force],
  )

  const addToast = useCallback(
    (type: ToastType, message: string) => {
      const newToast: Toast = { id: generateId(), type, message, timestamp: Date.now() }
      ref.current.toasts = [...ref.current.toasts, newToast].slice(-MAX_TOASTS)
      fieldVersions.set('toasts', (fieldVersions.get('toasts') || 0) + 1)
      force()
    },
    [force],
  )

  const removeToast = useCallback(
    (id: string) => {
      ref.current.toasts = ref.current.toasts.filter((t) => t.id !== id)
      fieldVersions.set('toasts', (fieldVersions.get('toasts') || 0) + 1)
      force()
    },
    [force],
  )

  const setSentiment = useCallback(
    (s: 'positive' | 'neutral' | 'uncertain' | 'negative') => {
      ref.current.sentiment = s
      fieldVersions.set('sentiment', (fieldVersions.get('sentiment') || 0) + 1)
      force()
    },
    [force],
  )

  const setTheme = useCallback(
    (t: 'dark' | 'light') => {
      ref.current.theme = t
      fieldVersions.set('theme', (fieldVersions.get('theme') || 0) + 1)
      force()
    },
    [force],
  )

  const toggleTheme = useCallback(() => {
    ref.current.theme = ref.current.theme === 'dark' ? 'light' : 'dark'
    fieldVersions.set('theme', (fieldVersions.get('theme') || 0) + 1)
    force()
  }, [force])

  const toggleMic = useCallback(() => {
    if (ref.current.micOn) {
      // Stop mic
      if (ref.current.mediaRecorder) {
        ref.current.mediaRecorder.stop()
        ref.current.mediaRecorder = null
      }
      if (ref.current.mediaStream) {
        ref.current.mediaStream.getTracks().forEach((t) => t.stop())
        ref.current.mediaStream = null
      }
      ref.current.micOn = false
      ref.current.micActive = false
      force()
    } else {
      // Start mic — capture audio and stream it to the bridge
      if (!ref.current.bridgeWs) {
        appendMessage("system", "VOICE BRIDGE NOT CONNECTED")
        return
      }
      navigator.mediaDevices.getUserMedia({ audio: true }).then((stream) => {
        ref.current.mediaStream = stream
        ref.current.micOn = true
        ref.current.micActive = true
        force()

        const recorder = new MediaRecorder(stream, { mimeType: "audio/webm" })
        ref.current.mediaRecorder = recorder
        const chunks: Blob[] = []

        recorder.ondataavailable = (e) => {
          if (e.data.size > 0 && ref.current.micActive) {
            chunks.push(e.data)
          }
        }

        recorder.onstop = () => {
          const blob = new Blob(chunks, { type: "audio/webm" })
          const reader = new FileReader()
          reader.onloadend = () => {
            const arrayBuffer = reader.result as ArrayBuffer
            const hex = Array.from(new Uint8Array(arrayBuffer))
              .map((b) => b.toString(16).padStart(2, "0"))
              .join("")
            if (
              hex.length > 0 &&
              ref.current.bridgeWs?.readyState === WebSocket.OPEN
            ) {
              ref.current.bridgeWs.send(
                JSON.stringify({ type: "mic", data: hex }),
              )
            }
            chunks.length = 0
          }
          reader.readAsArrayBuffer(blob)
        }

        recorder.start(1000) // 1s chunks
      }).catch((err) => {
        console.error("Mic error:", err)
        appendMessage("system", "MIC ERROR: " + err.message)
      })
    }
  }, [force, appendMessage])

  const sendHoundMessage = useCallback(
    (text: string) => {
      const trimmed = text.trim()
      if (!trimmed) return
      appendMessage("user", trimmed)
      setAvatarState("thinking")

      // Actually send to the bridge if connected
      if (ref.current.bridgeWs && ref.current.bridgeWs.readyState === WebSocket.OPEN) {
        ref.current.bridgeWs.send(JSON.stringify({ type: "chat", data: trimmed }))
      } else {
        // Bridge not connected yet — show fallback
        setTimeout(() => {
          appendMessage(
            "system",
            "LOCAL MODEL BRIDGE NOT CONNECTED // MESSAGE QUEUED FOR HOUND",
          )
          setAvatarState("idle")
        }, 300)
      }
    },
    [appendMessage, setAvatarState],
  )

  const setThinking = useCallback(
    (text: string) => {
      appendMessage("system", text)
      setAvatarState("thinking")
    },
    [appendMessage, setAvatarState],
  )

  const setOutput = useCallback(
    (text: string) => {
      appendMessage("model", text)
      setAvatarState("idle")
    },
    [appendMessage, setAvatarState],
  )

  const setIdleMs = useCallback(
    (ms: number) => {
      ref.current.idleMs = ms
      fieldVersions.set('idleMs', (fieldVersions.get('idleMs') || 0) + 1)
      force()
    },
    [force],
  )

  const setIsLocked = useCallback(
    (locked: boolean) => {
      ref.current.isLocked = locked
      fieldVersions.set('isLocked', (fieldVersions.get('isLocked') || 0) + 1)
      force()
    },
    [force],
  )

  const setFaceScan = useCallback(
    (active: boolean) => {
      ref.current.faceScan = active
      if (!active && ref.current.faceScanTimer) {
        clearTimeout(ref.current.faceScanTimer)
        ref.current.faceScanTimer = null
      }
      force()
    },
    [force],
  )

  const startFaceScanTimer = useCallback(
    (onTimeout: () => void) => {
      if (ref.current.faceScanTimer) {
        clearTimeout(ref.current.faceScanTimer)
      }
      ref.current.faceScanTimer = setTimeout(() => {
        ref.current.faceScan = false
        ref.current.faceScanTimer = null
        force()
        onTimeout()
      }, 10_000)
    },
    [force],
  )

  const setFaceUnlockEnabled = useCallback(
    (on: boolean) => {
      ref.current.faceUnlockEnabled = on
      force()
    },
    [force],
  )

  // Clean up timers and media on unmount
  useEffect(() => {
    return () => {
      if (ref.current.faceScanTimer) {
        clearTimeout(ref.current.faceScanTimer)
        ref.current.faceScanTimer = null
      }
      if (ref.current.mediaRecorder) {
        ref.current.mediaRecorder.stop()
        ref.current.mediaRecorder = null
      }
      if (ref.current.mediaStream) {
        ref.current.mediaStream.getTracks().forEach((t) => t.stop())
        ref.current.mediaStream = null
      }
    }
  }, [])

  // STABLE REFERENCE FIX (2026-09-26):
  // Previously this returned a fresh object literal on every render. Any
  // consumer using `[s]` as a useEffect dependency (the voice-bridge WS
  // effect, the idle-timer effect, the stats poll) saw a new reference each
  // render, tore down and re-created the effect, called force(), and caused
  // another render — an infinite loop that flapped the WebSocket 1-2x/sec
  // and flooded the chat log with DISCONNECTED messages.
  //
  // We now build the API object ONCE and cache it in a ref. All state
  // fields are read from the shared store at render time (spread evaluates
  // them fresh each render, so consumers always see current values), while
  // every function reference stays identical across renders. Effects keyed
  // on [s] now run exactly once on mount and clean up once on unmount.
  if (apiRef.current === null) {
    apiRef.current = {
      tick,
      avatarState: ref.current.avatarState,
      waveState: ref.current.waveState,
      displayMode: ref.current.displayMode,
      displayPayload: ref.current.displayPayload,
      cameraOn: ref.current.cameraOn,
      micOn: ref.current.micOn,
      micActive: ref.current.micActive,
      voiceState: ref.current.voiceState,
      log: ref.current.log,
      lastPayload: ref.current.lastPayload,
      idleMs: ref.current.idleMs,
      isLocked: ref.current.isLocked,
      faceScan: ref.current.faceScan,
      faceUnlockEnabled: ref.current.faceUnlockEnabled,
      bridgeWs: ref.current.bridgeWs,
      cameraActive: ref.current.cameraActive,
      motionAlertActive: ref.current.motionAlertActive,
      motionAlertCount: ref.current.motionAlertCount,
      motionAlertDismissed: ref.current.motionAlertDismissed,
      motionAlertPreference: ref.current.motionAlertPreference,
      services: ref.current.services,
      toasts: ref.current.toasts,
      sentiment: ref.current.sentiment,
      theme: ref.current.theme,
      setAvatarState,
      setWaveState,
      setDisplayMode,
      displayWeb,
      displayVault,
      appendMessage,
      tryAppendMessage,
      clearLog,
      toggleCamera,
      setCameraOn,
      toggleMic,
      sendHoundMessage,
      setThinking,
      setOutput,
      setIdleMs,
      setIsLocked,
      setFaceScan,
      startFaceScanTimer,
      setFaceUnlockEnabled,
      setBridgeWs,
      setCameraActive,
      setMotionAlertActive,
      setMotionAlertCount,
      setMotionAlertDismissed,
      setMotionAlertPreference,
      setClip,
      setServices,
      addToast,
      removeToast,
      setSentiment,
      setTheme,
      toggleTheme,
    }
  }

  // Re-read live values into the SAME object identity each render so that
  // consumers (which hold the first render's reference) always see fresh
  // state, while the reference itself never changes for effect deps.
  const api = apiRef.current!
  api.tick = tick
  api.avatarState = ref.current.avatarState
  api.waveState = ref.current.waveState
  api.displayMode = ref.current.displayMode
  api.displayPayload = ref.current.displayPayload
  api.cameraOn = ref.current.cameraOn
  api.micOn = ref.current.micOn
  api.micActive = ref.current.micActive
  api.voiceState = ref.current.voiceState
  api.log = ref.current.log
  api.lastPayload = ref.current.lastPayload
  api.idleMs = ref.current.idleMs
  api.isLocked = ref.current.isLocked
  api.faceScan = ref.current.faceScan
  api.faceUnlockEnabled = ref.current.faceUnlockEnabled
  api.bridgeWs = ref.current.bridgeWs
  api.cameraActive = ref.current.cameraActive
  api.motionAlertActive = ref.current.motionAlertActive
  api.motionAlertCount = ref.current.motionAlertCount
  api.motionAlertDismissed = ref.current.motionAlertDismissed
  api.motionAlertPreference = ref.current.motionAlertPreference
  api.services = ref.current.services
  api.toasts = ref.current.toasts
  api.sentiment = ref.current.sentiment
  api.theme = ref.current.theme
  api.setTheme = setTheme
  api.toggleTheme = toggleTheme

  return api
}
