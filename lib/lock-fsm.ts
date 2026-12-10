/**
 * HOUND idle-lock state machine (pure: no React, no timers, no WebSocket).
 *
 * ONE variable, LockState, decides everything. Wake word, face scan and the
 * password field never start or stop each other; each one only LOOKS at the
 * state (see effectsFor). Events that arrive in the wrong state are ignored.
 *
 * Spec: IDLE-LOCK-SPEC.md. Tests: lib/lock-fsm.test.mjs (node --test).
 */

export type LockState = "UNLOCKED" | "WAITING" | "SCANNING" | "PASSWORD"

export type LockEvent =
  | "IDLE_TIMEOUT"   // 120 s with no activity while UNLOCKED
  | "WAKE_WORD"      // detector heard "hound"
  | "FACE_MATCH"     // body detector reported match === true
  | "SCAN_TIMEOUT"   // 10 s scan with no match
  | "PASSWORD_OK"
  | "PASSWORD_BAD"
  | "PASSWORD_IDLE"  // 30 s on the password screen with no input

export interface LockEffects {
  /** wakeWordControl command the bridge should be in */
  wakeWord: "start" | "stop"
  /** detectorCommand the face detector should be in */
  detector: "start" | "stop"
}

/** Next state. Anything not listed returns the SAME state (ignored). */
export function step(
  state: LockState,
  event: LockEvent,
  faceUnlockEnabled: boolean,
): LockState {
  switch (state) {
    case "UNLOCKED":
      return event === "IDLE_TIMEOUT" ? "WAITING" : state
    case "WAITING":
      if (event === "WAKE_WORD") return faceUnlockEnabled ? "SCANNING" : "PASSWORD"
      return state
    case "SCANNING":
      if (event === "FACE_MATCH") return "PASSWORD"
      if (event === "SCAN_TIMEOUT") return "WAITING"
      return state
    case "PASSWORD":
      if (event === "PASSWORD_OK") return "UNLOCKED"
      if (event === "PASSWORD_IDLE") return "WAITING"
      return state // PASSWORD_BAD stays here; the UI shows the error
    default:
      return "UNLOCKED"
  }
}

/** What the wake word and the face detector must be doing in this state. */
export function effectsFor(state: LockState): LockEffects {
  return {
    wakeWord: state === "WAITING" ? "start" : "stop",
    detector: state === "SCANNING" ? "start" : "stop",
  }
}

export const isLockedState = (s: LockState): boolean => s !== "UNLOCKED"
export const showsPasswordField = (s: LockState): boolean => s === "PASSWORD"
