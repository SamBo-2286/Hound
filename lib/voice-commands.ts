/**
 * Voice Command Registry
 * Maps voice command names to HUD actions.
 * Called by hound-hud.tsx when the bridge sends a voiceCommand message.
 */

import type { LockEvent } from "./lock-fsm"

export type VoiceCommandType =
  | "showCamera"
  | "showVault"
  | "switchTheme"
  | "lockScreen"
  | "unlockScreen"
  | "startRecording"
  | "stopRecording"

export interface VoiceCommandMessage {
  type: "voiceCommand"
  data: { command: VoiceCommandType }
}

/**
 * Narrow interface — only the fields this module actually uses.
 * Avoids circular dependencies and keeps the lib decoupled.
 */
interface CommandStore {
  setDisplayMode: (m: "graph" | "web" | "recordings") => void
  displayVault: () => void
  setIsLocked: (v: boolean) => void
  bridgeWs?: WebSocket | null
  toggleTheme: () => void
}

/**
 * Execute a voice command.
 *
 * @param command - The command to execute
 * @param s - The HUD state (narrow subset)
 * @param dispatchLock - The lock state machine dispatcher
 */
export function handleVoiceCommand(
  command: VoiceCommandType,
  s: CommandStore,
  dispatchLock: (event: LockEvent) => void,
): void {
  switch (command) {
    case "showCamera":
      s.setDisplayMode("recordings")
      break

    case "showVault":
      s.displayVault()
      break

    case "switchTheme":
      s.toggleTheme()
      break

    case "lockScreen":
      dispatchLock("IDLE_TIMEOUT")
      break

    case "unlockScreen":
      console.log("[voice-command] unlockScreen: requires face match or password")
      break

    case "startRecording":
      if (s.bridgeWs?.readyState === WebSocket.OPEN) {
        s.bridgeWs.send(
          JSON.stringify({
            type: "detectorCommand",
            command: "motionAlertOn",
          }),
        )
      }
      break

    case "stopRecording":
      if (s.bridgeWs?.readyState === WebSocket.OPEN) {
        s.bridgeWs.send(
          JSON.stringify({
            type: "detectorCommand",
            command: "motionAlertOff",
          }),
        )
      }
      break
  }
}
