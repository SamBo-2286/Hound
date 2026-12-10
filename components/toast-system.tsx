"use client"

import { useEffect } from "react"
import { useHudStateField } from "./hound-hud-state"
import { Toast, TOAST_DURATION } from "../lib/toast-manager"

function ToastItem({ toast, onDismiss }: { toast: Toast; onDismiss: (id: string) => void }) {
  const colors = {
    info:    { border: "var(--hound-red-a42)", color: "var(--hound-cream-400)", bg: "var(--hound-bg-subtle)" },
    success: { border: "var(--hound-green-a42)", color: "var(--hound-green-400)", bg: "var(--hound-bg-subtle)" },
    warning: { border: "var(--hound-orange-a42)", color: "var(--hound-orange-400)", bg: "var(--hound-bg-subtle)" },
    error:   { border: "var(--hound-red-a60)", color: "var(--hound-red-500)", bg: "var(--hound-red-a15)" },
  }
  const c = colors[toast.type]
  const icon = { info: "\u2139", success: "\u2713", warning: "\u26A0", error: "\u2715" }[toast.type]

  useEffect(() => {
    const id = setTimeout(() => onDismiss(toast.id), TOAST_DURATION)
    return () => clearTimeout(id)
  }, [toast.id, onDismiss])

  return (
    <div
      className="toast-item"
      onClick={() => onDismiss(toast.id)}
      style={{
        background: c.bg,
        border: `1px solid ${c.border}`,
        color: c.color,
        padding: "12px 20px",
        borderRadius: "2px",
        fontSize: "clamp(13px, 1.05cqw, 20px)",
        fontFamily: "var(--font-vt323)",
        cursor: "pointer",
        boxShadow: `0 0 10px ${c.border}`,
        marginBottom: "6px",
      }}
    >
      <span style={{ marginRight: "8px", opacity: 0.7 }}>{icon}</span>
      {toast.message}
    </div>
  )
}

export function ToastSystem() {
  const TOAST_FIELDS = ['toasts', 'removeToast'] as const

  const { toasts, removeToast } = useHudStateField(
    TOAST_FIELDS,
    (s) => ({ toasts: s.toasts, removeToast: s.removeToast }),
  )
  return (
    <div className="toast-container" style={{ position: "fixed", top: "4%", left: "2%", zIndex: 100, pointerEvents: "none" }}>
      <div style={{ pointerEvents: "auto" }}>
        {toasts.map((toast) => (
          <ToastItem key={toast.id} toast={toast} onDismiss={removeToast} />
        ))}
      </div>
    </div>
  )
}
