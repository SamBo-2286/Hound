"use client"

import React from "react"

// ─── Types ───────────────────────────────────────────────────────────

interface ErrorBoundaryProps {
  children: React.ReactNode
  fallback: React.ComponentType<{ error: Error; reset: () => void }>
}

interface ErrorBoundaryState {
  hasError: boolean
  error: Error | null
}

// ─── ErrorBoundary ───────────────────────────────────────────────────

export class ErrorBoundary extends React.Component<
  ErrorBoundaryProps,
  ErrorBoundaryState
> {
  state: ErrorBoundaryState = { hasError: false, error: null }

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return { hasError: true, error }
  }

  componentDidCatch(error: Error, errorInfo: React.ErrorInfo) {
    console.error("[HOUND] Panel error caught by boundary:", error, errorInfo)
  }

  reset = () => {
    this.setState({ hasError: false, error: null })
  }

  render() {
    if (this.state.hasError) {
      return React.createElement(this.props.fallback, {
        error: this.state.error!,
        reset: this.reset,
      })
    }
    return this.props.children
  }
}

// ─── ErrorFallback ───────────────────────────────────────────────────

interface ErrorFallbackProps {
  error: Error
  reset: () => void
}

export function ErrorFallback({ error, reset }: ErrorFallbackProps) {
  return (
    <div
      className="fixed inset-0 z-[9999] flex flex-col items-center justify-center bg-black"
      style={{ containerType: "size" }}
    >
      <div
        style={{
          border: "2px solid var(--hound-red-500)",
          borderRadius: "12px",
          padding: "8cqw",
          maxWidth: "80cqw",
          textAlign: "center",
          background: "var(--hound-bg-deep)",
          boxShadow: "0 0 20px var(--hound-red-a55), inset 0 0 10px var(--hound-red-a22)",
        }}
      >
        <p
          style={{
            fontFamily: "var(--font-archivo-black)",
            fontSize: "4cqw",
            color: "var(--hound-red-500)",
            textShadow: "0 0 10px var(--hound-red-a85)",
            marginBottom: "2cqh",
            letterSpacing: "0.05em",
          }}
        >
          SYSTEM ERROR
        </p>
        <p
          style={{
            fontFamily: "var(--font-dot-gothic)",
            fontSize: "2cqw",
            color: "rgba(232,35,42,0.6)",
            marginBottom: "2cqh",
            wordBreak: "break-word",
          }}
        >
          {error.message || "An error occurred in a HUD panel."}
        </p>
        <button
          onClick={reset}
          style={{
            fontFamily: "var(--font-vt323)",
            fontSize: "3cqw",
            color: "var(--hound-red-500)",
            background: "var(--hound-red-a15)",
            border: "1px solid var(--hound-red-a42)",
            borderRadius: "4px",
            padding: "0.8cqw 2cqw",
            cursor: "pointer",
            boxShadow: "0 0 6px var(--hound-red-a35)",
          }}
          onMouseEnter={(e) => {
            e.currentTarget.style.background = "var(--hound-red-a25)"
          }}
          onMouseLeave={(e) => {
            e.currentTarget.style.background = "var(--hound-red-a15)"
          }}
        >
          RELOAD
        </button>
        <p
          style={{
            fontFamily: "var(--font-vt323)",
            fontSize: "1.5cqw",
            color: "rgba(232,35,42,0.35)",
            marginTop: "1.5cqh",
          }}
        >
          (body services continue running)
        </p>
      </div>
    </div>
  )
}
