"use client"

import { useEffect, useRef } from "react"

type PollFn = () => void

interface PollEntry {
  fn: PollFn
  cadenceMs: number
}

class BatchScheduler {
  private intervalId: ReturnType<typeof setInterval> | null = null
  private tickCount = 0
  private polls: PollEntry[] = []
  private running = false

  private tick = () => {
    this.tickCount++
    for (const poll of this.polls) {
      if (this.tickCount % Math.round(poll.cadenceMs / 1000) === 0) {
        poll.fn()
      }
    }
  }

  start() {
    if (this.running) return
    this.running = true
    this.intervalId = setInterval(() => this.tick(), 1000)
  }

  stop() {
    if (!this.running) return
    this.running = false
    if (this.intervalId) {
      clearInterval(this.intervalId)
      this.intervalId = null
    }
  }

  register(fn: PollFn, cadenceMs: number): () => void {
    if (!this.running) this.start()
    const entry: PollEntry = { fn, cadenceMs }
    this.polls.push(entry)

    // Return cleanup function
    return () => {
      const idx = this.polls.indexOf(entry)
      if (idx !== -1) this.polls.splice(idx, 1)
      if (this.polls.length === 0) this.stop()
    }
  }

  getTickCount(): number {
    return this.tickCount
  }
}

// Singleton — side effect runs at module evaluation, preserved by "use client"
const scheduler = new BatchScheduler()

// React hook — returns a cleanup function
export function usePollBatch(cadenceMs: number, fn: PollFn): () => void {
  const cleanupRef = useRef<(() => void) | null>(null)

  useEffect(() => {
    cleanupRef.current = scheduler.register(fn, cadenceMs)
    return () => {
      cleanupRef.current?.()
    }
  }, [cadenceMs, fn])

  return () => {
    cleanupRef.current?.()
  }
}
