import { NextResponse } from "next/server"

// ── Service definitions ──
// HTTP services: fetch(url) — 2xx = healthy
// TCP services: net.connect(port, host) — connect event = healthy
// MJPEG uses TCP because the multipart/x-mixed-replace response hangs fetch()

interface ServiceCheck {
  name: string
  port: number
  type: "http" | "tcp"
  host?: string
}

const SERVICES: ServiceCheck[] = [
  { name: "hud", port: 3000, type: "http", host: "127.0.0.1" },
  { name: "bridge", port: 8092, type: "tcp", host: "127.0.0.1" },
  { name: "whisper", port: 8090, type: "http", host: "127.0.0.1" },
  { name: "tts", port: 8091, type: "http", host: "127.0.0.1" },
  { name: "mjpeg", port: 8084, type: "tcp", host: "127.0.0.1" },
  { name: "detector", port: 18765, type: "tcp", host: "127.0.0.1" },
]

const TIMEOUT_MS = 3000

type Status = "healthy" | "unhealthy" | "offline"

function checkHttp(url: string): Promise<Status> {
  return fetch(url, { signal: AbortSignal.timeout(TIMEOUT_MS) })
    .then((r) => (r.ok ? "healthy" : "unhealthy"))
    .catch(() => "offline")
}

function checkTcp(port: number, host: string): Promise<Status> {
  return new Promise<Status>((resolve) => {
    const socket = new (require("node:net").Socket)()
    const timer = setTimeout(() => {
      socket.destroy()
      resolve("offline")
    }, TIMEOUT_MS)

    socket.once("connect", () => {
      clearTimeout(timer)
      socket.destroy()
      resolve("healthy")
    })

    socket.once("error", () => {
      clearTimeout(timer)
      socket.destroy()
      resolve("offline")
    })

    socket.connect(port, host)
  })
}

export async function GET() {
  const results = await Promise.all(
    SERVICES.map(async (svc) => {
      if (svc.type === "http") {
        const status = await checkHttp(`http://${svc.host}:${svc.port}/`)
        return [svc.name, status] as const
      } else {
        const status = await checkTcp(svc.port, svc.host ?? "127.0.0.1")
        return [svc.name, status] as const
      }
    })
  )

  const json: Record<string, Status> = {}
  for (const [name, status] of results) {
    json[name] = status
  }

  return NextResponse.json(json)
}
