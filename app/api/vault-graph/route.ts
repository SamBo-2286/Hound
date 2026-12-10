import { NextResponse } from "next/server"

const BRIDGE = process.env.BRIDGE_URL ?? "http://10.0.0.1:8090"

export async function GET() {
  try {
    const r = await fetch(`${BRIDGE}/api/vault-graph`, {
      signal: AbortSignal.timeout(3000),
    })
    if (!r.ok) {
      return NextResponse.json(
        { error: "bridge unreachable" },
        { status: 502 },
      )
    }
    const data = await r.json()
    return NextResponse.json(data)
  } catch {
    return NextResponse.json(
      { error: "bridge unreachable" },
      { status: 502 },
    )
  }
}
