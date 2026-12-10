import { NextResponse } from "next/server"

const UPSTREAM = process.env.CAM_URL ?? "http://127.0.0.1:8084/"

// MJPEG multipart is a long-lived stream — never let Next cache or buffer it.
export const dynamic = "force-dynamic"

export async function GET() {
  try {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 5000);
    const upstream = await fetch(UPSTREAM, { cache: "no-store", signal: controller.signal });
    clearTimeout(timeout);
    if (!upstream.ok || !upstream.body) {
      return NextResponse.json({ error: "camera offline" }, { status: 502 })
    }
    return new Response(upstream.body, {
      headers: {
        "Content-Type":
          upstream.headers.get("Content-Type") ??
          "multipart/x-mixed-replace; boundary=frame",
        "Cache-Control": "no-cache",
      },
    })
  } catch (e: any) {
    return NextResponse.json({ error: "camera offline", reason: e?.message }, { status: 502 })
  }
}
