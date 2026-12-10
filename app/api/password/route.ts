import { NextResponse } from "next/server"
import fs from "fs"
import path from "path"

const PASSWORD_FILE = path.join(process.env.HOME || "/home/ollie", ".hound", ".password_hash")

function ensureDir() {
  const dir = path.dirname(PASSWORD_FILE)
  if (!fs.existsSync(dir)) {
    fs.mkdirSync(dir, { recursive: true })
  }
}

export async function GET() {
  const hasPassword = fs.existsSync(PASSWORD_FILE)
  return NextResponse.json({ hasPassword })
}

export async function POST(request: Request) {
  try {
    const body = await request.json()
    if (!body.type || !body.hash) {
      return NextResponse.json({ error: "missing fields" }, { status: 400 })
    }

    if (!["set", "verify"].includes(body.type)) {
      return NextResponse.json({ error: "invalid type" }, { status: 400 })
    }

    ensureDir()

    if (body.type === "set") {
      if (fs.existsSync(PASSWORD_FILE)) {
        return NextResponse.json({ ok: false })
      }
      fs.writeFileSync(PASSWORD_FILE, body.hash, "utf8")
      return NextResponse.json({ ok: true })
    }

    // verify
    if (!fs.existsSync(PASSWORD_FILE)) {
      return NextResponse.json({ ok: false })
    }
    const stored = fs.readFileSync(PASSWORD_FILE, "utf8").trim()
    const ok = stored === body.hash
    return NextResponse.json({ ok })
  } catch {
    return NextResponse.json({ ok: false }, { status: 500 })
  }
}
