import { NextResponse } from "next/server"
import { readdir, stat } from "node:fs/promises"
import { join } from "node:path"

const RECORDINGS_DIR = join(process.env.HOME ?? "/home/ollie", ".hound", "recordings")

interface RecordingItem {
  filename: string
  date: string
  time: string
  size: number
  valid: boolean
}

export async function GET() {
  let entries: string[]
  try {
    entries = await readdir(RECORDINGS_DIR)
  } catch {
    return NextResponse.json([])
  }

  const files = entries
    .filter((f: string) => f.endsWith(".mp4"))
    .map(async (f: string) => {
      try {
        const s = await stat(join(RECORDINGS_DIR, f))
        const size = s.size
        const valid = size >= 1000
        const match = f.match(/person_(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})_\d/)
        const date = match ? `${match[1]}-${match[2]}-${match[3]}` : "--"
        const time = match ? `${match[4]}:${match[5]}:${match[6]}` : "--"
        return { filename: f, date, time, size, valid } as RecordingItem
      } catch {
        return null
      }
    })

  const results = (await Promise.all(files)).filter(Boolean) as RecordingItem[]
  results.sort((a, b) => b.filename.localeCompare(a.filename))

  return NextResponse.json(results.slice(0, 50))
}
