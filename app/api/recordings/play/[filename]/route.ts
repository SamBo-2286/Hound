import { NextResponse } from "next/server"
import { stat, createReadStream } from "node:fs"
import { join } from "node:path"
import { promises as fsPromises } from "node:fs"
import { Readable } from "node:stream"

const RECORDINGS_DIR = join(process.env.HOME ?? "/home/ollie", ".hound", "recordings")

async function streamToBuffer(stream: NodeJS.ReadableStream): Promise<Buffer> {
  const chunks: Buffer[] = []
  for await (const chunk of stream as AsyncIterable<Buffer>) {
    chunks.push(Buffer.from(chunk))
  }
  return Buffer.concat(chunks)
}

export async function GET(
  _request: Request,
  { params }: { params: Promise<{ filename: string }> }
) {
  const { filename } = await params

  // Security: reject path traversal
  if (filename.includes("..") || filename.includes("/") || filename.includes("\\")) {
    return NextResponse.json({ error: "invalid filename" }, { status: 400 })
  }

  const filePath = join(RECORDINGS_DIR, filename)

  try {
    const s = await fsPromises.stat(filePath)
    if (!s.isFile()) {
      return NextResponse.json({ error: "not found" }, { status: 404 })
    }

    // Reject corrupt/empty clips (< 1000 bytes), matching the list API filter
    if (s.size < 1000) {
      return NextResponse.json({ error: "not found" }, { status: 404 })
    }

    const fileSize = s.size

    // Parse Range header
    const range = _request.headers.get("range")
    if (range) {
      const parts = range.replace(/bytes=/, "").split("-")
      const start = parseInt(parts[0], 10)
      const end = parts[1] ? parseInt(parts[1], 10) : fileSize - 1
      const chunkSize = end - start + 1

      const fileStream = createReadStream(filePath, { start, end })
      const buf = await streamToBuffer(fileStream)
      const headers = new Headers()
      headers.set("Content-Range", `bytes ${start}-${end}/${fileSize}`)
      headers.set("Accept-Ranges", "bytes")
      headers.set("Content-Length", chunkSize.toString())
      headers.set("Content-Type", "video/mp4")

      return new Response(buf, {
        status: 206,
        headers,
      })
    }

    // No range — serve full file
    const fileStream = createReadStream(filePath)
    const buf = await streamToBuffer(fileStream)
    const headers = new Headers()
    headers.set("Content-Length", fileSize.toString())
    headers.set("Content-Type", "video/mp4")
    headers.set("Accept-Ranges", "bytes")

    return new Response(buf, {
      status: 200,
      headers,
    })
  } catch {
    return NextResponse.json({ error: "not found" }, { status: 404 })
  }
}
