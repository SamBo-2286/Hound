import { NextResponse } from "next/server"

export async function GET() {
  const { exec } = await import("child_process")
  const prom = (cmd: string) =>
    new Promise<string>((resolve) => exec(cmd, (_err, stdout) => resolve(stdout.trim())))

  const [
    mjpegStatus,
    nextjsStatus,
    voiceBridgeStatus,
    detectorStatus,
    wakeWordStatus,
    whisperStatus,
    ttsStatus,
    bodyModelStatus,
  ] = await Promise.all([
    prom("systemctl --user is-active hound-mjpeg"),
    prom("systemctl --user is-active hound-next"),
    prom("systemctl --user is-active hound-voice-bridge"),
    prom("systemctl --user is-active detector"),
    prom("systemctl --user is-active hound-wake-word"),
    prom("systemctl --user is-active hound-whisper"),
    prom("systemctl --user is-active hound-tts"),
    prom("systemctl --user is-active hound-body-model"),
  ])

  const [feedBytes, ffmpegCount, loadavg, staleFiles] = await Promise.all([
    prom("curl -s http://127.0.0.1:8084/ 2>/dev/null | wc -c"),
    prom("pgrep -c ffmpeg 2>/dev/null || echo 0"),
    prom("cat /proc/loadavg"),
    prom("ls /opt/ollie-body/hound-next/components/*.bak-* 2>/dev/null | tr '\\n' ',' | sed 's/,$//'"),
  ])

  let buildId = "unknown"
  try {
    buildId = (await prom("cat /opt/ollie-body/hound-next/.next/BUILD_ID")).trim()
  } catch {
    buildId = "not-found"
  }

  return NextResponse.json({
    build_id: buildId,
    timestamp: new Date().toISOString(),
    loadavg: loadavg.split(" ")[0],
    services: [
      { name: "hound-next", port: 3000, status: nextjsStatus },
      { name: "hound-voice-bridge", port: 8092, status: voiceBridgeStatus },
      { name: "hound-wake-word", port: null, status: wakeWordStatus },
      { name: "hound-whisper", port: 8090, status: whisperStatus },
      { name: "hound-tts", port: 8091, status: ttsStatus },
      { name: "hound-body-model", port: 8093, status: bodyModelStatus },
      { name: "detector", port: 18765, status: detectorStatus },
      { name: "hound-mjpeg", port: 8084, status: mjpegStatus },
    ],
    camera: {
      feed_bytes: Number(feedBytes) || 0,
      ffmpeg_count: Number(ffmpegCount) || 0,
    },
    stale_files: staleFiles ? staleFiles.split(",") : [],
  })
}
