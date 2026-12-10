"use client"

/**
 * Vault Graph — frozen force-directed layout rendered on a 2D canvas.
 * Layout is pre-computed by the brain and stored in graph.json;
 * this component only renders and handles interaction.
 *
 * Zero idle work — no rAF loop, no animation. Redraws only on:
 * fetch update, zoom, pan, hover change, selection, search, theme change, resize.
 */

import { useEffect, useRef, useState, useCallback } from "react"
import { usePollBatch } from "../lib/poll-batch"
import { useHudStateField } from "../components/hound-hud-state"

interface VaultNode {
  id: string
  name: string
  first_line: string
  link_count: number
  x: number
  y: number
  r: number
}

interface VaultLink {
  s: string
  t: string
}

interface VaultGraphData {
  nodes: VaultNode[]
  links: VaultLink[]
  count: number
  ts: number
}

// Bridge payload may lack new fields until Part A is deployed
interface BridgeNode {
  id: string
  name: string
  x?: number
  y?: number
  r?: number
  first_line?: string
  link_count?: number
}

interface BridgeLink {
  s: string
  t: string
}

interface BridgeData {
  nodes: BridgeNode[]
  links: BridgeLink[]
  count: number
  ts: number
}

// --- Theme color reading (called at each redraw — cheap at interaction cadence) ---
function readThemeColors(theme: string): {
  line: string
  shadow: string
  fill: string
  label: string
} {
  const cs = getComputedStyle(document.documentElement)
  return {
    line: cs.getPropertyValue("--hound-red-500").trim() || "#e8232a",
    shadow: cs.getPropertyValue("--hound-red-a50").trim(),
    // Light: solid #f0e9e4; dark: rgba(232,35,42,0.85) — never mix
    fill: theme === "light"
      ? (cs.getPropertyValue("--hound-red-400").trim() || "#f0e9e4")
      : (cs.getPropertyValue("--hound-red-a85").trim() || "rgba(232,35,42,0.85)"),
    label: cs.getPropertyValue("--hound-red-a72").trim(),
  }
}

// --- Fit transform: the base transform that fills panel at zoom 1.0 ---
interface FitTransform {
  zoom: number
  panX: number
  panY: number
}

export function VaultGraph() {
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const containerRef = useRef<HTMLDivElement | null>(null)
  const dataRef = useRef<VaultGraphData | null>(null)
  const tooltipRef = useRef<HTMLDivElement | null>(null)

  // Transform state — fit is the base transform (zoom 1.0), factor is user-zoom [0.3, 8]
  const [factor, setFactor] = useState(1)
  const [panX, setPanX] = useState(0)
  const [panY, setPanY] = useState(0)
  const transformRef = useRef({
    fit: { zoom: 1, panX: 0, panY: 0 } as FitTransform,
    factor: 1,
    panX: 0,
    panY: 0,
  })
  const fittedRef = useRef(false)

  // Hover / selection
  const [hoveredNode, setHoveredNode] = useState<VaultNode | null>(null)
  const [selectedNode, setSelectedNode] = useState<VaultNode | null>(null)

  // Search
  const [searchActive, setSearchActive] = useState(false)
  const [searchText, setSearchText] = useState("")
  const searchInputRef = useRef<HTMLInputElement>(null)

  // Fullscreen
  const [isFullscreen, setIsFullscreen] = useState(false)
  const [nodeCount, setNodeCount] = useState(0)

  // Theme subscription — redraw when theme changes
  const theme = useHudStateField(["theme"], (s) => s.theme)

  // Compute fit-to-view (returns the fit transform; does NOT clamp to [0.3,8])
  const computeFit = useCallback((data: VaultGraphData): FitTransform | null => {
    if (data.nodes.length === 0) return null

    const canvas = canvasRef.current
    if (!canvas) return null
    const parent = canvas.parentElement
    if (!parent) return null

    const W = parent.getBoundingClientRect().width
    const H = parent.getBoundingClientRect().height

    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity
    for (const n of data.nodes) {
      if (n.x < minX) minX = n.x
      if (n.y < minY) minY = n.y
      if (n.x > maxX) maxX = n.x
      if (n.y > maxY) maxY = n.y
    }

    const contentW = maxX - minX
    const contentH = maxY - minY
    const padding = 0.96

    let fitZoom = 1
    if (contentW > 0 || contentH > 0) {
      fitZoom = Math.min(W / (contentW / padding), H / (contentH / padding))
    }

    const cx = (minX + maxX) / 2
    const cy = (minY + maxY) / 2

    return {
      zoom: fitZoom,
      panX: W / 2 - cx * fitZoom,
      panY: H / 2 - cy * fitZoom,
    }
  }, [])

  // Adopt fit into default view (factor=1, pan=fit pan).
  // Only if currently in default view; otherwise keep user's factor/pan but update fit.
  const computeFitAndAdoptDefault = useCallback((force = false) => {
    const data = dataRef.current
    if (!data || data.nodes.length === 0) return

    const fit = computeFit(data)
    if (!fit) return

    const t = transformRef.current
    const wasDefault = t.factor === 1 &&
      Math.abs(t.panX - t.fit.panX) < 1 &&
      Math.abs(t.panY - t.fit.panY) < 1

    t.fit = fit

    if (force || wasDefault) {
      t.factor = 1
      t.panX = fit.panX
      t.panY = fit.panY
    }
    // else: keep user's factor and pan, fit is updated for redraw use

    setFactor(t.factor)
    setPanX(t.panX)
    setPanY(t.panY)
  }, [computeFit])

  // Core redraw function — called on any state change
  const redraw = useCallback(() => {
    const data = dataRef.current
    if (!data) return

    const canvas = canvasRef.current
    if (!canvas) return
    const parent = canvas.parentElement
    if (!parent) return

    const rect = parent.getBoundingClientRect()
    const dpr = window.devicePixelRatio || 1

    // Resize canvas if dimensions changed
    if (Math.abs(canvas.width - rect.width * dpr) > 1 || Math.abs(canvas.height - rect.height * dpr) > 1) {
      canvas.width = Math.max(1, Math.round(rect.width * dpr))
      canvas.height = Math.max(1, Math.round(rect.height * dpr))
      canvas.style.width = rect.width + "px"
      canvas.style.height = rect.height + "px"
    }

    const ctx = canvas.getContext("2d")
    if (!ctx) return

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    const W = canvas.width / dpr
    const H = canvas.height / dpr
    ctx.clearRect(0, 0, W, H)

    const t = transformRef.current
    const absZoom = t.fit.zoom * t.factor
    ctx.save()
    ctx.translate(t.panX, t.panY)
    ctx.scale(absZoom, absZoom)

    const colors = readThemeColors(theme)
    const nodes = data.nodes
    const links = data.links

    // Build lookups
    const byId = new Map(nodes.map((n) => [n.id, n]))
    const activeId = hoveredNode?.id || selectedNode?.id || null

    // Label visibility threshold — test against factor, not absolute zoom
    const sortedByLink = [...nodes].sort((a, b) => b.link_count - a.link_count)
    const top5pct = Math.ceil(nodes.length * 0.05)
    const top30pct = Math.ceil(nodes.length * 0.30)

    let thresholdLinkCount = 0
    if (t.factor < 1.5) {
      thresholdLinkCount = sortedByLink.length > top5pct ? sortedByLink[top5pct - 1].link_count : 0
    } else if (t.factor < 3) {
      thresholdLinkCount = sortedByLink.length > top30pct ? sortedByLink[top30pct - 1].link_count : 0
    } else {
      thresholdLinkCount = -1 // all
    }

    // Live search highlighting
    const searchMatch = searchText.trim().toLowerCase()

    // Draw edges (deduped to avoid drawing mutual links twice)
    const drawn = new Set<string>()
    for (const link of links) {
      const pairKey = link.s < link.t ? `${link.s}:${link.t}` : `${link.t}:${link.s}`
      if (drawn.has(pairKey)) continue
      drawn.add(pairKey)

      const a = byId.get(link.s)
      const b = byId.get(link.t)
      if (!a || !b) continue

      let alpha = 0.25
      if (activeId) {
        alpha = link.s === activeId || link.t === activeId ? 0.9 : 0.08
      }

      ctx.globalAlpha = alpha
      ctx.strokeStyle = colors.line
      ctx.lineWidth = 0.7 / t.fit.zoom // spec px at factor 1 → 0.7; scaled by factor
      ctx.beginPath()
      ctx.moveTo(a.x, a.y)
      ctx.lineTo(b.x, b.y)
      ctx.stroke()
    }

    // Node alpha reset: start at 1 before node loop
    ctx.globalAlpha = 1

    // Draw nodes
    for (const n of nodes) {
      ctx.shadowBlur = 7
      ctx.shadowColor = colors.shadow
      ctx.fillStyle = colors.fill
      ctx.beginPath()
      ctx.arc(n.x, n.y, n.r / t.fit.zoom, 0, Math.PI * 2) // spec px at factor 1
      ctx.fill()
      ctx.shadowBlur = 0
    }

    // Draw labels — spec px at factor 1, scaled by factor
    ctx.font = `${10 / t.fit.zoom}px monospace`

    for (const n of nodes) {
      // The hovered/selected node's name is shown by the DOM tooltip
      // (title + first line); the canvas label is only for the zoom band
      // and search matches.
      let showLabel = false

      // Live search: always show labels for matches, at full opacity
      if (searchMatch && n.name.toLowerCase().includes(searchMatch)) {
        showLabel = true
      }

      // Zoom bands — per factor
      if (!showLabel && thresholdLinkCount >= 0) {
        showLabel = n.link_count >= thresholdLinkCount
      }
      // "all" band: thresholdLinkCount === -1, link counts >= 0 always pass

      if (!showLabel) continue

      ctx.globalAlpha = 1
      ctx.fillStyle = colors.label
      const label = n.name.length > 28 ? n.name.slice(0, 28) + "\u2026" : n.name
      ctx.fillText(label, n.x + (n.r + 3) / t.fit.zoom, n.y) // 3 spec px past edge
    }

    ctx.globalAlpha = 1
    ctx.restore()
  }, [hoveredNode, selectedNode, theme, searchText])

  // Keep a ref to the latest redraw for fetch-update calls
  const redrawRef = useRef<() => void>(redraw)
  useEffect(() => {
    redrawRef.current = redraw
  }, [redraw])

  // Redraw effect
  useEffect(() => {
    redraw()
  }, [redraw])

  // Resize observer
  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const ro = new ResizeObserver(() => {
      const data = dataRef.current
      if (data) computeFitAndAdoptDefault()
      redraw()
    })
    ro.observe(canvas.parentElement!)
    return () => ro.disconnect()
  }, [redraw, computeFitAndAdoptDefault])

  // Fetch data
  const fetchGraphFn = useCallback(async () => {
    try {
      const r = await fetch("/api/vault-graph", { cache: "no-store" })
      if (!r.ok) throw 0
      const data: BridgeData = await r.json()

      // Defensive: skip nodes lacking x/y
      const validNodes: VaultNode[] = data.nodes
        .filter((n) => n.x !== undefined && n.y !== undefined)
        .map((n) => ({
          id: n.id,
          name: n.name,
          first_line: n.first_line || "",
          link_count: n.link_count || 0,
          x: n.x!,
          y: n.y!,
          r: n.r || 2,
        }))

      const links = (data.links || []).filter((l) => {
        const byId = new Map(validNodes.map((n) => [n.id, n]))
        return byId.has(l.s) && byId.has(l.t)
      })

      const prevTs = dataRef.current?.ts
      dataRef.current = {
        nodes: validNodes,
        links,
        count: validNodes.length,
        ts: data.ts,
      }
      setNodeCount(validNodes.length)

      // On first load or data changed, apply default view
      if (validNodes.length > 0) {
        computeFitAndAdoptDefault()
        if (prevTs === undefined || prevTs !== data.ts) {
          // Fetch update with new data — redraw
          redrawRef.current()
        }
      }
    } catch {
      // Keep last good data on transient failures
      if (!dataRef.current) setNodeCount(0)
    }
  }, [computeFitAndAdoptDefault])

  usePollBatch(60000, fetchGraphFn)

  useEffect(() => {
    fetchGraphFn()
  }, [fetchGraphFn])

  // First-fetch fit: compute and apply
  useEffect(() => {
    if (fittedRef.current) return
    const data = dataRef.current
    if (!data || data.nodes.length === 0) return
    computeFitAndAdoptDefault()
    fittedRef.current = true
  }, [computeFitAndAdoptDefault])

  // Wheel zoom toward cursor — factor-based
  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return

    const onWheel = (e: WheelEvent) => {
      e.preventDefault()
      const rect = canvas.getBoundingClientRect()
      const mx = e.clientX - rect.left
      const my = e.clientY - rect.top

      const t = transformRef.current
      const oldFactor = t.factor
      const delta = e.deltaY > 0 ? 0.9 : 1.1
      const newFactor = Math.max(0.3, Math.min(8, oldFactor * delta))

      // Cursor-anchor math with absolute zooms
      const absOld = t.fit.zoom * oldFactor
      const absNew = t.fit.zoom * newFactor
      const scale = absNew / absOld
      t.panX = mx - scale * (mx - t.panX)
      t.panY = my - scale * (my - t.panY)
      t.factor = newFactor

      setFactor(t.factor)
      setPanX(t.panX)
      setPanY(t.panY)
      redraw()
    }

    canvas.addEventListener("wheel", onWheel, { passive: false })
    return () => canvas.removeEventListener("wheel", onWheel)
  }, [redraw])

  // Drag to pan
  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return

    let dragging = false
    let dragStartX = 0, dragStartY = 0
    let panStartX = 0, panStartY = 0

    const onMouseDown = (e: MouseEvent) => {
      if (e.button !== 0) return
      dragging = true
      dragStartX = e.clientX
      dragStartY = e.clientY
      panStartX = transformRef.current.panX
      panStartY = transformRef.current.panY
      canvas.style.cursor = "grabbing"
    }

    const onMouseMove = (e: MouseEvent) => {
      if (!dragging) return
      transformRef.current.panX = panStartX + (e.clientX - dragStartX)
      transformRef.current.panY = panStartY + (e.clientY - dragStartY)
      setPanX(transformRef.current.panX)
      setPanY(transformRef.current.panY)
      redraw()
    }

    const onMouseUp = () => {
      dragging = false
      canvas.style.cursor = ""
    }

    canvas.addEventListener("mousedown", onMouseDown)
    window.addEventListener("mousemove", onMouseMove)
    window.addEventListener("mouseup", onMouseUp)
    return () => {
      canvas.removeEventListener("mousedown", onMouseDown)
      window.removeEventListener("mousemove", onMouseMove)
      window.removeEventListener("mouseup", onMouseUp)
    }
  }, [redraw])

  // Hover detection — per-node hit test in screen space
  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return

    const onMouseMove = (e: MouseEvent) => {
      const data = dataRef.current
      if (!data) return

      const rect = canvas.getBoundingClientRect()
      const mx = e.clientX - rect.left
      const my = e.clientY - rect.top

      const t = transformRef.current
      const absZoom = t.fit.zoom * t.factor

      let nearest: VaultNode | null = null
      let nearestDist = Infinity

      for (const n of data.nodes) {
        // Screen-space position
        const sx = n.x * absZoom + t.panX
        const sy = n.y * absZoom + t.panY
        const dx = sx - mx
        const dy = sy - my
        const dist = Math.sqrt(dx * dx + dy * dy)
        const maxDist = Math.max(8, n.r * factor + 4) // screen px, per-node
        if (dist < nearestDist && dist <= maxDist) {
          nearestDist = dist
          nearest = n
        }
      }

      if (nearest !== hoveredNode) {
        setHoveredNode(nearest)
      }

      // Update tooltip position
      if (nearest && tooltipRef.current) {
        const tooltip = tooltipRef.current
        const tooltipW = Math.min(240, rect.width - 20)
        let left = mx + 12
        let top = my + 12
        if (left + tooltipW > rect.width) left = mx - tooltipW - 12
        if (top + tooltip.offsetHeight > rect.height) top = my - tooltip.offsetHeight - 12

        tooltip.style.left = left + "px"
        tooltip.style.top = top + "px"
        tooltip.style.maxWidth = tooltipW + "px"
      }
    }

    canvas.addEventListener("mousemove", onMouseMove)
    return () => canvas.removeEventListener("mousemove", onMouseMove)
  }, [hoveredNode, factor])

  // Click to select / deselect — per-node hit test
  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return

    const onClick = (e: MouseEvent) => {
      const data = dataRef.current
      if (!data) return

      const rect = canvas.getBoundingClientRect()
      const mx = e.clientX - rect.left
      const my = e.clientY - rect.top

      const t = transformRef.current
      const absZoom = t.fit.zoom * t.factor

      // Collect all hittable nodes, pick nearest
      let candidates: { node: VaultNode; dist: number }[] = []
      for (const n of data.nodes) {
        const sx = n.x * absZoom + t.panX
        const sy = n.y * absZoom + t.panY
        const dx = sx - mx
        const dy = sy - my
        const dist = Math.sqrt(dx * dx + dy * dy)
        const maxDist = Math.max(8, n.r * factor + 4)
        if (dist <= maxDist) {
          candidates.push({ node: n, dist })
        }
      }
      candidates.sort((a, b) => a.dist - b.dist)
      const clicked = candidates.length > 0 ? candidates[0].node : null

      if (clicked) {
        setSelectedNode(clicked)
      } else if (selectedNode) {
        setSelectedNode(null)
      }
    }

    canvas.addEventListener("click", onClick)
    return () => canvas.removeEventListener("click", onClick)
  }, [selectedNode, factor])

  // Esc to deselect
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setSelectedNode(null)
      }
    }
    window.addEventListener("keydown", onKey)
    return () => window.removeEventListener("keydown", onKey)
  }, [])

  // Reset view — back to factor=1, pan=fit
  const handleReset = useCallback(() => {
    setSelectedNode(null)
    setHoveredNode(null)
    const data = dataRef.current
    if (!data || data.nodes.length === 0) return
    const fit = computeFit(data)
    if (!fit) return
    const t = transformRef.current
    t.fit = fit
    t.factor = 1
    t.panX = fit.panX
    t.panY = fit.panY
    setFactor(1)
    setPanX(t.panX)
    setPanY(t.panY)
    redraw()
  }, [computeFit, redraw])

  // Search center + zoom — factor-based
  const handleSearchEnter = useCallback(() => {
    if (!searchText.trim()) {
      setSearchActive(false)
      return
    }
    const data = dataRef.current
    if (!data) return

    const matches = data.nodes.filter((n) =>
      n.name.toLowerCase().includes(searchText.toLowerCase())
    )
    if (matches.length === 0) return

    const best = matches.reduce((a, b) => a.link_count > b.link_count ? a : b)
    const canvas = canvasRef.current
    if (!canvas || !canvas.parentElement) return

    const W = canvas.parentElement.getBoundingClientRect().width
    const H = canvas.parentElement.getBoundingClientRect().height
    const targetFactor = 2

    const t = transformRef.current
    t.factor = targetFactor
    t.panX = W / 2 - best.x * t.fit.zoom * targetFactor
    t.panY = H / 2 - best.y * t.fit.zoom * targetFactor

    setFactor(t.factor)
    setPanX(t.panX)
    setPanY(t.panY)
    setSearchActive(false)
    redraw()
  }, [searchText, redraw])

  // Fullscreen
  const handleFullscreen = useCallback(() => {
    const container = containerRef.current
    if (!container) return

    if (!document.fullscreenElement) {
      container.requestFullscreen()
    } else {
      document.exitFullscreen()
    }
  }, [])

  useEffect(() => {
    const onChange = () => {
      setIsFullscreen(!!document.fullscreenElement)
      setTimeout(() => {
        // Fullscreen transitions change the viewport: re-adopt the default view
        // (factor=1, pan=fit) so the graph is fitted to the new surface. Keeping
        // the old factor/pan leaves the graph off-canvas (blank) because pan is
        // a screen coordinate of the previous viewport.
        computeFitAndAdoptDefault(true)
        redraw()
      }, 50)
    }
    document.addEventListener("fullscreenchange", onChange)
    return () => document.removeEventListener("fullscreenchange", onChange)
  }, [redraw, computeFitAndAdoptDefault])

  // Focus search input on activate
  useEffect(() => {
    if (searchActive && searchInputRef.current) {
      searchInputRef.current.focus()
    }
  }, [searchActive])

  return (
    <div ref={containerRef} className="absolute inset-0">
      <canvas
        ref={canvasRef}
        aria-label="vault-graph-corrections-v1"
        style={{ width: "100%", height: "100%", display: "block", cursor: "default" }}
      />

      {/* Note count — top-left */}
      {nodeCount > 0 && (
        <div
          style={{
            position: "absolute",
            left: "4%",
            top: "2.5%",
            fontSize: "clamp(7px, 0.6cqw, 10px)",
            color: "var(--hound-red-a50, rgba(232,35,42,0.5))",
            letterSpacing: "0.05em",
          }}
        >
          {nodeCount} NODES
        </div>
      )}

      {/* Title — top center */}
      {nodeCount > 0 && (
        <div
          style={{
            position: "absolute",
            left: "50%",
            top: "2.5%",
            transform: "translateX(-50%)",
            fontSize: "clamp(7px, 0.6cqw, 10px)",
            color: "var(--hound-red-a50, rgba(232,35,42,0.5))",
            letterSpacing: "0.05em",
          }}
        >
          Graph view
        </div>
      )}

      {/* Corner controls — top-right */}
      {nodeCount > 0 && (
        <div style={{ position: "absolute", right: "4%", top: "2.5%", display: "flex", gap: "4px" }}>
          <button onClick={handleReset}
            style={{ background: "var(--hound-bg-subtle, #1a1a1a)", border: "1px solid var(--border, #333)", color: "var(--foreground, #ccc)", fontSize: "9px", padding: "2px 6px", cursor: "pointer", borderRadius: "2px" }}
            title="Reset view">Reset</button>
          <button onClick={() => { setSearchActive((v) => !v); if (!searchActive) setSearchText("") }}
            style={{ background: "var(--hound-bg-subtle, #1a1a1a)", border: "1px solid var(--border, #333)", color: searchActive ? "var(--hound-red-500, #e8232a)" : "var(--foreground, #ccc)", fontSize: "9px", padding: "2px 6px", cursor: "pointer", borderRadius: "2px" }}
            title="Search">{searchActive ? "✕" : "Search"}</button>
          <button onClick={handleFullscreen}
            style={{ background: "var(--hound-bg-subtle, #1a1a1a)", border: "1px solid var(--border, #333)", color: "var(--foreground, #ccc)", fontSize: "9px", padding: "2px 6px", cursor: "pointer", borderRadius: "2px" }}
            title={isFullscreen ? "Exit fullscreen" : "Fullscreen"}>
            {isFullscreen ? "⊡" : "⛶"}
          </button>
        </div>
      )}

      {/* Search input */}
      {searchActive && (
        <div style={{ position: "absolute", right: "4%", top: "calc(2.5% + 24px)" }}>
          <input ref={searchInputRef} type="text" value={searchText}
            onChange={(e) => setSearchText(e.target.value)}
            onKeyDown={(e) => { if (e.key === "Enter") handleSearchEnter(); if (e.key === "Escape") { setSearchActive(false); setSearchText("") } }}
            placeholder="Search notes..."
            style={{ background: "var(--hound-bg-subtle, #1a1a1a)", border: "1px solid var(--border, #333)", color: "var(--foreground, #ccc)", fontSize: "9px", padding: "2px 6px", borderRadius: "2px", width: "140px" }} />
        </div>
      )}

      {/* Hover tooltip */}
      {(hoveredNode || selectedNode) && (
        <div ref={tooltipRef}
          style={{ position: "absolute", left: 0, top: 0, background: "var(--hound-bg-subtle, #1a1a1a)", border: "1px solid var(--border, #333)", borderRadius: "3px", padding: "6px 8px", pointerEvents: "none", zIndex: 10, maxWidth: "240px" }}>
          <div style={{ color: "var(--foreground, #ccc)", fontSize: "10px", fontWeight: "bold", marginBottom: "2px" }}>
            {(hoveredNode || selectedNode)!.name}
          </div>
          {(hoveredNode || selectedNode)!.first_line && (
            <div style={{ color: "var(--muted-foreground, #888)", fontSize: "9px" }}>
              {(hoveredNode || selectedNode)!.first_line}
            </div>
          )}
        </div>
      )}

      {/* Empty state */}
      {nodeCount === 0 && (
        <div style={{ position: "absolute", left: "50%", top: "50%", transform: "translate(-50%, -50%)", fontSize: "11px", color: "rgba(216,75,75,0.35)" }}>
          NO NODES
        </div>
      )}
    </div>
  )
}
