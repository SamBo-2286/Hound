"use client"

import { useState } from "react"
import { HoundScreen } from "@/components/hound-screen"
import { ErrorBoundary, ErrorFallback } from "@/components/error-boundary"

export default function Page() {
  const [key, setKey] = useState(0)

  const handleReset = () => setKey((k) => k + 1)

  return (
    <ErrorBoundary fallback={(props) => <ErrorFallback {...props} reset={handleReset} />}>
      <HoundScreen key={key} />
    </ErrorBoundary>
  )
}
