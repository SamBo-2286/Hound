export type ToastType = 'info' | 'success' | 'warning' | 'error'

export interface Toast {
  id: string
  type: ToastType
  message: string
  timestamp: number
}

export const TOAST_DURATION = 10000  // 10 seconds
export const MAX_TOASTS = 3

export function generateId(): string {
  return `toast-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`
}
