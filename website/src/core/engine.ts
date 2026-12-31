import type { InferenceEngine } from '../contracts'
import { createRealEngine } from './real-engine'

export async function createEngine(): Promise<InferenceEngine> {
  if (import.meta.env.DEV && import.meta.env.VITE_SEGPILOT_ENGINE === 'mock') {
    const { createMockEngine } = await import('../mocks/mock-engine')
    return createMockEngine()
  }
  return createRealEngine()
}
