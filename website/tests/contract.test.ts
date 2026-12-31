import { describe, expect, it } from 'vitest'
import type { EngineStatus, InferenceEngine } from '../src/contracts'
import { defaultComparison } from '../src/core/catalog'
import { createRealEngine } from '../src/core/real-engine'
import { createMockEngine } from '../src/mocks/mock-engine'

const mock = (failAt?: 'load' | 'inference'): InferenceEngine =>
  createMockEngine({ loadStepMs: 0, inferenceMs: 0, failAt })

describe('the browser inference contract', () => {
  it('returns two ordered and explicitly simulated masks at the source image size', async () => {
    const engine = mock()
    const { image, groundTruth } = await engine.loadExample(engine.examples[0].id)
    const status: EngineStatus[] = []
    const results = await engine.compare(image, defaultComparison, { onStatus: (event) => status.push(event) })
    expect(engine.models).toHaveLength(16)
    expect(results.map((result) => result.modelId)).toEqual([...defaultComparison])
    for (const { mask, engine: origin } of results) {
      expect(origin).toBe('mock')
      expect([mask.width, mask.height, mask.labels.length]).toEqual([image.width, image.height, groundTruth?.labels.length])
      expect(new Set(mask.labels)).toEqual(new Set([0, 1, 2]))
    }
    expect(results[0].mask.labels).not.toEqual(results[1].mask.labels)
    expect(status.filter(({ phase }) => phase === 'complete')).toHaveLength(2)
    const cached: EngineStatus[] = []
    await engine.loadModel(defaultComparison[0], { onStatus: (event) => cached.push(event) })
    expect(cached.map(({ phase }) => phase)).toEqual(['ready'])
    engine.dispose()
    await expect(engine.loadModel(defaultComparison[0])).rejects.toMatchObject({ code: 'DISPOSED' })
  })

  it('handles cancellation and configurable failures through typed errors', async () => {
    const controller = new AbortController()
    const engine = mock()
    const pending = engine.loadModel(defaultComparison[0], { signal: controller.signal })
    controller.abort()
    await expect(pending).rejects.toMatchObject({ code: 'CANCELLED' })
    await expect(mock('load').loadModel(defaultComparison[0])).rejects.toMatchObject({ code: 'LOAD_FAILED' })
    const inference = mock('inference')
    const { image } = await inference.loadExample(inference.examples[0].id)
    await expect(inference.segment(image, defaultComparison[0])).rejects.toMatchObject({ code: 'INFERENCE_FAILED' })
    await expect(engine.compare(image, [defaultComparison[0], defaultComparison[0]])).rejects.toMatchObject({ code: 'INVALID_COMPARISON' })
  })

  it('exposes the real inventory and handles cancellation and disposal before downloading', async () => {
    const engine = createRealEngine()
    expect(engine.kind).toBe('real')
    expect(engine.models).toHaveLength(16)
    expect(engine.models.every(({ artifact }) => artifact.status === 'ready')).toBe(true)
    expect(engine.examples).toHaveLength(4)
    expect(engine.examples[0]).toMatchObject({ id: 'tabby-cat-photo', hasGroundTruth: false })
    expect(engine.examples.filter((item) => item.hasGroundTruth)).toHaveLength(2)
    const controller = new AbortController()
    controller.abort()
    await expect(engine.loadModel(defaultComparison[0], { signal: controller.signal })).rejects.toMatchObject({ code: 'CANCELLED' })
    engine.dispose()
    await expect(engine.loadModel(defaultComparison[0])).rejects.toMatchObject({ code: 'DISPOSED' })
  })
})
