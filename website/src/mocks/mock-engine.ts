import {
  InferenceError, type ExampleData, type ImagePixels, type InferenceEngine,
  type Mask, type RequestOptions,
} from '../contracts'
import { classes, models } from '../core/catalog'
import { checkRequest, requireModel, validateComparison, validateImage } from '../core/validation'

export type MockOptions = {
  loadStepMs?: number
  inferenceMs?: number
  failAt?: 'load' | 'inference'
  failModelId?: string
}

const example = {
  id: 'synthetic-shape',
  title: 'Synthetic shape',
  width: 240,
  height: 160,
  provenance: 'synthetic',
  credit: 'Procedural SegPilot development fixture',
  hasGroundTruth: true,
} as const

function shapeMask({ width, height }: Pick<ImagePixels, 'width' | 'height'>, offset = 0): Mask {
  const labels = new Uint8Array(width * height)
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const distance = Math.hypot((x / width - 0.5 - offset) / 0.28, (y / height - 0.5) / 0.32)
      labels[y * width + x] = distance < 0.9 ? 0 : distance <= 1.04 ? 2 : 1
    }
  }
  return { width, height, labels }
}

function createExample(): ExampleData {
  const groundTruth = shapeMask(example)
  const rgba = new Uint8ClampedArray(example.width * example.height * 4)
  for (let i = 0; i < groundTruth.labels.length; i++) {
    const color = groundTruth.labels[i] === 1 ? [242, 240, 228] : [164, 120, 87]
    rgba.set([...color, 255], i * 4)
  }
  return { image: { width: example.width, height: example.height, rgba }, groundTruth }
}

function wait(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    function cancel() {
      clearTimeout(timer)
      reject(new InferenceError('CANCELLED', 'The request was cancelled.'))
    }
    const timer = setTimeout(() => {
      signal?.removeEventListener('abort', cancel)
      resolve()
    }, ms)
    if (signal?.aborted) cancel()
    else signal?.addEventListener('abort', cancel, { once: true })
  })
}

export function createMockEngine(config: MockOptions = {}): InferenceEngine {
  const loaded = new Set<string>()
  let disposed = false
  const check = (options?: RequestOptions) => checkRequest(disposed, options?.signal)
  const fails = (phase: MockOptions['failAt'], id: string) =>
    config.failAt === phase && (!config.failModelId || config.failModelId === id)

  const loadModel: InferenceEngine['loadModel'] = async (modelId, options) => {
    check(options)
    requireModel(modelId)
    if (!loaded.has(modelId)) {
      for (const progress of [0, 0.5, 1]) {
        await wait(config.loadStepMs ?? 100, options?.signal)
        check(options)
        options?.onStatus?.({ phase: 'loading', modelId, progress })
      }
      check(options)
      if (fails('load', modelId)) throw new InferenceError('LOAD_FAILED', 'Simulated model load failure.')
      loaded.add(modelId)
    }
    options?.onStatus?.({ phase: 'ready', modelId })
  }

  const segment: InferenceEngine['segment'] = async (image, modelId, options) => {
    check(options)
    validateImage(image)
    await loadModel(modelId, options)
    check(options)
    options?.onStatus?.({ phase: 'running', modelId })
    await wait(config.inferenceMs ?? 160, options?.signal)
    check(options)
    if (fails('inference', modelId)) throw new InferenceError('INFERENCE_FAILED', 'Simulated inference failure.')
    const index = models.findIndex((model) => model.id === modelId)
    const mask = shapeMask(image, index === 0 ? -0.035 : (index % 5) * 0.018)
    options?.onStatus?.({ phase: 'complete', modelId })
    return { engine: 'mock', modelId, mask }
  }

  return {
    kind: 'mock',
    models,
    classes,
    examples: [example],
    loadModel,
    async loadExample(id, options) {
      check(options)
      if (id !== example.id) throw new InferenceError('EXAMPLE_NOT_FOUND', 'Unknown example image.')
      return createExample()
    },
    segment,
    async compare(image, ids, options) {
      check(options)
      validateComparison(ids)
      ids.forEach(requireModel)
      return [await segment(image, ids[0], options), await segment(image, ids[1], options)]
    },
    dispose() {
      disposed = true
      loaded.clear()
    },
  }
}
