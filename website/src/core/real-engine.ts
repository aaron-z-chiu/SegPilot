import {
  InferenceError, type InferenceEngine, type ImagePixels, type ModelInfo, type RequestOptions,
  type SegmentationResult,
} from '../contracts'
import { classes, models } from './catalog'
import { examples, readExample } from './examples'
import { alignMask, classify, preprocess } from './preprocess'
import { checkRequest, requireModel, validateComparison } from './validation'
import type { WebSession } from './web-runtime'

type ReadyArtifact = Extract<ModelInfo['artifact'], { status: 'ready' }>

async function downloadModel(artifact: ReadyArtifact, signal: AbortSignal, progress: (ratio: number) => void) {
  const url = new URL(import.meta.env.BASE_URL + artifact.url, location.origin)
  if (url.origin !== location.origin) throw new Error('Model assets must be served from the project origin.')
  const response = await fetch(url, { signal, credentials: 'same-origin' })
  if (!response.ok || !response.body) throw new Error('The model file could not be downloaded.')
  const bytes = new Uint8Array(artifact.bytes)
  const reader = response.body.getReader()
  let offset = 0
  try {
    for (;;) {
      const { value, done } = await reader.read()
      if (done) break
      if (offset + value.byteLength > bytes.length) throw new Error('Unexpected model size.')
      bytes.set(value, offset)
      offset += value.byteLength
      progress(offset / bytes.length)
    }
  } finally {
    await reader.cancel()
    reader.releaseLock()
  }
  if (offset !== bytes.length) throw new Error('Incomplete model file.')
  const digest = await crypto.subtle.digest('SHA-256', bytes)
  const hash = Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, '0')).join('')
  if (hash !== artifact.sha256) throw new Error('Model checksum does not match the manifest.')
  return bytes
}

export function createRealEngine(): InferenceEngine {
  const sessions = new Map<string, WebSession>()
  const lifetime = new AbortController()
  const check = (signal?: AbortSignal) => checkRequest(lifetime.signal.aborted, signal)
  const combined = (signal?: AbortSignal) =>
    signal ? AbortSignal.any([signal, lifetime.signal]) : lifetime.signal
  // Serialized session work keeps live models bounded and avoids releasing an active session.
  let tail: Promise<unknown> = Promise.resolve()
  function queue<T>(work: () => Promise<T>, signal?: AbortSignal): Promise<T> {
    const next = tail.then(() => { check(signal); return work() })
    tail = next.catch(() => undefined)
    return next
  }

  async function getSession(modelId: string, options?: RequestOptions): Promise<WebSession> {
    check(options?.signal)
    const model = requireModel(modelId)
    if (model.artifact.status !== 'ready') {
      throw new InferenceError('MODEL_UNAVAILABLE', 'This model has no validated browser export.')
    }
    let session = sessions.get(modelId)
    if (session) {
      sessions.delete(modelId)
    } else {
      try {
        options?.onStatus?.({ phase: 'loading', modelId, progress: 0 })
        const bytes = await downloadModel(model.artifact, combined(options?.signal), (progress) =>
          options?.onStatus?.({ phase: 'loading', modelId, progress }),
        )
        check(options?.signal)
        if (sessions.size >= 2) {
          const [oldest, idle] = sessions.entries().next().value!
          sessions.delete(oldest)
          await idle.release()
        }
        const { initWasm } = await import('./web-runtime')
        check(options?.signal)
        session = await initWasm(bytes)
        try { check(options?.signal) }
        catch (error) { await session.release(); throw error }
      } catch (cause) {
        check(options?.signal)
        const reason = cause instanceof Error ? cause.message : 'Unknown model load error.'
        throw new InferenceError('LOAD_FAILED', `Could not initialize this model. ${reason}`)
      }
    }
    sessions.set(modelId, session)
    options?.onStatus?.({ phase: 'ready', modelId })
    return session
  }

  async function predict(image: ImagePixels, tensor: Float32Array, modelId: string, options?: RequestOptions): Promise<SegmentationResult> {
    const session = await getSession(modelId, options)
    check(options?.signal)
    options?.onStatus?.({ phase: 'running', modelId })
    try {
      const { runWasm } = await import('./web-runtime')
      check(options?.signal)
      const logits = await runWasm(session, tensor)
      check(options?.signal)
      const mask = alignMask(classify(logits), image.width, image.height)
      options?.onStatus?.({ phase: 'complete', modelId })
      return { engine: 'real', modelId, mask }
    } catch (cause) {
      check(options?.signal)
      const reason = cause instanceof Error ? cause.message : 'Unknown inference error.'
      throw new InferenceError('INFERENCE_FAILED', `Segmentation did not finish. ${reason}`)
    }
  }

  return {
    kind: 'real',
    models,
    examples,
    classes,
    loadModel(modelId, options) {
      return queue(async () => { await getSession(modelId, options) }, options?.signal)
    },
    async loadExample(id, options) {
      check(options?.signal)
      try {
        const data = await readExample(id, combined(options?.signal))
        check(options?.signal)
        return data
      } catch (cause) {
        check(options?.signal)
        if (cause instanceof InferenceError) throw cause
        throw new InferenceError('LOAD_FAILED', 'Could not decode this example and its trimap.')
      }
    },
    segment(image, id, options) {
      return queue(() => predict(image, preprocess(image), id, options), options?.signal)
    },
    compare(image, ids, options) {
      return queue(async () => {
        validateComparison(ids)
        ids.forEach(requireModel)
        const tensor = preprocess(image)
        return [await predict(image, tensor, ids[0], options), await predict(image, tensor, ids[1], options)]
      }, options?.signal)
    },
    dispose() {
      if (lifetime.signal.aborted) return
      lifetime.abort()
      tail = tail.then(async () => {
        const idle = [...sessions.values()]
        sessions.clear()
        await Promise.allSettled(idle.map((session) => session.release()))
      })
    },
  }
}
