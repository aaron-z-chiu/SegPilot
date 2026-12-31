import type { ImagePixels } from '../../src/contracts'
import { defaultComparison, models } from '../../src/core/catalog'
import { preprocess } from '../../src/core/preprocess'
import { createRealEngine } from '../../src/core/real-engine'
import { initWasm, runWasm } from '../../src/core/web-runtime'

function assert(condition: unknown, message: string): asserts condition {
  if (!condition) throw new Error(message)
}
const summary = document.querySelector<HTMLPreElement>('#status')!
const inputs = '/.qa/'
// WASM and native CPU kernels can accumulate FP32 operations differently.
const maxWasmLogitError = 0.005
const minMaskAgreement = 0.9999
async function fetchBytes(url: string) {
  const response = await fetch(url)
  assert(response.ok, `Could not load ${url}`)
  return response.arrayBuffer()
}
function getClass(logits: Float32Array, i: number, pixels: number) {
  const a = logits[i], b = logits[i + pixels], c = logits[i + 2 * pixels]
  return a >= b && a >= c ? 0 : b >= c ? 1 : 2
}
type Fixture = { id: string; width: number; height: number }
async function main() {
  assert(import.meta.env.DEV, 'Use the local Vite development server.')
  const fixtures: Fixture[] = JSON.parse(new TextDecoder().decode(await fetchBytes(inputs + 'inputs.json')))
  const cases = []
  for (const fixture of fixtures) {
    const image: ImagePixels = { ...fixture, rgba: new Uint8ClampedArray(await fetchBytes(inputs + fixture.id + '.rgba')) }
    const py = new Float32Array(await fetchBytes(inputs + fixture.id + '.f32'))
    const browser = preprocess(image)
    assert(browser.length === py.length, 'Tensor shape mismatch')
    assert(browser.every((value, i) => value === py[i]), `Pillow preprocessing differs on ${fixture.id}`)
    cases.push({ ...fixture, image, browser })
  }

  const engine = createRealEngine()
  const fixture = cases.find(({ id }) => id === 'Abyssinian_197')!
  assert(engine.examples.length === 4, 'Expected two real photographs and two controlled illustrations')
  for (const example of engine.examples) {
    const { image, groundTruth } = await engine.loadExample(example.id)
    assert(image.width === example.width && image.height === example.height, 'Example image dimensions differ')
    if (example.hasGroundTruth) {
      assert(groundTruth?.width === image.width && groundTruth.height === image.height, 'Example mask dimensions differ')
      assert(new Set(groundTruth.labels).size === 3, 'Example class mapping mismatch')
    } else {
      assert(groundTruth === undefined, 'Unexpected ground truth on unannotated photograph')
    }
  }
  const timing = []
  try {
    for (const model of models) {
      assert(model.artifact.status === 'ready', 'Missing artifact for ' + model.id)
      summary.textContent = 'Validating ' + model.id
      const start = performance.now()
      const events: string[] = []
      await engine.loadModel(model.id, { onStatus: ({ phase }) => events.push(phase) })
      const coldLoadMs = performance.now() - start
      assert(events.includes('loading') && events.at(-1) === 'ready', 'Expected loading and ready')
      const runStart = performance.now()
      const prediction = await engine.segment(fixture.image, model.id)
      const firstImageMs = performance.now() - runStart
      const warmStart = performance.now()
      const warm = await engine.segment(fixture.image, model.id)
      const warmImageMs = performance.now() - warmStart
      assert(prediction.engine === 'real' && prediction.modelId === model.id, 'Wrong result source')
      assert(prediction.mask.width === fixture.width && prediction.mask.height === fixture.height, 'Unaligned mask dimensions')
      assert(prediction.mask.labels.every((value, i) => value === warm.mask.labels[i]), 'Warm mask differs')

      const session = await initWasm(new Uint8Array(await fetchBytes('/' + model.artifact.url)))
      let maxError = 0, maxMeanError = 0, worstMaskAgreement = 1, sourceMaskAgreement = 0
      try {
        for (const sample of cases) {
          const py = new Float32Array(await fetchBytes(inputs + model.id + '--' + sample.id + '.f32'))
          const logits = await runWasm(session, sample.browser)
          let matches = 0
          let absoluteError = 0
          for (let i = 0; i < py.length; i++) {
            const error = Math.abs(py[i] - logits[i])
            absoluteError += error
            maxError = Math.max(maxError, error)
          }
          maxMeanError = Math.max(maxMeanError, absoluteError / py.length)
          for (let i = 0; i < 65536; i++) {
            if (getClass(py, i, 65536) === getClass(logits, i, 65536)) matches++
          }
          worstMaskAgreement = Math.min(worstMaskAgreement, matches / 65536)
          if (sample.id === fixture.id) {
            let sourceMatches = 0
            for (let y = 0; y < fixture.height; y++) {
              for (let x = 0; x < fixture.width; x++) {
                const source = Math.floor((y + 0.5) * 256 / fixture.height) * 256 +
                  Math.floor((x + 0.5) * 256 / fixture.width)
                if (prediction.mask.labels[y * fixture.width + x] === getClass(py, source, 65536)) sourceMatches++
              }
            }
            sourceMaskAgreement = sourceMatches / (fixture.width * fixture.height)
          }
        }
      } finally { await session.release() }
      timing.push({ id: model.id, bytes: model.artifact.bytes, coldLoadMs, firstImageMs,
        warmImageMs, maxError, maxMeanError, minMaskAgreement: worstMaskAgreement, sourceMaskAgreement })
    }
    const [first, second] = await engine.compare(fixture.image, defaultComparison)
    assert(first.modelId === defaultComparison[0] && second.modelId === defaultComparison[1], 'Comparison order')
    const aborter = new AbortController()
    aborter.abort()
    try {
      await engine.segment(fixture.image, first.modelId, { signal: aborter.signal })
      throw new Error('Expected cancellation')
    } catch (error) {
      assert((error as { code?: string }).code === 'CANCELLED', 'Unexpected abort result')
    }
  } finally { engine.dispose() }
  try {
    await engine.loadModel(defaultComparison[0])
    throw new Error('Expected disposal error')
  } catch (error) {
    assert((error as { code?: string }).code === 'DISPOSED', 'Unexpected disposal result')
  }
  const failures = timing.filter((item) => item.maxError > maxWasmLogitError ||
    item.minMaskAgreement < minMaskAgreement || item.sourceMaskAgreement < minMaskAgreement).map(({ id }) => id)
  summary.textContent = JSON.stringify({
    status: failures.length ? 'failed' : 'passed', failures,
    browser: navigator.userAgent, logicalCores: navigator.hardwareConcurrency,
    crossOriginIsolated, wasmThreads: 1, fixtures: fixtures.map(({ id, width, height }) => ({ id, width, height })),
    preprocessing: 'Float32 exact', models: timing,
  }, null, 2)
}
void main().catch((cause) => { summary.textContent = `FAILED: ${cause.stack ?? cause}` })
