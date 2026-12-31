import { useEffect, useRef, useState } from 'react'
import type { EngineStatus, ExampleData, ImagePixels, InferenceEngine, Mask, SegmentationResult } from '../contracts'
import { defaultComparison, modelLabel } from '../core/catalog'
import { validateImage } from '../core/validation'
import type { MockOptions } from '../mocks/mock-engine'

async function decode(file: File): Promise<ImagePixels> {
  const bitmap = await createImageBitmap(file, { imageOrientation: 'from-image' })
  try {
    const { width, height } = bitmap
    if (width * height > 16_000_000) throw new Error('Choose an image under 16 megapixels.')
    const canvas = document.createElement('canvas')
    canvas.width = width
    canvas.height = height
    const context = canvas.getContext('2d', { alpha: false })!
    context.fillStyle = '#fff'
    context.fillRect(0, 0, width, height)
    context.drawImage(bitmap, 0, 0)
    const image = { width, height, rgba: context.getImageData(0, 0, width, height).data }
    validateImage(image)
    return image
  } finally {
    bitmap.close()
  }
}

function Panel({ image, mask, engine, opacity, title }: {
  image: ImagePixels
  mask?: Mask
  engine: InferenceEngine
  opacity: number
  title: string
}) {
  const canvas = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const context = canvas.current?.getContext('2d')
    if (!context) return
    const rgba = new Uint8ClampedArray(image.rgba)
    if (mask) {
      for (let i = 0; i < mask.labels.length; i++) {
        const color = engine.classes[mask.labels[i]].rgb
        for (let channel = 0; channel < 3; channel++) {
          rgba[i * 4 + channel] = rgba[i * 4 + channel] * (1 - opacity) + color[channel] * opacity
        }
      }
    }
    context.putImageData(new ImageData(rgba, image.width, image.height), 0, 0)
  }, [image, mask, engine, opacity])
  return <figure>
    <canvas ref={canvas} width={image.width} height={image.height} aria-label={title} />
    <figcaption>{title}</figcaption>
    {mask && <button type="button" onClick={() => {
      canvas.current?.toBlob((blob) => {
        if (!blob) return
        const link = document.createElement('a')
        link.href = URL.createObjectURL(blob)
        link.download = engine.kind === 'mock' ? 'segpilot-simulated.png' : 'segpilot-overlay.png'
        link.click()
        setTimeout(() => URL.revokeObjectURL(link.href), 1000)
      })
    }}>Download PNG</button>}
  </figure>
}

export function ContractHarness({ engine }: { engine: InferenceEngine }) {
  const [sample, setSample] = useState<ExampleData>()
  const [mode, setMode] = useState('compare')
  const [first, setFirst] = useState<string>(defaultComparison[0])
  const [second, setSecond] = useState<string>(defaultComparison[1])
  const [opacity, setOpacity] = useState(0.6)
  const [failure, setFailure] = useState<MockOptions['failAt']>()
  const [slow, setSlow] = useState(false)
  const [results, setResults] = useState<readonly SegmentationResult[]>([])
  const [status, setStatus] = useState<EngineStatus>()
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const request = useRef<AbortController>(undefined)
  useEffect(() => () => request.current?.abort(), [])
  const isMock = import.meta.env.DEV && engine.kind === 'mock'
  const canRun = isMock || engine.models.some(({ artifact }) => artifact.status === 'ready')

  async function replaceImage(load: () => Promise<ExampleData>) {
    setBusy(true)
    setError('')
    setResults([])
    setStatus(undefined)
    setSample(undefined)
    try { setSample(await load()) }
    catch (reason) { setError(reason instanceof Error ? reason.message : 'Could not load the image.') }
    finally { setBusy(false) }
  }

  async function run() {
    if (!sample || request.current) return
    const controller = new AbortController()
    request.current = controller
    let simulated: InferenceEngine | undefined
    setBusy(true)
    setError('')
    setResults([])
    setStatus(undefined)
    const options = { signal: controller.signal, onStatus: setStatus }
    try {
      if (import.meta.env.DEV && isMock && (failure || slow)) {
        const { createMockEngine } = await import('../mocks/mock-engine')
        simulated = createMockEngine({ failAt: failure, loadStepMs: slow ? 500 : undefined })
      }
      const runner = simulated ?? engine
      setResults(mode === 'compare'
        ? await runner.compare(sample.image, [first, second], options)
        : [await runner.segment(sample.image, first, options)])
    } catch (reason) {
      setStatus(undefined)
      setError(reason instanceof Error ? reason.message : 'Inference failed.')
    } finally {
      simulated?.dispose()
      request.current = undefined
      setBusy(false)
    }
  }

  const modelOptions = engine.models.map((model) =>
    <option key={model.id} value={model.id}>{modelLabel(model)}</option>,
  )

  return <section aria-label="Segmentation demonstration">
    <h2>Segmentation demonstration</h2>
    {isMock ? <p><strong>Development only. All displayed masks are simulated.</strong></p>
      : !canRun && <p role="status">The browser models are awaiting export and validation.</p>}
    <p>Images are processed in your browser.</p>
    <fieldset disabled={busy || !canRun}>
      <legend>Image and models</legend>
      <label>Local image <input type="file" accept="image/png,image/jpeg,image/webp"
        onChange={(event) => {
          const file = event.currentTarget.files?.[0]
          if (file) void replaceImage(async () => ({ image: await decode(file) }))
          event.currentTarget.value = ''
        }} /></label>
      {engine.examples.map((example) => <button type="button" key={example.id}
        onClick={() => void replaceImage(() => engine.loadExample(example.id))}>
        Load {example.title.toLowerCase()}
      </button>)}
      <label>Mode <select value={mode} onChange={(event) => setMode(event.target.value)}>
        <option value="single">Single model</option><option value="compare">Side by side</option>
      </select></label>
      <label>Model A <select value={first} onChange={(event) => setFirst(event.target.value)}>{modelOptions}</select></label>
      {mode === 'compare' && <label>Model B <select value={second}
        onChange={(event) => setSecond(event.target.value)}>{modelOptions}</select></label>}
      {isMock && <>
        <label><input type="checkbox" checked={slow} onChange={(event) => setSlow(event.target.checked)} /> Slow loading</label>
        <label>Simulated failure <select value={failure ?? ''} onChange={(event) => {
          const value = event.target.value
          setFailure(value === 'load' || value === 'inference' ? value : undefined)
        }}>
          <option value="">None</option><option value="load">Model load</option><option value="inference">Inference</option>
        </select></label>
      </>}
      <button type="button" disabled={!sample || (mode === 'compare' && first === second)} onClick={() => void run()}>
        Run segmentation
      </button>
    </fieldset>
    {busy && request.current && <button type="button" onClick={() => request.current?.abort()}>Cancel</button>}
    {status && <p role="status">
      {status.modelId} · {status.phase}{status.phase === 'loading' && status.progress !== null
        ? ` ${Math.round(status.progress * 100)}%` : ''}
    </p>}
    {error && <p role="alert">{error}</p>}
    {sample && <>
      <label>Overlay opacity <input type="range" min="0" max="1" step="0.05" value={opacity}
        onChange={(event) => setOpacity(event.target.valueAsNumber)} /></label>
      <ul className="legend" aria-label="Mask classes">
        {engine.classes.map(({ id, label, rgb }) => <li key={id}>
          <span style={{ backgroundColor: `rgb(${rgb.join(',')})` }} />{label}
        </li>)}
      </ul>
      <div className="panels">
        <Panel image={sample.image} engine={engine} opacity={0} title="Input image" />
        {sample.groundTruth && <Panel image={sample.image} mask={sample.groundTruth} engine={engine}
          opacity={opacity} title="Synthetic ground truth" />}
        {results.map((result) => <Panel key={result.modelId} image={sample.image} mask={result.mask} engine={engine}
          opacity={opacity} title={`${result.engine === 'mock' ? 'Simulated: ' : ''}${modelLabel(engine.models.find(({ id }) => id === result.modelId)!)}`} />)}
      </div>
    </>}
  </section>
}
