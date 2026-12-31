import { useEffect, useMemo, useRef, useState } from 'react'
import {
  InferenceError,
  type EngineStatus,
  type ExampleData,
  type InferenceEngine,
  type InferenceErrorCode,
  type ModelInfo,
  type SegmentationResult,
} from '../contracts'
import { defaultComparison, modelLabel } from '../core/catalog'
import type { MockOptions } from '../mocks/mock-engine'
import {
  decodeLocalImageFile,
  downloadCompositeComparison,
  type CompositePanelSpec,
} from './imageDecode'
import {
  describeErrorCode,
  formatArtifactBadge,
  formatClassLabel,
  formatMethodName,
  formatOptionLabel,
  formatPercent,
  formatShortVariant,
  formatVariantRule,
  getAvailablePresets,
  groupModelsByCohort,
  isModelRunnable,
  type MaskViewMode,
} from './modelCatalogView'
import { SegmentationCanvas } from './SegmentationCanvas'

type ImageSourceMeta =
  | {
      kind: 'example'
      id: string
      title: string
      credit: string
      provenance: 'synthetic' | 'permitted'
    }
  | {
      kind: 'upload'
      label: string
    }

type ErrorBannerState = {
  code?: InferenceErrorCode
  title: string
  message: string
}

function ModelSpecCard({
  slotLabel,
  model,
  engineKind,
}: {
  slotLabel: string
  model: ModelInfo | undefined
  engineKind: InferenceEngine['kind']
}) {
  if (!model) return null
  const badge = formatArtifactBadge(model, engineKind)
  return (
    <div className="model-spec-card" aria-label={`${slotLabel} checkpoint specification`}>
      <div className="model-spec-top">
        <span className="model-spec-slot">{slotLabel}</span>
        <span className={`artifact-pill artifact-${badge.tone}`}>{badge.label}</span>
      </div>
      <div className="model-spec-title">
        {formatMethodName(model.method)} · {model.labelBudget}% labels · seed {model.seed}
      </div>
      <div className="model-spec-rule">{formatVariantRule(model)}</div>
      <div className="model-spec-split-note">
        Official test split (n = {model.metrics.imageCount.toLocaleString()})
      </div>
      <dl className="model-spec-metrics">
        <div>
          <dt>Selected Ep</dt>
          <dd>
            {model.selectedEpoch}/{model.epochs}
          </dd>
        </div>
        <div>
          <dt title="Three-class mean Intersection over Union on the official test split">
            Test mIoU
          </dt>
          <dd>{formatPercent(model.metrics.meanIoU)}</dd>
        </div>
        <div>
          <dt title="Region IoU on annotated class 2 (Uncertain trimap band)">
            Uncertain IoU
          </dt>
          <dd>{formatPercent(model.metrics.classIoU[2])}</dd>
        </div>
        <div>
          <dt title="Geometric Boundary F1 within 2 px tolerance on foreground contour">
            Contour BF1
          </dt>
          <dd>{formatPercent(model.metrics.boundaryF1)}</dd>
        </div>
      </dl>
    </div>
  )
}

function formatStatusPhase(status: EngineStatus | undefined): string {
  if (!status) return 'Queued'
  switch (status.phase) {
    case 'loading':
      return status.progress !== null
        ? `Initializing model (${Math.round(status.progress * 100)}%)`
        : 'Initializing model…'
    case 'ready':
      return 'Model ready'
    case 'running':
      return 'Running segmentation…'
    case 'complete':
      return 'Complete'
  }
}

export function InteractiveDemo({ engine }: { engine: InferenceEngine }) {
  const [mode, setMode] = useState<'compare' | 'single'>('compare')
  const [firstId, setFirstId] = useState<string>(defaultComparison[0])
  const [secondId, setSecondId] = useState<string>(defaultComparison[1])
  const [sample, setSample] = useState<ExampleData>()
  const [sourceMeta, setSourceMeta] = useState<ImageSourceMeta>()
  const [viewMode, setViewMode] = useState<MaskViewMode>('overlay')
  const [opacity, setOpacity] = useState<number>(0.6)
  const [showGroundTruth, setShowGroundTruth] = useState<boolean>(true)
  const [dragActive, setDragActive] = useState<boolean>(false)

  // Dev-only simulation diagnostic options
  const [slowLoad, setSlowLoad] = useState<boolean>(false)
  const [simulatedFailure, setSimulatedFailure] = useState<MockOptions['failAt']>()

  // Request & execution states
  const [results, setResults] = useState<readonly SegmentationResult[]>([])
  const [statuses, setStatuses] = useState<Record<string, EngineStatus>>({})
  const [notice, setNotice] = useState<string>('')
  const [errorState, setErrorState] = useState<ErrorBannerState>()
  const [busyPhase, setBusyPhase] = useState<'idle' | 'image' | 'inference'>('idle')

  const requestCounter = useRef<number>(0)
  const activeController = useRef<AbortController | null>(null)
  const fileInputRef = useRef<HTMLInputElement>(null)

  const isDevMock = import.meta.env.DEV && engine.kind === 'mock'
  const readyRealCount = useMemo(
    () => engine.models.filter((m) => m.artifact.status === 'ready').length,
    [engine.models],
  )
  const anyEngineModelRunnable = engine.kind === 'mock' || readyRealCount > 0

  const cohorts = useMemo(() => groupModelsByCohort(engine.models), [engine.models])
  const presets = useMemo(() => getAvailablePresets(engine.models), [engine.models])

  const firstModel = useMemo(
    () => engine.models.find((m) => m.id === firstId),
    [engine.models, firstId],
  )
  const secondModel = useMemo(
    () => engine.models.find((m) => m.id === secondId),
    [engine.models, secondId],
  )

  const activeTargetModels = useMemo(
    () =>
      mode === 'compare'
        ? [firstModel, secondModel].filter((m): m is ModelInfo => Boolean(m))
        : firstModel
          ? [firstModel]
          : [],
    [mode, firstModel, secondModel],
  )

  const duplicateSelection = mode === 'compare' && firstId === secondId
  const unavailableSelection = activeTargetModels.some(
    (model) => !isModelRunnable(model, engine.kind),
  )

  function invalidateInFlight(): number {
    requestCounter.current += 1
    if (activeController.current) {
      activeController.current.abort()
      activeController.current = null
    }
    return requestCounter.current
  }

  useEffect(() => {
    return () => {
      requestCounter.current += 1
      activeController.current?.abort()
    }
  }, [])

  // Automatically load the default curated/synthetic example when present so the workbench is ready
  useEffect(() => {
    const initialExample = engine.examples[0]
    if (!initialExample) return

    const reqId = invalidateInFlight()
    const controller = new AbortController()
    activeController.current = controller
    setBusyPhase('image')
    setErrorState(undefined)

    void engine
      .loadExample(initialExample.id, { signal: controller.signal })
      .then((loaded) => {
        if (reqId !== requestCounter.current) return
        setSample(loaded)
        setSourceMeta({
          kind: 'example',
          id: initialExample.id,
          title: initialExample.title,
          credit: initialExample.credit,
          provenance: initialExample.provenance,
        })
        setShowGroundTruth(Boolean(loaded.groundTruth))
      })
      .catch((reason: unknown) => {
        if (reqId !== requestCounter.current) return
        if (reason instanceof InferenceError && reason.code === 'CANCELLED') return
        setErrorState({
          code: reason instanceof InferenceError ? reason.code : undefined,
          title: describeErrorCode(reason instanceof InferenceError ? reason.code : undefined),
          message: reason instanceof Error ? reason.message : 'Could not load example image.',
        })
      })
      .finally(() => {
        if (reqId === requestCounter.current) {
          activeController.current = null
          setBusyPhase('idle')
        }
      })
  }, [engine])

  function clearPredictionOutputs(nextNotice = '') {
    setResults([])
    setStatuses({})
    setErrorState(undefined)
    setNotice(nextNotice)
  }

  function handleModeChange(nextMode: 'compare' | 'single') {
    if (nextMode === mode) return
    invalidateInFlight()
    setBusyPhase('idle')
    setMode(nextMode)
    clearPredictionOutputs()
  }

  function handleFirstChange(nextId: string) {
    invalidateInFlight()
    setBusyPhase('idle')
    setFirstId(nextId)
    clearPredictionOutputs()
  }

  function handleSecondChange(nextId: string) {
    invalidateInFlight()
    setBusyPhase('idle')
    setSecondId(nextId)
    clearPredictionOutputs()
  }

  function handleSwapModels() {
    invalidateInFlight()
    setBusyPhase('idle')
    setFirstId(secondId)
    setSecondId(firstId)
    clearPredictionOutputs()
  }

  function handleSelectPreset(pair: readonly [string, string]) {
    invalidateInFlight()
    setBusyPhase('idle')
    setMode('compare')
    setFirstId(pair[0])
    setSecondId(pair[1])
    clearPredictionOutputs()
  }

  async function loadNewSample(
    loader: (signal: AbortSignal) => Promise<{ data: ExampleData; meta: ImageSourceMeta }>,
  ) {
    const reqId = invalidateInFlight()
    const controller = new AbortController()
    activeController.current = controller

    setBusyPhase('image')
    clearPredictionOutputs()
    setSample(undefined)
    setSourceMeta(undefined)

    try {
      const { data, meta } = await loader(controller.signal)
      if (reqId !== requestCounter.current) return
      setSample(data)
      setSourceMeta(meta)
      setShowGroundTruth(Boolean(data.groundTruth))
    } catch (reason: unknown) {
      if (reqId !== requestCounter.current) return
      if (reason instanceof InferenceError && reason.code === 'CANCELLED') {
        setNotice('Image load cancelled.')
        return
      }
      const code = reason instanceof InferenceError ? reason.code : undefined
      setErrorState({
        code,
        title: describeErrorCode(code),
        message: reason instanceof Error ? reason.message : 'Could not load the selected image.',
      })
    } finally {
      if (reqId === requestCounter.current) {
        activeController.current = null
        setBusyPhase('idle')
      }
    }
  }

  function handleLocalFile(file: File | undefined) {
    if (!file) return
    void loadNewSample(async () => {
      const decoded = await decodeLocalImageFile(file)
      return {
        data: { image: decoded },
        meta: {
          kind: 'upload',
          label: `Local uploaded image (${decoded.width} × ${decoded.height} px)`,
        },
      }
    })
  }

  function handleExampleClick(exampleId: string) {
    const info = engine.examples.find((item) => item.id === exampleId)
    if (!info) return
    void loadNewSample(async (signal) => {
      const data = await engine.loadExample(exampleId, { signal })
      return {
        data,
        meta: {
          kind: 'example',
          id: info.id,
          title: info.title,
          credit: info.credit,
          provenance: info.provenance,
        },
      }
    })
  }

  async function handleRunSegmentation() {
    if (!sample || busyPhase !== 'idle' || duplicateSelection) return

    const reqId = invalidateInFlight()
    const controller = new AbortController()
    activeController.current = controller

    setBusyPhase('inference')
    setResults([])
    setStatuses({})
    setErrorState(undefined)
    setNotice('')

    let diagnosticEngine: InferenceEngine | undefined
    const onStatus = (event: EngineStatus) => {
      if (reqId !== requestCounter.current) return
      setStatuses((prev) => ({ ...prev, [event.modelId]: event }))
    }

    try {
      if (import.meta.env.DEV && isDevMock && (simulatedFailure || slowLoad)) {
        const { createMockEngine } = await import('../mocks/mock-engine')
        diagnosticEngine = createMockEngine({
          failAt: simulatedFailure,
          loadStepMs: slowLoad ? 450 : undefined,
          inferenceMs: slowLoad ? 350 : undefined,
        })
      }

      const runner = diagnosticEngine ?? engine
      const options = { signal: controller.signal, onStatus }
      const nextResults =
        mode === 'compare'
          ? await runner.compare(sample.image, [firstId, secondId], options)
          : [await runner.segment(sample.image, firstId, options)]

      if (reqId !== requestCounter.current) return
      setResults(nextResults)
    } catch (reason: unknown) {
      if (reqId !== requestCounter.current) return
      setStatuses({})
      if (reason instanceof InferenceError && reason.code === 'CANCELLED') {
        setNotice('Segmentation request cancelled.')
      } else {
        const code = reason instanceof InferenceError ? reason.code : undefined
        setErrorState({
          code,
          title: describeErrorCode(code),
          message: reason instanceof Error ? reason.message : 'Segmentation inference failed.',
        })
      }
    } finally {
      diagnosticEngine?.dispose()
      if (reqId === requestCounter.current) {
        activeController.current = null
        setBusyPhase('idle')
      }
    }
  }

  function handleCancel() {
    if (!activeController.current) return
    activeController.current.abort()
  }

  function handleReset() {
    invalidateInFlight()
    setBusyPhase('idle')
    setMode('compare')
    setFirstId(defaultComparison[0])
    setSecondId(defaultComparison[1])
    setViewMode('overlay')
    setOpacity(0.6)
    setShowGroundTruth(true)
    setSlowLoad(false)
    setSimulatedFailure(undefined)
    clearPredictionOutputs('Reset to default comparison (Supervised vs. Confidence Weighting, 10% labels, seed 42).')

    const initialExample = engine.examples[0]
    if (initialExample) {
      handleExampleClick(initialExample.id)
    } else {
      setSample(undefined)
      setSourceMeta(undefined)
    }
  }

  function handleDownloadComposite() {
    if (!sample || results.length === 0) return
    const panels: CompositePanelSpec[] = [{ title: 'Input image', subtitle: 'Decoded RGB' }]
    if (sample.groundTruth && showGroundTruth) {
      panels.push({
        title:
          sourceMeta?.kind === 'example' && sourceMeta.provenance === 'synthetic'
            ? 'Synthetic ground truth'
            : 'Ground-truth trimap',
        subtitle: viewMode === 'mask' ? 'Pure class mask' : `Overlay (${Math.round(opacity * 100)}%)`,
        mask: sample.groundTruth,
        pureMask: viewMode === 'mask',
      })
    }
    for (const res of results) {
      const m = engine.models.find((item) => item.id === res.modelId)
      const shortVar = m ? formatShortVariant(m.variant) : ''
      panels.push({
        title: `${res.engine === 'mock' ? '[Simulated] ' : ''}${m ? formatMethodName(m.method) : res.modelId}`,
        subtitle: m
          ? `${m.labelBudget}% labels · seed ${m.seed}${shortVar ? ` · ${shortVar}` : ''} · ep ${m.selectedEpoch}`
          : undefined,
        mask: res.mask,
        pureMask: viewMode === 'mask',
      })
    }
    downloadCompositeComparison({
      image: sample.image,
      panels,
      classes: engine.classes,
      opacity,
      engineKind: results[0]?.engine ?? engine.kind,
    })
  }

  const renderGroupedOptions = () =>
    cohorts.map((cohort) => (
      <optgroup key={cohort.id} label={cohort.label}>
        {cohort.models.map((model) => (
          <option key={model.id} value={model.id}>
            {formatOptionLabel(model, engine.kind)}
          </option>
        ))}
      </optgroup>
    ))

  const isBusy = busyPhase !== 'idle'
  const canExecuteRun =
    Boolean(sample) && !isBusy && !duplicateSelection && !unavailableSelection

  return (
    <section id="demo" className="demo-section" aria-labelledby="demo-heading">
      <div className="section-header-row">
        <div>
          <h2 id="demo-heading">Interactive Segmentation Demonstration</h2>
          <p className="section-lead">
            Select a preset or checkpoint pair, choose an example or upload a local pet photo, and
            click <strong>Run</strong> to compare student U-Net predictions directly in your
            browser. Images stay on your device.
          </p>
        </div>
      </div>

      {/* Environment readiness / development simulation disclosure */}
      {isDevMock ? (
        <div className="env-banner env-banner-mock" role="note">
          <strong>
            Development Simulation Mode (<code>VITE_SEGPILOT_ENGINE=mock</code>):
          </strong>{' '}
          Predicted masks rendered in this local session are deterministic geometric fixtures for
          layout and contract verification, not neural network predictions. Benchmark figures in the
          tables below remain authentic test-split records.
        </div>
      ) : !anyEngineModelRunnable ? (
        <div className="env-banner env-banner-pending" role="status">
          <strong>Browser Model Exports Pending:</strong> Validated ONNX student checkpoints have
          not been installed in this build yet (<code>pending-export</code>). You can inspect all 16
          checkpoint specifications and load local images below; live browser inference activates
          automatically once model artifacts are marked ready.
        </div>
      ) : readyRealCount < engine.models.length ? (
        <div className="env-banner env-banner-partial" role="status">
          <strong>Partial Artifact Availability:</strong> {readyRealCount} of {engine.models.length}{' '}
          student checkpoints are exported for browser execution; remaining entries are marked{' '}
          <code>[pending export]</code>.
        </div>
      ) : null}

      <div className="workbench-card">
        {/* Preset comparison bar */}
        {presets.length > 0 && (
          <div className="preset-bar" aria-label="Curated research comparisons">
            <span className="preset-bar-label">Research presets:</span>
            <div className="preset-pill-group">
              {presets.map((preset) => {
                const isActive =
                  mode === 'compare' &&
                  firstId === preset.pair[0] &&
                  secondId === preset.pair[1]
                return (
                  <button
                    key={preset.id}
                    type="button"
                    className={`preset-pill ${isActive ? 'preset-pill-active' : ''}`}
                    disabled={isBusy}
                    title={preset.description}
                    aria-pressed={isActive}
                    onClick={() => handleSelectPreset(preset.pair)}
                  >
                    {preset.label}
                  </button>
                )
              })}
            </div>
          </div>
        )}

        {/* Controls grid: Left = Mode & Model selection, Right = Image input & Run actions */}
        <div className="controls-layout">
          <div className="control-block">
            <div className="control-header-inline">
              <span className="control-group-title">1. Evaluation Mode &amp; Checkpoints</span>
              <div className="segmented-toggle" role="group" aria-label="Comparison mode">
                <button
                  type="button"
                  className={mode === 'compare' ? 'seg-active' : ''}
                  aria-pressed={mode === 'compare'}
                  disabled={isBusy}
                  onClick={() => handleModeChange('compare')}
                >
                  Side-by-Side
                </button>
                <button
                  type="button"
                  className={mode === 'single' ? 'seg-active' : ''}
                  aria-pressed={mode === 'single'}
                  disabled={isBusy}
                  onClick={() => handleModeChange('single')}
                >
                  Single Model
                </button>
              </div>
            </div>

            <div className="selectors-stack">
              <div className="field-row">
                <label htmlFor="model-select-a">
                  {mode === 'compare' ? 'Model A (Reference)' : 'Selected Checkpoint'}
                </label>
                <select
                  id="model-select-a"
                  value={firstId}
                  disabled={isBusy}
                  onChange={(e) => handleFirstChange(e.target.value)}
                >
                  {renderGroupedOptions()}
                </select>
              </div>

              {mode === 'compare' && (
                <>
                  <div className="swap-row">
                    <button
                      type="button"
                      className="btn-quiet btn-swap"
                      disabled={isBusy || firstId === secondId}
                      onClick={handleSwapModels}
                    >
                      ↕ Swap Model A and Model B
                    </button>
                  </div>

                  <div className="field-row">
                    <label htmlFor="model-select-b">Model B (Comparison)</label>
                    <select
                      id="model-select-b"
                      value={secondId}
                      disabled={isBusy}
                      onChange={(e) => handleSecondChange(e.target.value)}
                    >
                      {renderGroupedOptions()}
                    </select>
                  </div>
                </>
              )}

              {duplicateSelection && (
                <p className="inline-validation-note" role="status">
                  Select two distinct checkpoints to run a side-by-side comparison, or switch to
                  Single Model mode.
                </p>
              )}
            </div>

            {/* Checkpoint metadata cards */}
            <div className={`spec-cards-grid ${mode === 'single' ? 'spec-cards-single' : ''}`}>
              <ModelSpecCard
                slotLabel={mode === 'compare' ? 'Model A' : 'Selected Model'}
                model={firstModel}
                engineKind={engine.kind}
              />
              {mode === 'compare' && (
                <ModelSpecCard
                  slotLabel="Model B"
                  model={secondModel}
                  engineKind={engine.kind}
                />
              )}
            </div>
          </div>

          <div className="control-block">
            <span className="control-group-title">2. Input Image &amp; Execution</span>

            <div
              className={`upload-dropzone ${dragActive ? 'upload-dropzone-active' : ''}`}
              onDragOver={(e) => {
                e.preventDefault()
                if (!isBusy) setDragActive(true)
              }}
              onDragLeave={() => setDragActive(false)}
              onDrop={(e) => {
                e.preventDefault()
                setDragActive(false)
                if (isBusy) return
                const droppedFile = e.dataTransfer.files?.[0]
                handleLocalFile(droppedFile)
              }}
            >
              <input
                ref={fileInputRef}
                id="local-image-upload"
                type="file"
                accept="image/png,image/jpeg,image/webp"
                className="sr-only-file"
                disabled={isBusy}
                onChange={(event) => {
                  const selected = event.currentTarget.files?.[0]
                  handleLocalFile(selected)
                  event.currentTarget.value = ''
                }}
              />
              <div className="upload-dropzone-content">
                <p className="upload-primary-line">
                  <label htmlFor="local-image-upload" className="btn-secondary upload-trigger-label">
                    Choose Local Image…
                  </label>
                  <span className="upload-hint">or drop PNG, JPEG, or WebP here</span>
                </p>
                <p className="upload-privacy-note">
                  Maximum 16 megapixels · Orientation-normalized · Never uploaded to a server
                </p>
              </div>
            </div>

            <div className="examples-row">
              <span className="examples-label">Examples:</span>
              {engine.examples.length > 0 ? (
                <div className="examples-buttons">
                  {engine.examples.map((ex) => {
                    const isCurrent = sourceMeta?.kind === 'example' && sourceMeta.id === ex.id
                    return (
                      <button
                        key={ex.id}
                        type="button"
                        className={`btn-quiet ${isCurrent ? 'btn-example-active' : ''}`}
                        disabled={isBusy}
                        onClick={() => handleExampleClick(ex.id)}
                      >
                        {ex.title} ({ex.width}×{ex.height}
                        {ex.provenance === 'synthetic'
                          ? ', synthetic'
                          : ex.hasGroundTruth
                            ? ', with trimap'
                            : ''}
                        )
                      </button>
                    )
                  })}
                </div>
              ) : (
                <span className="examples-empty">
                  No bundled public examples installed; select a local image file above.
                </span>
              )}
            </div>

            {/* Active input image summary */}
            <div className="source-summary-box">
              {sample && sourceMeta ? (
                <>
                  <div className="source-summary-main">
                    <strong>Active input:</strong>{' '}
                    {sourceMeta.kind === 'example' ? sourceMeta.title : sourceMeta.label}
                  </div>
                  <div className="source-summary-sub">
                    {sourceMeta.kind === 'example' ? (
                      <>
                        {sample.image.width} × {sample.image.height} px · {sourceMeta.credit} ·{' '}
                        {sample.groundTruth
                          ? sourceMeta.provenance === 'synthetic'
                            ? 'Includes synthetic fixture ground truth'
                            : 'Includes ground-truth trimap'
                          : 'No ground-truth trimap'}
                      </>
                    ) : (
                      <>
                        Local upload · No ground-truth trimap available (per-image accuracy metrics
                        are never fabricated)
                      </>
                    )}
                  </div>
                </>
              ) : (
                <div className="source-summary-sub">
                  No image loaded. Select a local image{engine.examples.length > 0 ? ' or example' : ''} to begin.
                </div>
              )}
            </div>

            {/* Primary execution buttons */}
            <div className="execution-actions">
              <button
                type="button"
                className="btn-primary"
                disabled={!canExecuteRun}
                onClick={() => void handleRunSegmentation()}
              >
                {busyPhase === 'inference'
                  ? 'Running Segmentation…'
                  : mode === 'compare'
                    ? 'Run Side-by-Side Comparison'
                    : 'Run Segmentation'}
              </button>

              {isBusy && (
                <button type="button" className="btn-danger-outline" onClick={handleCancel}>
                  Cancel
                </button>
              )}

              <button
                type="button"
                className="btn-secondary"
                disabled={busyPhase === 'image'}
                onClick={handleReset}
              >
                Reset
              </button>
            </div>

            {unavailableSelection && engine.kind === 'real' && (
              <p className="inline-validation-note" role="status">
                Selected checkpoint{mode === 'compare' ? '(s) await' : ' awaits'} browser ONNX
                export and cannot run live inference yet.
              </p>
            )}

            {/* Dev-only transient state diagnostics */}
            {isDevMock && (
              <details className="dev-diagnostics">
                <summary>Development transient-state controls (local dev only)</summary>
                <div className="dev-diagnostics-body">
                  <label className="checkbox-inline">
                    <input
                      type="checkbox"
                      checked={slowLoad}
                      disabled={isBusy}
                      onChange={(e) => setSlowLoad(e.target.checked)}
                    />
                    <span>Slow initialization &amp; inference (inspect progress / cancel)</span>
                  </label>
                  <div className="dev-failure-row">
                    <label htmlFor="dev-failure-select">Simulate error:</label>
                    <select
                      id="dev-failure-select"
                      value={simulatedFailure ?? ''}
                      disabled={isBusy}
                      onChange={(e) => {
                        const val = e.target.value
                        setSimulatedFailure(
                          val === 'load' || val === 'inference' ? val : undefined,
                        )
                      }}
                    >
                      <option value="">None (normal simulation)</option>
                      <option value="load">Model initialization failure (LOAD_FAILED)</option>
                      <option value="inference">Inference runtime failure (INFERENCE_FAILED)</option>
                    </select>
                  </div>
                </div>
              </details>
            )}
          </div>
        </div>

        {/* Live model initialization & inference status tracker */}
        {(busyPhase === 'inference' || Object.keys(statuses).length > 0) && !errorState && (
          <div className="status-tracker" role="status" aria-live="polite">
            {activeTargetModels.map((model) => {
              const st = statuses[model.id]
              const progressPct =
                st?.phase === 'loading'
                  ? st.progress !== null
                    ? Math.round(st.progress * 100)
                    : undefined
                  : st?.phase === 'ready'
                    ? 100
                    : st?.phase === 'running'
                      ? 100
                      : st?.phase === 'complete'
                        ? 100
                        : 0

              return (
                <div key={model.id} className="status-item">
                  <div className="status-item-header">
                    <span className="status-model-name">{modelLabel(model)}</span>
                    <span className="status-phase-text">{formatStatusPhase(st)}</span>
                  </div>
                  <div className="progress-track" aria-hidden="true">
                    <div
                      className={`progress-fill ${
                        st?.phase === 'loading' && st.progress === null
                          ? 'progress-indeterminate'
                          : ''
                      } ${st?.phase === 'complete' ? 'progress-complete' : ''}`}
                      style={{
                        width: progressPct !== undefined ? `${progressPct}%` : '45%',
                      }}
                    />
                  </div>
                </div>
              )
            })}
          </div>
        )}

        {/* Calm status notice (e.g. cancellation or reset confirmation) */}
        {notice && !errorState && (
          <p className="status-notice" role="status" aria-live="polite">
            {notice}
          </p>
        )}

        {/* Accessible error alert */}
        {errorState && (
          <div className="error-alert" role="alert" data-error-code={errorState.code}>
            <div className="error-alert-content">
              <strong>{errorState.title}:</strong> <span>{errorState.message}</span>
            </div>
            <button
              type="button"
              className="btn-quiet"
              onClick={() => setErrorState(undefined)}
            >
              Dismiss
            </button>
          </div>
        )}

        {/* Visualization toolbar & output canvases */}
        <div className="visualization-area">
          <div className="viz-toolbar">
            {/* Three-class legend */}
            <div className="legend-group">
              <span className="toolbar-label">Trimap classes:</span>
              <ul className="class-legend" aria-label="Segmentation class colors">
                {engine.classes.map((cls) => (
                  <li key={cls.id}>
                    <span
                      className="legend-swatch"
                      style={{ backgroundColor: `rgb(${cls.rgb.join(',')})` }}
                      aria-hidden="true"
                    />
                    <span className="legend-text">
                      <strong>{formatClassLabel(cls)}</strong>
                      <span className="legend-index">
                        {cls.id === 0
                          ? ' (pet)'
                          : cls.id === 1
                            ? ' (exterior)'
                            : ' (trimap band)'}
                      </span>
                    </span>
                  </li>
                ))}
              </ul>
            </div>

            {/* Mask display controls */}
            <div className="viz-controls-group">
              <div className="segmented-toggle" role="group" aria-label="Mask display mode">
                <button
                  type="button"
                  className={viewMode === 'overlay' ? 'seg-active' : ''}
                  aria-pressed={viewMode === 'overlay'}
                  onClick={() => setViewMode('overlay')}
                >
                  Overlay
                </button>
                <button
                  type="button"
                  className={viewMode === 'mask' ? 'seg-active' : ''}
                  aria-pressed={viewMode === 'mask'}
                  onClick={() => setViewMode('mask')}
                >
                  Pure Mask
                </button>
                <button
                  type="button"
                  className={viewMode === 'split' ? 'seg-active' : ''}
                  aria-pressed={viewMode === 'split'}
                  onClick={() => setViewMode('split')}
                >
                  Overlay + Mask
                </button>
              </div>

              <label className="opacity-control">
                <span className="toolbar-label">
                  Overlay opacity: <strong>{Math.round(opacity * 100)}%</strong>
                </span>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.05}
                  value={opacity}
                  disabled={viewMode === 'mask'}
                  aria-label="Overlay opacity"
                  onChange={(e) => setOpacity(e.currentTarget.valueAsNumber)}
                />
              </label>

              {sample?.groundTruth && (
                <label className="checkbox-inline gt-toggle">
                  <input
                    type="checkbox"
                    checked={showGroundTruth}
                    onChange={(e) => setShowGroundTruth(e.currentTarget.checked)}
                  />
                  <span>Show ground truth</span>
                </label>
              )}

              {sample && results.length > 0 && (
                <button
                  type="button"
                  className="btn-secondary btn-strip-download"
                  onClick={handleDownloadComposite}
                >
                  Download Comparison PNG
                </button>
              )}
            </div>
          </div>

          {sample ? (
            <>
              <div
                className="panels-grid"
                data-cols={
                  1 + (sample.groundTruth && showGroundTruth ? 1 : 0) + results.length
                }
              >
                {/* Original Input Image */}
                <div className="panel-column">
                  <SegmentationCanvas
                    image={sample.image}
                    classes={engine.classes}
                    opacity={0}
                    title="Original Input"
                    subtitle={
                      sourceMeta?.kind === 'example'
                        ? `${sourceMeta.title} (${sample.image.width}×${sample.image.height})`
                        : `Local image (${sample.image.width}×${sample.image.height})`
                    }
                    downloadSlug="input"
                  />
                </div>

                {/* Optional Ground Truth when present */}
                {sample.groundTruth && showGroundTruth && (
                  <div className="panel-column">
                    {(viewMode === 'overlay' || viewMode === 'split') && (
                      <SegmentationCanvas
                        image={sample.image}
                        mask={sample.groundTruth}
                        classes={engine.classes}
                        opacity={opacity}
                        pureMask={false}
                        title={
                          sourceMeta?.kind === 'example' && sourceMeta.provenance === 'synthetic'
                            ? 'Ground Truth (Fixture Overlay)'
                            : 'Ground-Truth Trimap Overlay'
                        }
                        subtitle={`Aligned reference · ${Math.round(opacity * 100)}% blend`}
                        downloadSlug="ground-truth"
                        distributionLabel="Reference trimap share"
                      />
                    )}
                    {(viewMode === 'mask' || viewMode === 'split') && (
                      <SegmentationCanvas
                        image={sample.image}
                        mask={sample.groundTruth}
                        classes={engine.classes}
                        opacity={1}
                        pureMask={true}
                        title={
                          sourceMeta?.kind === 'example' && sourceMeta.provenance === 'synthetic'
                            ? 'Ground Truth (Pure Mask)'
                            : 'Ground-Truth Trimap Mask'
                        }
                        subtitle="Unblended 3-class label map"
                        downloadSlug="ground-truth"
                        distributionLabel="Reference trimap share"
                      />
                    )}
                  </div>
                )}

                {/* Model Prediction Panels */}
                {results.map((result, idx) => {
                  const model = engine.models.find((m) => m.id === result.modelId)
                  const slotPrefix =
                    mode === 'compare' ? (idx === 0 ? 'Model A: ' : 'Model B: ') : ''
                  const baseTitle = `${slotPrefix}${model ? formatMethodName(model.method) : result.modelId}`
                  const shortVar = model ? formatShortVariant(model.variant) : ''
                  const specSub = model
                    ? `${model.labelBudget}% · seed ${model.seed}${
                        shortVar ? ` · ${shortVar}` : ''
                      } · ep ${model.selectedEpoch}`
                    : result.modelId

                  return (
                    <div key={result.modelId} className="panel-column">
                      {(viewMode === 'overlay' || viewMode === 'split') && (
                        <SegmentationCanvas
                          image={sample.image}
                          mask={result.mask}
                          classes={engine.classes}
                          opacity={opacity}
                          pureMask={false}
                          title={baseTitle}
                          subtitle={specSub}
                          downloadSlug={result.modelId}
                          engineOrigin={result.engine}
                          distributionLabel="Predicted pixel share"
                        />
                      )}
                      {(viewMode === 'mask' || viewMode === 'split') && (
                        <SegmentationCanvas
                          image={sample.image}
                          mask={result.mask}
                          classes={engine.classes}
                          opacity={1}
                          pureMask={true}
                          title={`${baseTitle} (Mask)`}
                          subtitle={`${specSub} · pure mask`}
                          downloadSlug={result.modelId}
                          engineOrigin={result.engine}
                          distributionLabel="Predicted pixel share"
                        />
                      )}
                    </div>
                  )
                })}
              </div>

              {results.length === 0 && busyPhase !== 'inference' && (
                <p className="awaiting-run-hint">
                  {canExecuteRun
                    ? `Input image ready. Click "${
                        mode === 'compare' ? 'Run Side-by-Side Comparison' : 'Run Segmentation'
                      }" above to generate aligned segmentation masks.`
                    : unavailableSelection && engine.kind === 'real'
                      ? 'Input image decoded locally. Browser inference awaits validated ONNX model exports.'
                      : 'Configure two distinct models above to run segmentation.'}
                </p>
              )}
            </>
          ) : (
            <div className="empty-stage">
              <p>
                {busyPhase === 'image'
                  ? 'Decoding image locally…'
                  : 'Choose a local PNG, JPEG, or WebP image above to inspect aligned segmentation masks and overlays.'}
              </p>
            </div>
          )}
        </div>
      </div>
    </section>
  )
}
