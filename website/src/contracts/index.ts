export type ModelMethod = 'supervised' | 'naive' | 'threshold' | 'confidence'
export type ModelVariant = 'default' | 'tau06' | 'band2' | 'historical'
export type EngineKind = 'mock' | 'real'
export type Dimensions = { width: number; height: number }

export type EvaluationMetrics = {
  split: 'test'
  imageCount: number
  meanIoU: number
  macroDice: number
  boundaryF1: number
  classIoU: readonly [number, number, number]
}

export type ModelInfo = {
  id: string
  method: ModelMethod
  variant: ModelVariant
  seed: number
  labelBudget: 5 | 10 | 20
  epochs: 20 | 60
  selectedEpoch: number
  checkpoint: { path: string; sha256: string }
  artifact: { status: 'pending-export' } | { status: 'ready'; url: string; bytes: number; sha256: string }
  metrics: EvaluationMetrics
}

export type SegmentationClass = {
  id: 0 | 1 | 2
  label: string
  rgb: readonly [number, number, number]
}

/** Row-major RGBA pixels, with orientation applied and composited onto opaque white. */
export type ImagePixels = Dimensions & { rgba: Uint8ClampedArray }
/** One row-major class ID per pixel. Its coordinate space is the decoded input image. */
export type Mask = Dimensions & { labels: Uint8Array }

export type ExampleInfo = Dimensions & {
  id: string
  title: string
  provenance: 'synthetic' | 'permitted'
  credit: string
  hasGroundTruth: boolean
}
export type ExampleData = { image: ImagePixels; groundTruth?: Mask }

export type EngineStatus =
  | { phase: 'loading'; modelId: string; progress: number | null }
  | { phase: 'ready' | 'running' | 'complete'; modelId: string }

export type RequestOptions = {
  signal?: AbortSignal
  onStatus?: (status: EngineStatus) => void
}
export type SegmentationResult = {
  engine: EngineKind
  modelId: string
  mask: Mask
}
export type ComparisonResult = readonly [SegmentationResult, SegmentationResult]
export type InferenceErrorCode =
  | 'MODEL_NOT_FOUND'
  | 'MODEL_UNAVAILABLE'
  | 'EXAMPLE_NOT_FOUND'
  | 'INVALID_IMAGE'
  | 'INVALID_COMPARISON'
  | 'LOAD_FAILED'
  | 'INFERENCE_FAILED'
  | 'CANCELLED'
  | 'DISPOSED'

export class InferenceError extends Error {
  constructor(readonly code: InferenceErrorCode, message: string) {
    super(message)
    this.name = 'InferenceError'
  }
}

export interface InferenceEngine {
  readonly kind: EngineKind
  readonly models: readonly ModelInfo[]
  readonly examples: readonly ExampleInfo[]
  readonly classes: readonly SegmentationClass[]
  loadModel(modelId: string, options?: RequestOptions): Promise<void>
  loadExample(exampleId: string, options?: RequestOptions): Promise<ExampleData>
  segment(image: ImagePixels, modelId: string, options?: RequestOptions): Promise<SegmentationResult>
  compare(image: ImagePixels, modelIds: readonly [string, string], options?: RequestOptions): Promise<ComparisonResult>
  dispose(): void
}
