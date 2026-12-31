import type {
  EngineKind,
  ImagePixels,
  InferenceErrorCode,
  Mask,
  ModelInfo,
  ModelMethod,
  SegmentationClass,
} from '../contracts'
import { modelLabel, research } from '../core/catalog'

export type MaskViewMode = 'overlay' | 'mask' | 'split'

export type ModelCohortId =
  | 'core-seed42'
  | 'principal-repeats'
  | 'budget-study'
  | 'ablations'
  | 'historical'

export type ModelCohort = {
  id: ModelCohortId
  label: string
  models: readonly ModelInfo[]
}

export type ComparisonPreset = {
  id: string
  label: string
  description: string
  pair: readonly [string, string]
}

export type ClassPixelShare = {
  id: SegmentationClass['id']
  label: string
  rgb: readonly [number, number, number]
  count: number
  percentage: number
}

export type PrincipalPairRow = {
  seed: number
  supervised: ModelInfo
  confidence: ModelInfo
  deltaMeanIoU: number
  deltaUncertainIoU: number
}

const METHOD_NAMES: Record<ModelMethod, string> = {
  supervised: 'Supervised',
  naive: 'Naive Pseudo-Labeling',
  threshold: 'Fixed Thresholding',
  confidence: 'Confidence Weighting',
}

export function formatMethodName(method: ModelMethod): string {
  return METHOD_NAMES[method]
}

export function formatClassLabel(cls: Pick<SegmentationClass, 'id' | 'label'>): string {
  return cls.id === 2 ? 'Uncertain' : cls.label
}

export function formatShortVariant(variant: ModelInfo['variant']): string {
  switch (variant) {
    case 'default':
      return ''
    case 'tau06':
      return 'τ = 0.6'
    case 'band2':
      return 'uncertain CE ×2'
    case 'historical':
      return 'historical 20-ep'
  }
}

export function formatPercent(fraction: number, decimals = 2): string {
  return `${(fraction * 100).toFixed(decimals)}%`
}

export function formatSignedPoints(deltaFraction: number, decimals = 2): string {
  const points = deltaFraction * 100
  const sign = points > 0 ? '+' : ''
  return `${sign}${points.toFixed(decimals)} pp`
}

export function formatVariantRule(model: ModelInfo): string {
  if (model.variant === 'historical') {
    return '20-epoch cosine schedule (historical baseline)'
  }
  if (model.variant === 'tau06') {
    return 'EMA teacher, τ = 0.6, γ = 2'
  }
  if (model.variant === 'band2') {
    return model.method === 'supervised'
      ? 'Labeled only, uncertain-class CE ×2'
      : 'EMA teacher, τ = 0.8, γ = 2, uncertain-class CE ×2'
  }
  switch (model.method) {
    case 'supervised':
      return 'Labeled images only (CE + 0.5 soft Dice)'
    case 'naive':
      return 'EMA teacher, unconditional targets (w = 1)'
    case 'threshold':
      return 'EMA teacher, hard gate (τ = 0.8)'
    case 'confidence':
      return 'EMA teacher, confidence-weighted (τ = 0.8, γ = 2)'
  }
}

export function formatOptionLabel(model: ModelInfo, engineKind: EngineKind): string {
  const base = modelLabel(model)
  if (engineKind === 'real' && model.artifact.status !== 'ready') {
    return `${base} [pending export]`
  }
  return base
}

export function isModelRunnable(model: ModelInfo | undefined, engineKind: EngineKind): boolean {
  if (!model) return false
  if (engineKind === 'mock') return true
  return model.artifact.status === 'ready'
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`
}

export type ArtifactBadgeTone = 'ready' | 'ablation' | 'historical' | 'pending' | 'mock'

export function formatArtifactBadge(
  model: ModelInfo,
  engineKind: EngineKind,
): { label: string; tone: ArtifactBadgeTone } {
  if (engineKind === 'mock') {
    return { label: 'Simulated in dev', tone: 'mock' }
  }
  if (model.artifact.status === 'ready') {
    if (model.variant === 'historical' || model.epochs === 20) {
      return { label: 'Historical 20-ep', tone: 'historical' }
    }
    if (model.variant !== 'default') {
      return { label: 'Ablation / control', tone: 'ablation' }
    }
    return { label: '60-ep protocol', tone: 'ready' }
  }
  return { label: 'Pending export', tone: 'pending' }
}

export function classifyModelCohort(model: ModelInfo): ModelCohortId {
  if (model.variant === 'historical' || model.epochs === 20) {
    return 'historical'
  }
  if (model.variant !== 'default') {
    return 'ablations'
  }
  if (model.labelBudget !== 10) {
    return 'budget-study'
  }
  if (model.seed !== 42) {
    return 'principal-repeats'
  }
  return 'core-seed42'
}

const COHORT_TITLES: Record<ModelCohortId, string> = {
  'core-seed42': 'Core Methods — 10% Labels, Seed 42 (60 Epochs)',
  'principal-repeats': 'Repeated-Seed Controls — 10% Labels, Seeds 43–44 (60 Epochs)',
  'budget-study': 'Annotation-Budget Study — 5% & 20% Labels, Seed 42 (60 Epochs)',
  ablations: 'Threshold & Objective Ablations — 10% Labels, Seed 42 (60 Epochs)',
  historical: 'Historical Development Baseline — 20-Epoch Schedule',
}

const COHORT_ORDER: readonly ModelCohortId[] = [
  'core-seed42',
  'principal-repeats',
  'budget-study',
  'ablations',
  'historical',
]

export function groupModelsByCohort(models: readonly ModelInfo[]): readonly ModelCohort[] {
  const buckets = new Map<ModelCohortId, ModelInfo[]>()
  for (const id of COHORT_ORDER) {
    buckets.set(id, [])
  }
  for (const model of models) {
    const cohort = classifyModelCohort(model)
    buckets.get(cohort)!.push(model)
  }
  return COHORT_ORDER
    .map((id) => ({
      id,
      label: COHORT_TITLES[id],
      models: buckets.get(id) ?? [],
    }))
    .filter((cohort) => cohort.models.length > 0)
}

const CANDIDATE_PRESETS: readonly ComparisonPreset[] = [
  {
    id: 'default-principal',
    label: 'Default: Supervised vs. Confidence (10%, seed 42)',
    description: 'Primary controlled contrast at 10% annotation budget (294 labeled images) and seed 42.',
    pair: ['supervised_10_seed42_60ep', 'confidence_10_seed42_60ep'],
  },
  {
    id: 'naive-vs-confidence',
    label: 'Naive vs. Confidence (10%, seed 42)',
    description: 'Contrasts unconditional pseudo-labeling (w = 1) against confidence-gated weighting.',
    pair: ['naive_10_seed42_60ep', 'confidence_10_seed42_60ep'],
  },
  {
    id: 'seed43-contrast',
    label: 'Seed 43 Repeat: Supervised vs. Confidence',
    description: 'Illustrates seed-dependent variation (+0.89 pp test mIoU difference in seed 43).',
    pair: ['supervised_10_seed43_60ep', 'confidence_10_seed43_60ep'],
  },
  {
    id: 'budget-5-vs-20',
    label: 'Annotation Budget: Supervised 5% vs. 20%',
    description: 'Compares 147 vs. 588 labeled training images across 60 epochs.',
    pair: ['supervised_5_seed42_60ep', 'supervised_20_seed42_60ep'],
  },
  {
    id: 'objective-control-band2',
    label: 'Objective Control: Supervised CE×2 vs. Confidence CE×2',
    description: 'Matched 2× uncertain-class cross-entropy control isolating labeled reweighting from SSL.',
    pair: ['supervised_band2_10_seed42_60ep', 'confidence_band2_10_seed42_60ep'],
  },
  {
    id: 'schedule-20-vs-60',
    label: 'Horizon: Historical 20-ep vs. 60-ep Supervised',
    description: 'Shows why a converged 60-epoch baseline was established before SSL evaluation.',
    pair: ['supervised_10_seed42', 'supervised_10_seed42_60ep'],
  },
]

export function getAvailablePresets(models: readonly ModelInfo[]): readonly ComparisonPreset[] {
  const knownIds = new Set(models.map((item) => item.id))
  return CANDIDATE_PRESETS.filter(
    (preset) => knownIds.has(preset.pair[0]) && knownIds.has(preset.pair[1]),
  )
}

export function renderBlendedRgba(
  image: ImagePixels,
  mask: Mask | undefined,
  classes: readonly SegmentationClass[],
  opacity: number,
  pureMask = false,
): Uint8ClampedArray {
  if (!mask) {
    return new Uint8ClampedArray(image.rgba)
  }
  const clampedOpacity = pureMask ? 1 : Math.min(1, Math.max(0, opacity))
  const inverse = 1 - clampedOpacity
  const output = new Uint8ClampedArray(image.rgba.length)

  for (let i = 0; i < mask.labels.length; i++) {
    const classIndex = mask.labels[i]
    const rgb = classes[classIndex]?.rgb ?? [128, 128, 128]
    const offset = i * 4
    if (pureMask) {
      output[offset] = rgb[0]
      output[offset + 1] = rgb[1]
      output[offset + 2] = rgb[2]
      output[offset + 3] = 255
    } else {
      output[offset] = Math.round(image.rgba[offset] * inverse + rgb[0] * clampedOpacity)
      output[offset + 1] = Math.round(image.rgba[offset + 1] * inverse + rgb[1] * clampedOpacity)
      output[offset + 2] = Math.round(image.rgba[offset + 2] * inverse + rgb[2] * clampedOpacity)
      output[offset + 3] = 255
    }
  }
  return output
}

export function computeMaskDistribution(
  mask: Mask,
  classes: readonly SegmentationClass[],
): readonly ClassPixelShare[] {
  const counts = new Map<number, number>()
  for (const c of classes) {
    counts.set(c.id, 0)
  }
  for (let i = 0; i < mask.labels.length; i++) {
    const label = mask.labels[i]
    counts.set(label, (counts.get(label) ?? 0) + 1)
  }
  const total = Math.max(1, mask.labels.length)
  return classes.map((item) => {
    const count = counts.get(item.id) ?? 0
    return {
      id: item.id,
      label: formatClassLabel(item),
      rgb: item.rgb,
      count,
      percentage: (count / total) * 100,
    }
  })
}

export function describeErrorCode(code: InferenceErrorCode | undefined): string {
  switch (code) {
    case 'MODEL_UNAVAILABLE':
      return 'Model artifact unavailable'
    case 'MODEL_NOT_FOUND':
      return 'Unknown model identifier'
    case 'EXAMPLE_NOT_FOUND':
      return 'Example unavailable'
    case 'INVALID_IMAGE':
      return 'Unsupported or oversized image'
    case 'INVALID_COMPARISON':
      return 'Invalid comparison selection'
    case 'LOAD_FAILED':
      return 'Model initialization failed'
    case 'INFERENCE_FAILED':
      return 'Segmentation inference failed'
    case 'DISPOSED':
      return 'Inference session closed'
    case 'CANCELLED':
      return 'Request cancelled'
    default:
      return 'Operation could not be completed'
  }
}

export function buildPrincipalPairs(models: readonly ModelInfo[]): readonly PrincipalPairRow[] {
  const seeds = [42, 43, 44]
  const rows: PrincipalPairRow[] = []
  for (const seed of seeds) {
    const supervised = models.find(
      (m) => m.method === 'supervised' && m.variant === 'default' && m.labelBudget === 10 && m.seed === seed && m.epochs === 60,
    )
    const confidence = models.find(
      (m) => m.method === 'confidence' && m.variant === 'default' && m.labelBudget === 10 && m.seed === seed && m.epochs === 60,
    )
    if (supervised && confidence) {
      rows.push({
        seed,
        supervised,
        confidence,
        deltaMeanIoU: confidence.metrics.meanIoU - supervised.metrics.meanIoU,
        deltaUncertainIoU: confidence.metrics.classIoU[2] - supervised.metrics.classIoU[2],
      })
    }
  }
  return rows
}

export function buildCoreSeed42Models(models: readonly ModelInfo[]): {
  core60: readonly ModelInfo[]
  historical20: ModelInfo | undefined
} {
  const order: readonly ModelMethod[] = ['supervised', 'naive', 'threshold', 'confidence']
  const core60 = order
    .map((method) =>
      models.find(
        (m) =>
          m.method === method &&
          m.variant === 'default' &&
          m.labelBudget === 10 &&
          m.seed === 42 &&
          m.epochs === 60,
      ),
    )
    .filter((item): item is ModelInfo => Boolean(item))

  const historical20 = models.find((m) => m.variant === 'historical' || m.epochs === 20)
  return { core60, historical20 }
}

export type BudgetPairRow = {
  budget: 5 | 10 | 20
  labeledImages: number
  updates: number
  supervised: ModelInfo
  threshold: ModelInfo
  deltaMeanIoU: number
}

export function buildBudgetPairs(models: readonly ModelInfo[]): readonly BudgetPairRow[] {
  const specs: readonly { budget: 5 | 10 | 20; labeledImages: number; updates: number }[] = [
    { budget: 5, labeledImages: 147, updates: 1140 },
    { budget: 10, labeledImages: 294, updates: 2220 },
    { budget: 20, labeledImages: 588, updates: 4440 },
  ]
  const rows: BudgetPairRow[] = []
  for (const spec of specs) {
    const supervised = models.find(
      (m) =>
        m.method === 'supervised' &&
        m.variant === 'default' &&
        m.labelBudget === spec.budget &&
        m.seed === 42 &&
        m.epochs === 60,
    )
    const threshold = models.find(
      (m) =>
        m.method === 'threshold' &&
        m.variant === 'default' &&
        m.labelBudget === spec.budget &&
        m.seed === 42 &&
        m.epochs === 60,
    )
    if (supervised && threshold) {
      rows.push({
        ...spec,
        supervised,
        threshold,
        deltaMeanIoU: threshold.metrics.meanIoU - supervised.metrics.meanIoU,
      })
    }
  }
  return rows
}

export function buildAblationModels(models: readonly ModelInfo[]): readonly {
  model: ModelInfo
  title: string
  controlNote: string
}[] {
  const definitions = [
    {
      id: 'supervised_10_seed42_60ep',
      title: 'Supervised (CE weight 1×)',
      controlNote: 'Reference labeled-only objective',
    },
    {
      id: 'confidence_10_seed42_60ep',
      title: 'Confidence Weighting (τ = 0.8, CE weight 1×)',
      controlNote: 'Default principal SSL configuration (γ = 2)',
    },
    {
      id: 'confidence_tau06_10_seed42_60ep',
      title: 'Confidence Weighting (τ = 0.6, CE weight 1×)',
      controlNote: 'Lower confidence gate (early-coverage ablation)',
    },
    {
      id: 'supervised_band2_10_seed42_60ep',
      title: 'Supervised + Uncertain-Class CE ×2',
      controlNote: 'Matched labeled-reweighting control',
    },
    {
      id: 'confidence_band2_10_seed42_60ep',
      title: 'Confidence Weighting + Uncertain-Class CE ×2',
      controlNote: 'Combined SSL + uncertain-class CE ×2',
    },
  ] as const

  return definitions
    .map((def) => {
      const model = models.find((m) => m.id === def.id)
      return model ? { model, title: def.title, controlNote: def.controlNote } : undefined
    })
    .filter((entry): entry is NonNullable<typeof entry> => Boolean(entry))
}

export { research }
