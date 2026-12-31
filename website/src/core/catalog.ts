import type { ModelInfo, SegmentationClass } from '../contracts'
import { inventory } from './inventory'

export const models: readonly ModelInfo[] = inventory.models
export const classes = [
  { id: 0, label: 'Foreground', rgb: [219, 115, 36] },
  { id: 1, label: 'Background', rgb: [39, 63, 88] },
  { id: 2, label: 'Boundary / uncertain', rgb: [244, 211, 82] },
] as const satisfies readonly SegmentationClass[]

export const defaultComparison = [
  'supervised_10_seed42_60ep',
  'confidence_10_seed42_60ep',
] as const

export const research = inventory.research

export function modelLabel(model: ModelInfo): string {
  const method = {
    supervised: 'Supervised',
    naive: 'Naive pseudo-labeling',
    threshold: 'Fixed threshold',
    confidence: 'Confidence weighting',
  }[model.method]
  const variant = {
    default: '',
    tau06: ' / threshold 0.6',
    band2: ' / uncertain-class CE ×2',
    historical: ' / historical 20 epochs',
  }[model.variant]
  return `${method} / ${model.labelBudget}% / seed ${model.seed}${variant}`
}
