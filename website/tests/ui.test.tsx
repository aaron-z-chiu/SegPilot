import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'
import type { ImagePixels, Mask, ModelInfo } from '../src/contracts'
import { classes, defaultComparison, models } from '../src/core/catalog'
import { createRealEngine } from '../src/core/real-engine'
import { createMockEngine } from '../src/mocks/mock-engine'
import { FindingsSection } from '../src/ui/FindingsSection'
import { FooterSection } from '../src/ui/FooterSection'
import { HeaderSection } from '../src/ui/HeaderSection'
import { buildDownloadFilename } from '../src/ui/imageDecode'
import { InteractiveDemo } from '../src/ui/InteractiveDemo'
import { MethodSection } from '../src/ui/MethodSection'
import {
  buildAblationModels,
  buildBudgetPairs,
  buildCoreSeed42Models,
  buildPrincipalPairs,
  computeMaskDistribution,
  formatArtifactBadge,
  formatOptionLabel,
  getAvailablePresets,
  groupModelsByCohort,
  isModelRunnable,
  renderBlendedRgba,
} from '../src/ui/modelCatalogView'

describe('SegPilot academic UI catalog and experimental builders', () => {
  it('partitions all 16 checkpoints across distinct research cohorts with default pair intact', () => {
    const cohorts = groupModelsByCohort(models)
    const totalCount = cohorts.reduce((acc, cohort) => acc + cohort.models.length, 0)
    expect(totalCount).toBe(16)
    expect(cohorts.map((c) => c.id)).toEqual([
      'core-seed42',
      'principal-repeats',
      'budget-study',
      'ablations',
      'historical',
    ])
    expect(defaultComparison).toEqual([
      'supervised_10_seed42_60ep',
      'confidence_10_seed42_60ep',
    ])
    const presets = getAvailablePresets(models)
    expect(presets.length).toBeGreaterThanOrEqual(5)
    expect(presets[0].pair).toEqual(defaultComparison)
  })

  it('distinguishes real-engine artifact readiness per checkpoint while allowing dev mock runs', () => {
    const baseModel = models[0]
    expect(isModelRunnable(baseModel, 'mock')).toBe(true)
    expect(isModelRunnable(baseModel, 'real')).toBe(false)
    expect(formatOptionLabel(baseModel, 'real')).toContain('[pending export]')
    expect(formatArtifactBadge(baseModel, 'real').tone).toBe('pending')

    const exportedModel: ModelInfo = {
      ...baseModel,
      artifact: {
        status: 'ready',
        url: '/models/supervised_10_seed42_60ep.onnx',
        bytes: 7_864_320,
        sha256: 'abc123',
      },
    }
    expect(isModelRunnable(exportedModel, 'real')).toBe(true)
    expect(formatOptionLabel(exportedModel, 'real')).not.toContain('[pending export]')
    expect(formatArtifactBadge(exportedModel, 'real')).toEqual({
      label: 'ONNX ready (7.50 MB)',
      tone: 'ready',
    })
  })

  it('blends masks, renders pure class masks, computes pixel shares, and marks simulated downloads', () => {
    const image: ImagePixels = {
      width: 2,
      height: 2,
      rgba: new Uint8ClampedArray([
        200, 200, 200, 255,
        100, 100, 100, 255,
        50, 50, 50, 255,
        255, 255, 255, 255,
      ]),
    }
    const mask: Mask = {
      width: 2,
      height: 2,
      labels: new Uint8Array([0, 1, 2, 1]),
    }

    const pure = renderBlendedRgba(image, mask, classes, 0.5, true)
    expect(Array.from(pure.slice(0, 4))).toEqual([219, 115, 36, 255])
    expect(Array.from(pure.slice(4, 8))).toEqual([39, 63, 88, 255])
    expect(Array.from(pure.slice(8, 12))).toEqual([244, 211, 82, 255])

    const halfBlend = renderBlendedRgba(image, mask, classes, 0.5, false)
    expect(halfBlend[0]).toBe(Math.round(200 * 0.5 + 219 * 0.5))

    const shares = computeMaskDistribution(mask, classes)
    expect(shares.map((s) => s.percentage)).toEqual([25, 50, 25])

    expect(buildDownloadFilename('mock', 'supervised_10_seed42_60ep', 'overlay')).toBe(
      'segpilot-simulated-supervised_10_seed42_60ep-overlay.png',
    )
    expect(buildDownloadFilename('real', 'supervised_10_seed42_60ep', 'mask')).toBe(
      'segpilot-supervised_10_seed42_60ep-mask.png',
    )
  })

  it('derives structured three-seed, core, budget, and ablation comparisons accurately', () => {
    const principal = buildPrincipalPairs(models)
    expect(principal.map((p) => p.seed)).toEqual([42, 43, 44])
    // Uncertain IoU is lower under confidence weighting across all three paired seeds
    expect(principal.every((p) => p.deltaUncertainIoU < 0)).toBe(true)

    const { core60, historical20 } = buildCoreSeed42Models(models)
    expect(core60).toHaveLength(4)
    expect(historical20?.epochs).toBe(20)

    const budgets = buildBudgetPairs(models)
    expect(budgets.map((b) => b.budget)).toEqual([5, 10, 20])

    const ablations = buildAblationModels(models)
    expect(ablations).toHaveLength(5)
  })
})

describe('SegPilot academic page sections and markup constraints', () => {
  it('renders project metadata and GitHub link while omitting prohibited links and student IDs', () => {
    const html = renderToStaticMarkup(
      <div>
        <HeaderSection />
        <MethodSection classes={classes} />
        <FindingsSection models={models} />
        <FooterSection />
      </div>,
    )

    expect(html).toContain(
      'SegPilot: Confidence and Label Efficiency in Semi-Supervised Semantic Segmentation',
    )
    expect(html).toContain('Zecheng Qiu')
    expect(html).toContain('Qinruo Liu')
    expect(html).toContain('Zihan Qu')
    expect(html).toContain('Macau University of Science and Technology')
    expect(html).toContain('Computer Vision (CS460)')
    expect(html).toContain('https://github.com/aaron-z-chiu/SegPilot')

    // Ensure prohibited publication buttons and student ID patterns do not appear
    expect(html).not.toMatch(/arxiv\.org/i)
    expect(html).not.toMatch(/huggingface\.co/i)
    expect(html).not.toMatch(/Download PDF|Read Paper|View Report/i)

    // Verify scientific benchmarks and historical baseline distinction render
    expect(html).toContain('61.86%')
    expect(html).toContain('61.70%')
    expect(html).toContain('Historical 20-ep baseline')
    expect(html).toContain('50.17%')
  })

  it('renders the interactive demonstration cleanly for both mock and pending real engines', () => {
    const mockHtml = renderToStaticMarkup(<InteractiveDemo engine={createMockEngine()} />)
    expect(mockHtml).toContain('Interactive Segmentation Demonstration')
    expect(mockHtml).toContain('Side-by-Side')
    expect(mockHtml).toContain('Single Model')
    expect(mockHtml).toContain('Foreground')
    expect(mockHtml).toContain('Background')
    expect(mockHtml).toContain('Boundary / uncertain')

    const realHtml = renderToStaticMarkup(<InteractiveDemo engine={createRealEngine()} />)
    expect(realHtml).toContain('Browser Model Exports Pending')
    expect(realHtml).toContain('[pending export]')
  })
})
