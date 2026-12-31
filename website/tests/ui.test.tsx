import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'
import type { ImagePixels, InferenceEngine, Mask, ModelInfo } from '../src/contracts'
import { classes, defaultComparison, models } from '../src/core/catalog'
import { createRealEngine } from '../src/core/real-engine'
import { createMockEngine } from '../src/mocks/mock-engine'
import { FindingsSection } from '../src/ui/FindingsSection'
import { FooterSection } from '../src/ui/FooterSection'
import { HeaderSection, TopNavBar } from '../src/ui/HeaderSection'
import { buildDownloadFilename, decodeLocalImageFile } from '../src/ui/imageDecode'
import { InteractiveDemo } from '../src/ui/InteractiveDemo'
import { MethodSection } from '../src/ui/MethodSection'
import {
  buildAblationModels,
  buildBudgetPairs,
  buildCoreSeed42Models,
  buildPrincipalPairs,
  computeMaskDistribution,
  describeErrorCode,
  formatArtifactBadge,
  formatClassLabel,
  formatOptionLabel,
  formatShortVariant,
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

  it('distinguishes ready protocol, ablation, historical, pending, and mock checkpoint badges', () => {
    const coreModel = models.find((m) => m.id === 'supervised_10_seed42_60ep')!
    const ablationModel = models.find((m) => m.id === 'confidence_band2_10_seed42_60ep')!
    const historicalModel = models.find((m) => m.id === 'supervised_10_seed42')!

    expect(isModelRunnable(coreModel, 'real')).toBe(true)
    expect(formatOptionLabel(coreModel, 'real')).not.toContain('[pending export]')
    expect(formatArtifactBadge(coreModel, 'real')).toEqual({
      label: '60-ep protocol',
      tone: 'ready',
    })
    expect(formatArtifactBadge(ablationModel, 'real')).toEqual({
      label: 'Ablation / control',
      tone: 'ablation',
    })
    expect(formatArtifactBadge(historicalModel, 'real')).toEqual({
      label: 'Historical 20-ep',
      tone: 'historical',
    })
    expect(formatArtifactBadge(coreModel, 'mock')).toEqual({
      label: 'Simulated in dev',
      tone: 'mock',
    })

    const pendingModel: ModelInfo = {
      ...coreModel,
      artifact: { status: 'pending-export' },
    }
    expect(isModelRunnable(pendingModel, 'mock')).toBe(true)
    expect(isModelRunnable(pendingModel, 'real')).toBe(false)
    expect(formatOptionLabel(pendingModel, 'real')).toContain('[pending export]')
    expect(formatArtifactBadge(pendingModel, 'real')).toEqual({
      label: 'Pending export',
      tone: 'pending',
    })

    expect(formatShortVariant('default')).toBe('')
    expect(formatShortVariant('tau06')).toBe('τ = 0.6')
    expect(formatShortVariant('band2')).toBe('uncertain CE ×2')
    expect(formatShortVariant('historical')).toBe('historical 20-ep')
    expect(classes.map(formatClassLabel)).toEqual(['Foreground', 'Background', 'Uncertain'])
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
    expect(shares.map((s) => s.label)).toEqual(['Foreground', 'Background', 'Uncertain'])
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
  it('renders project metadata and GitHub link while omitting internal hashes, prohibited links, and student IDs', () => {
    const html = renderToStaticMarkup(
      <div>
        <TopNavBar />
        <HeaderSection />
        <MethodSection classes={classes} />
        <FindingsSection models={models} />
        <FooterSection />
      </div>,
    )

    expect(html).toContain('sticky-topbar')
    expect(html).toContain('href="#demo"')
    expect(html).toContain('href="#method"')
    expect(html).toContain('href="#findings"')
    expect(html).toContain('aria-current="location"')
    expect(html).toContain('topbar-divider')
    expect(html).toContain('topbar-github-link')
    expect(html).toContain('<span>GitHub</span>')
    expect(html).not.toContain('GitHub Repository')

    expect(html).toContain(
      'SegPilot: Confidence and Label Efficiency in Semi-Supervised Semantic Segmentation',
    )
    expect(html).toContain('Zecheng Qiu')
    expect(html).toContain('Qinruo Liu')
    expect(html).toContain('Zihan Qu')
    expect(html).toContain('Macau University of Science and Technology')
    expect(html).not.toContain('Faculty of Innovation Engineering')
    expect(html).toContain(
      'SegPilot investigates confidence-based pseudo-labeling and label efficiency in semi-supervised semantic segmentation on Oxford-IIIT Pet through 15 controlled training runs using a compact U-Net.',
    )
    expect(html).toContain('Computer Vision (CS460)')
    expect(html).toContain('https://github.com/aaron-z-chiu/SegPilot')
    expect(html).toContain('https://www.robots.ox.ac.uk/~vgg/data/pets/')
    expect(html).not.toContain('Source Repository')
    expect(html).not.toContain('Project Attribution')
    expect(html).not.toMatch(/without analytics|no analytics/i)

    const footerOnlyHtml = renderToStaticMarkup(<FooterSection />)
    expect(footerOnlyHtml).toContain('License &amp; Attribution')
    expect(footerOnlyHtml).toContain('Privacy')
    expect(footerOnlyHtml).toContain('https://github.com/aaron-z-chiu/SegPilot/blob/main/LICENSE')
    expect(footerOnlyHtml).toContain('Apache License 2.0')
    expect(footerOnlyHtml).toContain('https://www.robots.ox.ac.uk/~vgg/data/pets/')
    expect(footerOnlyHtml).toContain(
      'Demonstration images are sourced from public-domain or CC0 materials.',
    )
    expect(footerOnlyHtml).toContain(
      'All image processing and model inference run locally in your browser. Uploaded images never leave your device. Cloudflare may collect traffic and performance metrics for website analytics.',
    )
    expect(footerOnlyHtml).not.toContain('Project Attribution')
    expect(footerOnlyHtml).not.toContain('Dataset &amp; Privacy')
    expect(footerOnlyHtml).not.toContain('Source Repository')
    expect(footerOnlyHtml).not.toContain('Zecheng Qiu')
    expect(footerOnlyHtml).not.toContain('Macau University of Science and Technology')

    // Ensure prohibited publication buttons, student IDs, and internal audit hashes do not appear
    expect(html).not.toMatch(/arxiv\.org/i)
    expect(html).not.toMatch(/huggingface\.co/i)
    expect(html).not.toMatch(/Download PDF|Read Paper|View Report/i)
    expect(html).not.toContain('85bbae97680c')
    expect(html).not.toContain('checkpoints/')
    expect(html).not.toMatch(/\(H[0-9]+\)/)
    expect(html).not.toContain('Boundary / uncertain')
    expect(html).toContain('Class 2 — Uncertain:')

    // Verify scientific benchmarks and historical baseline distinction render
    expect(html).toContain('61.86%')
    expect(html).toContain('61.70%')
    expect(html).toContain('Historical 20-ep baseline')
    expect(html).toContain('50.17%')
  })

  it('renders the interactive demonstration cleanly for ready real, mock, and pending fallback engines', () => {
    const realEngine = createRealEngine()
    const realHtml = renderToStaticMarkup(<InteractiveDemo engine={realEngine} />)
    expect(realHtml).toContain('Interactive Segmentation Demonstration')
    expect(realHtml).toContain('Side-by-Side')
    expect(realHtml).toContain('Single Model')
    expect(realHtml).toContain('Foreground')
    expect(realHtml).toContain('Background')
    expect(realHtml).toContain('Uncertain')
    expect(realHtml).not.toContain('Boundary / uncertain')
    expect(realHtml).toContain('Tabby cat photograph')
    expect(realHtml).toContain('Portuguese Water Dog photograph')
    expect(realHtml).toContain('Calico cat illustration')
    expect(realHtml).toContain('Terrier illustration')
    expect(realHtml).not.toContain('Browser Model Exports Pending')
    expect(realHtml).not.toContain('[pending export]')
    expect(realHtml).not.toContain('Development Simulation Mode')
    realEngine.dispose()

    const mockEngine = createMockEngine()
    const mockHtml = renderToStaticMarkup(<InteractiveDemo engine={mockEngine} />)
    expect(mockHtml).toContain('Simulated in dev')
    mockEngine.dispose()

    const pendingEngine: InferenceEngine = {
      ...createRealEngine(),
      models: models.map((m) => ({ ...m, artifact: { status: 'pending-export' as const } })),
    }
    const pendingHtml = renderToStaticMarkup(<InteractiveDemo engine={pendingEngine} />)
    expect(pendingHtml).toContain('Browser Model Exports Pending')
    expect(pendingHtml).toContain('[pending export]')
    pendingEngine.dispose()
  })

  it('rejects empty, malformed, and >16 MP oversized local files with actionable INVALID_IMAGE errors', async () => {
    const emptyFile = new File([], 'empty.png', { type: 'image/png' })
    await expect(decodeLocalImageFile(emptyFile)).rejects.toMatchObject({
      code: 'INVALID_IMAGE',
      message: 'The selected file is empty.',
    })

    const originalCreateImageBitmap = globalThis.createImageBitmap
    try {
      globalThis.createImageBitmap = (async () => {
        throw new Error('Decode error')
      }) as unknown as typeof createImageBitmap

      const malformedFile = new File([new Uint8Array([1, 2, 3, 4])], 'corrupt.png', {
        type: 'image/png',
      })
      await expect(decodeLocalImageFile(malformedFile)).rejects.toMatchObject({
        code: 'INVALID_IMAGE',
        message: 'Could not decode the selected file. Choose a valid PNG, JPEG, or WebP image.',
      })

      let closed = false
      globalThis.createImageBitmap = (async () => ({
        width: 4200,
        height: 4100,
        close() {
          closed = true
        },
      })) as unknown as typeof createImageBitmap

      const oversizedFile = new File([new Uint8Array([137, 80, 78, 71])], 'oversized-17mp.png', {
        type: 'image/png',
      })
      await expect(decodeLocalImageFile(oversizedFile)).rejects.toMatchObject({
        code: 'INVALID_IMAGE',
        message: 'Image exceeds the 16-megapixel browser processing limit. Choose a smaller image.',
      })
      expect(closed).toBe(true)
    } finally {
      globalThis.createImageBitmap = originalCreateImageBitmap
    }

    expect(describeErrorCode('INVALID_IMAGE')).toBe('Unsupported or oversized image')
    expect(describeErrorCode('LOAD_FAILED')).toBe('Model initialization failed')
    expect(describeErrorCode('INFERENCE_FAILED')).toBe('Segmentation inference failed')
  })
})
