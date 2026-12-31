import {
  InferenceError,
  type EngineKind,
  type ImagePixels,
  type Mask,
  type SegmentationClass,
} from '../contracts'
import { validateImage } from '../core/validation'
import { formatClassLabel, renderBlendedRgba } from './modelCatalogView'

const MAX_PIXELS = 16_000_000

export async function decodeLocalImageFile(file: File): Promise<ImagePixels> {
  if (!file || file.size === 0) {
    throw new InferenceError('INVALID_IMAGE', 'The selected file is empty.')
  }

  let bitmap: ImageBitmap
  try {
    bitmap = await createImageBitmap(file, { imageOrientation: 'from-image' })
  } catch {
    try {
      bitmap = await createImageBitmap(file)
    } catch {
      throw new InferenceError(
        'INVALID_IMAGE',
        'Could not decode the selected file. Choose a valid PNG, JPEG, or WebP image.',
      )
    }
  }

  try {
    const { width, height } = bitmap
    if (width < 1 || height < 1 || width * height > MAX_PIXELS) {
      throw new InferenceError(
        'INVALID_IMAGE',
        'Image exceeds the 16-megapixel browser processing limit. Choose a smaller image.',
      )
    }

    const canvas = document.createElement('canvas')
    canvas.width = width
    canvas.height = height
    const context = canvas.getContext('2d', { alpha: false })
    if (!context) {
      throw new InferenceError('INVALID_IMAGE', 'Browser 2D canvas context is unavailable.')
    }

    context.fillStyle = '#ffffff'
    context.fillRect(0, 0, width, height)
    context.drawImage(bitmap, 0, 0)

    const rgba = context.getImageData(0, 0, width, height).data
    const image: ImagePixels = { width, height, rgba }
    validateImage(image)
    return image
  } finally {
    bitmap.close()
  }
}

export function triggerCanvasDownload(canvas: HTMLCanvasElement, filename: string): void {
  canvas.toBlob((blob) => {
    if (!blob) return
    const url = URL.createObjectURL(blob)
    const link = document.createElement('a')
    link.href = url
    link.download = filename
    link.click()
    setTimeout(() => URL.revokeObjectURL(url), 1500)
  }, 'image/png')
}

export function buildDownloadFilename(
  engineKind: EngineKind,
  slug: string,
  viewKind: 'overlay' | 'mask' | 'comparison',
): string {
  const safeSlug = slug.replace(/[^a-zA-Z0-9_-]+/g, '-').replace(/^-|-$/g, '').toLowerCase()
  const prefix = engineKind === 'mock' ? 'segpilot-simulated' : 'segpilot'
  return `${prefix}-${safeSlug}-${viewKind}.png`
}

export type CompositePanelSpec = {
  title: string
  subtitle?: string
  mask?: Mask
  pureMask?: boolean
}

export function downloadCompositeComparison(options: {
  image: ImagePixels
  panels: readonly CompositePanelSpec[]
  classes: readonly SegmentationClass[]
  opacity: number
  engineKind: EngineKind
}): void {
  const { image, panels, classes, opacity, engineKind } = options
  if (panels.length === 0) return

  const pad = 20
  const gap = 16
  const headerHeight = engineKind === 'mock' ? 62 : 44
  const captionHeight = 44
  const footerHeight = 34

  const targetPanelWidth = Math.max(220, Math.min(420, image.width))
  const scale = targetPanelWidth / image.width
  const panelWidth = Math.round(image.width * scale)
  const panelHeight = Math.round(image.height * scale)

  const totalWidth = pad * 2 + panels.length * panelWidth + (panels.length - 1) * gap
  const totalHeight = pad * 2 + headerHeight + panelHeight + captionHeight + footerHeight

  const sheet = document.createElement('canvas')
  sheet.width = totalWidth
  sheet.height = totalHeight
  const ctx = sheet.getContext('2d')
  if (!ctx) return

  ctx.fillStyle = '#faf9f6'
  ctx.fillRect(0, 0, totalWidth, totalHeight)

  ctx.fillStyle = '#1f2328'
  ctx.font = '600 15px Georgia, serif'
  ctx.fillText('SegPilot — Semantic Segmentation Comparison', pad, pad + 16)

  ctx.fillStyle = '#5e6673'
  ctx.font = '12px system-ui, -apple-system, sans-serif'
  ctx.fillText(
    `Source resolution: ${image.width} × ${image.height} px · Overlay opacity: ${Math.round(opacity * 100)}%`,
    pad,
    pad + 34,
  )

  if (engineKind === 'mock') {
    ctx.fillStyle = '#8a5200'
    ctx.font = '600 11px system-ui, -apple-system, sans-serif'
    ctx.fillText(
      'DEVELOPMENT SIMULATION ONLY — Deterministic geometric mock masks (not neural network inference)',
      pad,
      pad + 51,
    )
  }

  const panelTop = pad + headerHeight
  for (let idx = 0; idx < panels.length; idx++) {
    const spec = panels[idx]
    const x = pad + idx * (panelWidth + gap)

    const offscreen = document.createElement('canvas')
    offscreen.width = image.width
    offscreen.height = image.height
    const offCtx = offscreen.getContext('2d')
    if (!offCtx) continue

    const pixels = renderBlendedRgba(image, spec.mask, classes, opacity, spec.pureMask ?? false)
    const buffer = new Uint8ClampedArray(pixels.length)
    buffer.set(pixels)
    offCtx.putImageData(new ImageData(buffer, image.width, image.height), 0, 0)

    ctx.fillStyle = '#ffffff'
    ctx.fillRect(x - 1, panelTop - 1, panelWidth + 2, panelHeight + 2)
    ctx.strokeStyle = '#cbc7be'
    ctx.lineWidth = 1
    ctx.strokeRect(x - 0.5, panelTop - 0.5, panelWidth + 1, panelHeight + 1)

    ctx.imageSmoothingEnabled = false
    ctx.drawImage(offscreen, x, panelTop, panelWidth, panelHeight)

    ctx.fillStyle = '#1f2328'
    ctx.font = '600 12px system-ui, -apple-system, sans-serif'
    ctx.fillText(spec.title, x, panelTop + panelHeight + 17, panelWidth)

    if (spec.subtitle) {
      ctx.fillStyle = '#5e6673'
      ctx.font = '11px system-ui, -apple-system, sans-serif'
      ctx.fillText(spec.subtitle, x, panelTop + panelHeight + 33, panelWidth)
    }
  }

  const legendY = panelTop + panelHeight + captionHeight + 16
  let cursorX = pad
  for (const cls of classes) {
    const displayLabel = formatClassLabel(cls)
    ctx.fillStyle = `rgb(${cls.rgb[0]}, ${cls.rgb[1]}, ${cls.rgb[2]})`
    ctx.fillRect(cursorX, legendY - 10, 12, 12)
    ctx.strokeStyle = 'rgba(31, 35, 40, 0.35)'
    ctx.strokeRect(cursorX + 0.5, legendY - 9.5, 11, 11)
    cursorX += 17
    ctx.fillStyle = '#424852'
    ctx.font = '11.5px system-ui, -apple-system, sans-serif'
    ctx.fillText(displayLabel, cursorX, legendY)
    cursorX += ctx.measureText(displayLabel).width + 20
  }

  triggerCanvasDownload(sheet, buildDownloadFilename(engineKind, 'strip', 'comparison'))
}
