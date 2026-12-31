import type { ImagePixels, Mask } from '../contracts'
import { validateImage } from './validation'

export const modelSize = 256
const pixels = modelSize * modelSize
const precision = 2 ** 22
const means = [0.485, 0.456, 0.406].map(Math.fround)
const deviations = [0.229, 0.224, 0.225].map(Math.fround)

// Pillow's separable RGB8 bilinear resampler uses a wider support on downsampling
// and quantizes normalized weights and intermediate pixel values in each pass.
function coefficients(size: number) {
  const scale = size / modelSize
  const support = Math.max(1, scale)
  const inverseSupport = 1 / support
  return Array.from({ length: modelSize }, (_, i) => {
    const center = (i + 0.5) * scale
    const start = Math.max(0, Math.trunc(center - support + 0.5))
    const end = Math.min(size, Math.trunc(center + support + 0.5))
    const weights = new Float64Array(end - start)
    let sum = 0
    for (let j = 0; j < weights.length; j++) {
      weights[j] = Math.max(0, 1 - Math.abs((j + start - center + 0.5) * inverseSupport))
      sum += weights[j]
    }
    return { start, weights: weights.map((weight) => Math.floor(weight / sum * precision + 0.5)) }
  })
}

function roundedRgb(value: number) {
  return Math.min(255, Math.max(0, Math.floor(value / precision + 0.5)))
}

export function preprocess(image: ImagePixels): Float32Array {
  validateImage(image)
  const { width, height, rgba } = image
  // Pillow 13 switches pass order for tall inputs. The first pass rounds to RGB8,
  // so the second pass must consume the same intermediate values as Pillow.
  const verticalFirst = height > modelSize && height - modelSize > 2 * (width - modelSize)
  const primary = coefficients(verticalFirst ? height : width)
  const secondary = coefficients(verticalFirst ? width : height)
  const primaryStride = verticalFirst ? width * 4 : 4
  const secondaryStride = verticalFirst ? 4 : width * 4
  const outputPrimaryStride = verticalFirst ? modelSize : 1
  const outputSecondaryStride = verticalFirst ? 1 : modelSize
  const output = new Float32Array(3 * pixels)
  const row = new Uint8Array(modelSize * 3)
  const accum = new Float64Array(row.length)
  let lastLine = -1

  // Keep only one intermediate line, even for large inputs.
  for (let line = 0; line < modelSize; line++) {
    const { start, weights } = secondary[line]
    accum.fill(0)
    for (let k = 0; k < weights.length; k++) {
      const sourceLine = start + k
      if (sourceLine !== lastLine) {
        const sourceOffset = sourceLine * secondaryStride
        for (let x = 0; x < modelSize; x++) {
          const filter = primary[x]
          let red = 0, green = 0, blue = 0
          for (let j = 0; j < filter.weights.length; j++) {
            const source = sourceOffset + (filter.start + j) * primaryStride
            const weight = filter.weights[j]
            red += rgba[source] * weight
            green += rgba[source + 1] * weight
            blue += rgba[source + 2] * weight
          }
          row[x * 3] = roundedRgb(red)
          row[x * 3 + 1] = roundedRgb(green)
          row[x * 3 + 2] = roundedRgb(blue)
        }
        lastLine = sourceLine
      }
      for (let i = 0; i < row.length; i++) accum[i] += row[i] * weights[k]
    }
    for (let x = 0; x < modelSize; x++) {
      const target = line * outputSecondaryStride + x * outputPrimaryStride
      for (let channel = 0; channel < 3; channel++) {
        const scaled = Math.fround(roundedRgb(accum[x * 3 + channel]) / 255)
        output[channel * pixels + target] =
          Math.fround(Math.fround(scaled - means[channel]) / deviations[channel])
      }
    }
  }
  return output
}

export function classify(logits: Float32Array): Uint8Array {
  const labels = new Uint8Array(pixels)
  for (let i = 0; i < pixels; i++) {
    let label = 0
    let logit = logits[i]
    for (let c = 1; c < 3; c++) {
      if (logits[c * pixels + i] > logit) {
        label = c
        logit = logits[c * pixels + i]
      }
    }
    labels[i] = label
  }
  return labels
}

export function alignMask(grid: Uint8Array, width: number, height: number): Mask {
  if (width === modelSize && height === modelSize) return { width, height, labels: grid }
  const labels = new Uint8Array(width * height)
  const columns = Int32Array.from({ length: width }, (_, x) => Math.floor((x + 0.5) * modelSize / width))
  for (let y = 0; y < height; y++) {
    const offset = Math.floor((y + 0.5) * modelSize / height) * modelSize
    for (let x = 0; x < width; x++) labels[y * width + x] = grid[offset + columns[x]]
  }
  return { width, height, labels }
}
