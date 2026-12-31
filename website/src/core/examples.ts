import { InferenceError, type ExampleInfo, type ExampleData } from '../contracts'

const credit = 'Original SegPilot illustration and trimap (CC0 1.0)'
export const examples = [
  { id: 'calico-illustration', title: 'Calico cat illustration', width: 416, height: 300, provenance: 'permitted', credit, hasGroundTruth: true },
  { id: 'terrier-illustration', title: 'Terrier illustration', width: 304, height: 416, provenance: 'permitted', credit, hasGroundTruth: true },
] as const satisfies readonly ExampleInfo[]

async function readPixels(example: ExampleInfo, filename: string, signal: AbortSignal) {
  const response = await fetch(`${import.meta.env.BASE_URL}examples/${example.id}-${filename}.png`, { signal })
  if (!response.ok) throw new Error('Could not download the example file.')
  const bitmap = await createImageBitmap(await response.blob(), { colorSpaceConversion: 'none' })
  try {
    if (bitmap.width !== example.width || bitmap.height !== example.height) throw new Error('Example dimensions differ.')
    const canvas = new OffscreenCanvas(bitmap.width, bitmap.height)
    const context = canvas.getContext('2d', { alpha: false, willReadFrequently: true })
    if (!context) throw new Error('The browser could not initialize its image decoder.')
    context.drawImage(bitmap, 0, 0)
    return context.getImageData(0, 0, bitmap.width, bitmap.height).data
  } finally {
    bitmap.close()
  }
}

export async function readExample(id: string, signal: AbortSignal): Promise<ExampleData> {
  const example = examples.find((entry) => entry.id === id)
  if (!example) throw new InferenceError('EXAMPLE_NOT_FOUND', 'Unknown example image.')
  const [rgba, trimap] = await Promise.all([
    readPixels(example, 'image', signal),
    readPixels(example, 'trimap', signal),
  ])
  const { width, height } = example
  const labels = new Uint8Array(width * height)
  for (let i = 0; i < labels.length; i++) {
    const offset = i * 4
    const value = trimap[offset]
    if (value < 1 || value > 3 || value !== trimap[offset + 1] || value !== trimap[offset + 2]) {
      throw new Error('Expected a grayscale trimap with values 1, 2 and 3.')
    }
    labels[i] = value - 1
  }
  return { image: { width, height, rgba }, groundTruth: { width, height, labels } }
}
