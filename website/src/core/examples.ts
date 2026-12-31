import { InferenceError, type ExampleInfo, type ExampleData } from '../contracts'

type BundledExample = ExampleInfo & {
  imageFile: string
  trimapFile?: string
}

const illustrationCredit = 'Original SegPilot illustration and trimap (CC0 1.0)'

const catalog: readonly BundledExample[] = [
  {
    id: 'tabby-cat-photo',
    title: 'Tabby cat photograph',
    width: 600,
    height: 400,
    provenance: 'permitted',
    credit: 'Official White House photograph by Jill Biden (U.S. Federal Government Public Domain)',
    hasGroundTruth: false,
    imageFile: 'tabby-cat-photo.jpg',
  },
  {
    id: 'water-dog-photo',
    title: 'Portuguese Water Dog photograph',
    width: 400,
    height: 600,
    provenance: 'permitted',
    credit: 'Official White House photograph by Chuck Kennedy (U.S. Federal Government Public Domain)',
    hasGroundTruth: false,
    imageFile: 'water-dog-photo.jpg',
  },
  {
    id: 'calico-illustration',
    title: 'Calico cat illustration',
    width: 416,
    height: 300,
    provenance: 'permitted',
    credit: illustrationCredit,
    hasGroundTruth: true,
    imageFile: 'calico-illustration-image.png',
    trimapFile: 'calico-illustration-trimap.png',
  },
  {
    id: 'terrier-illustration',
    title: 'Terrier illustration',
    width: 304,
    height: 416,
    provenance: 'permitted',
    credit: illustrationCredit,
    hasGroundTruth: true,
    imageFile: 'terrier-illustration-image.png',
    trimapFile: 'terrier-illustration-trimap.png',
  },
]

export const examples: readonly ExampleInfo[] = catalog.map(
  ({ imageFile: _imageFile, trimapFile: _trimapFile, ...info }) => info,
)

async function readPixels(example: ExampleInfo, filename: string, signal: AbortSignal) {
  const response = await fetch(`${import.meta.env.BASE_URL}examples/${filename}`, { signal })
  if (!response.ok) throw new Error('Could not download the example file.')
  const bitmap = await createImageBitmap(await response.blob(), { colorSpaceConversion: 'none' })
  try {
    if (bitmap.width !== example.width || bitmap.height !== example.height) {
      throw new Error('Example dimensions differ.')
    }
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
  const entry = catalog.find((item) => item.id === id)
  if (!entry) throw new InferenceError('EXAMPLE_NOT_FOUND', 'Unknown example image.')
  const { width, height } = entry
  if (!entry.trimapFile) {
    const rgba = await readPixels(entry, entry.imageFile, signal)
    return { image: { width, height, rgba } }
  }
  const [rgba, trimap] = await Promise.all([
    readPixels(entry, entry.imageFile, signal),
    readPixels(entry, entry.trimapFile, signal),
  ])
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
