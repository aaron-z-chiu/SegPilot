import { InferenceError, type ImagePixels } from '../contracts'
import { models } from './catalog'

export function requireModel(id: string) {
  const model = models.find((item) => item.id === id)
  if (!model) throw new InferenceError('MODEL_NOT_FOUND', 'Unknown segmentation model.')
  return model
}

export function checkRequest(disposed: boolean, signal?: AbortSignal) {
  if (disposed) throw new InferenceError('DISPOSED', 'This inference engine has been disposed.')
  if (signal?.aborted) throw new InferenceError('CANCELLED', 'The request was cancelled.')
}

export function validateImage({ width, height, rgba }: ImagePixels) {
  if (!Number.isSafeInteger(width) || !Number.isSafeInteger(height) ||
      width < 1 || height < 1 || width * height > 16_000_000 ||
      rgba.length !== width * height * 4) {
    throw new InferenceError('INVALID_IMAGE', 'Expected a valid RGBA image of at most 16 megapixels.')
  }
}

export function validateComparison(ids: readonly [string, string]) {
  if (ids[0] === ids[1]) throw new InferenceError('INVALID_COMPARISON', 'Choose two different models.')
}
