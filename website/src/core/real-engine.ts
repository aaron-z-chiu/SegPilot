import { InferenceError, type InferenceEngine } from '../contracts'
import { classes, models } from './catalog'
import { checkRequest, requireModel, validateComparison, validateImage } from './validation'

/** Phase 0 placeholder. The real ONNX adapter will implement this contract. */
export function createRealEngine(): InferenceEngine {
  let disposed = false
  const loadModel: InferenceEngine['loadModel'] = async (id, options) => {
    checkRequest(disposed, options?.signal)
    requireModel(id)
    throw new InferenceError('MODEL_UNAVAILABLE', 'Browser model exports are not available yet.')
  }
  return {
    kind: 'real',
    models,
    examples: [],
    classes,
    loadModel,
    async loadExample(_id, options) {
      checkRequest(disposed, options?.signal)
      throw new InferenceError('EXAMPLE_NOT_FOUND', 'No public examples are available yet.')
    },
    async segment(image, id, options) {
      checkRequest(disposed, options?.signal)
      validateImage(image)
      await loadModel(id, options)
      throw new InferenceError('INFERENCE_FAILED', 'The ONNX adapter is not initialized.')
    },
    async compare(image, ids, options) {
      checkRequest(disposed, options?.signal)
      validateComparison(ids)
      validateImage(image)
      requireModel(ids[1])
      await loadModel(ids[0], options)
      throw new InferenceError('INFERENCE_FAILED', 'The ONNX adapter is not initialized.')
    },
    dispose() { disposed = true },
  }
}
