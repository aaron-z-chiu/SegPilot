import * as ort from 'onnxruntime-web/wasm'
import wasmUrl from 'onnxruntime-web/ort-wasm-simd-threaded.wasm?url'
import moduleUrl from 'onnxruntime-web/ort-wasm-simd-threaded.mjs?url'

ort.env.wasm.numThreads = 1
ort.env.wasm.wasmPaths = {
  wasm: new URL(wasmUrl, location.href).href,
  mjs: new URL(moduleUrl, location.href).href,
}

export type WebSession = ort.InferenceSession

export async function initWasm(bytes: Uint8Array): Promise<WebSession> {
  const session = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'] })
  if (session.inputNames.join() !== 'image' || session.outputNames.join() !== 'logits') {
    await session.release()
    throw new Error('Unexpected tensor names in the model.')
  }
  return session
}

export async function runWasm(session: WebSession, tensor: Float32Array): Promise<Float32Array> {
  const input = new ort.Tensor('float32', tensor, [1, 3, 256, 256])
  try {
    const outputs = await session.run({ image: input })
    try {
      const { logits } = outputs
      if (!logits || logits.dims.join() !== '1,3,256,256' ||
          !(logits.data instanceof Float32Array) || !logits.data.every(Number.isFinite)) {
        throw new Error('Unexpected segmentation logits.')
      }
      return logits.data.slice()
    } finally {
      for (const output of Object.values(outputs)) output.dispose()
    }
  } finally {
    input.dispose()
  }
}
