# Inference engine contract

`src/contracts/index.ts` is the shared source of truth and contains no React or ONNX imports. The UI gets its engine from `src/core/engine.ts`. Production always selects `real`. Local development also defaults to `real` (via `.env.development`) and can optionally select `mock` by setting `VITE_SEGPILOT_ENGINE=mock` in `.env.development.local`. A production build flag cannot enable mock inference.

| Member | Behavior |
| --- | --- |
| `kind`, `models`, `classes`, `examples` | Synchronous read-only catalog. `ModelInfo.artifact.status` describes real artifact readiness. Development simulation can exercise pending models. |
| `loadModel(id, options?)` | Lazily prepare a model. Repeated loads reuse the prepared session. Emit loading progress from 0 to 1 or `null` when unavailable, then ready. |
| `loadExample(id, options?)` | Return decoded image pixels and an optional source-aligned class mask. Metadata specifies synthetic or permitted provenance. |
| `segment(image, id, options?)` | Prepare model as needed, emit running and complete, return a result with engine kind, model ID and aligned mask. |
| `compare(image, [first, second], options?)` | Use the same image and return results in requested order. Distinct model IDs are required. A failure rejects the comparison as a whole. |
| `dispose()` | Terminal and idempotent. Clear the session cache and mark the engine unusable. Outstanding operations must not return success once they observe disposal. |

## Pixels and display

`ImagePixels` contains decoded width, height and opaque RGBA bytes in row order. The UI applies image orientation and composites transparency over white. The contract supports up to 16 megapixels. A mask uses one unsigned byte per decoded source pixel in row order, with dimensions equal to those of the supplied image. Neither masks nor ground truth contain RGB colors. Resize label maps with nearest-neighbor. The UI uses `classes` to color masks (displaying class 2 as `Uncertain` to distinguish trimap region overlap from geometric contour Boundary F1 without altering the contract schema or color tuple) and blends them with displayed pixels using a common opacity. Raw trimap classes 1/2/3 map to mask values 0/1/2 for foreground, background and uncertain. The class colors come from `scripts/audit_continuation_data.py`.

## Progress and errors

Pass an optional `AbortSignal` and `onStatus` callback to each request. Status is per model and scoped to that request. A cache hit can emit ready directly. Keep the current UI request ID or signal so completion from a stale request cannot overwrite newer results. Disposal and abort reject with `DISPOSED` or `CANCELLED`; use `InferenceError.code` for errors, and `message` for a short visible explanation. Codes distinguish unknown models or examples, unavailable artifacts, malformed images/comparisons and load/runtime failures. The real engine serializes requests and retains the two most recently used sessions. Cancellation stops downloads and suppresses results from in-flight WASM calls.

Every result identifies `engine: 'mock' | 'real'`. Mark simulated results visibly and use a clear filename for simulated downloads. The mock's masks are deterministic geometry meant for layout testing. Delay and load/inference failure are tunable with `MockOptions`. The synthetic example contains deterministic fixture ground truth. Research metrics in `ModelInfo.metrics` are original benchmark values and use the documented test split and units, even when the engine simulates inference.

Keep edits to this contract on the infrastructure side. Document proposals and agree on changes before the UI switches to them.
