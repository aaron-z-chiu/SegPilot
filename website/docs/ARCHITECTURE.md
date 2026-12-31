# Website architecture

Vite builds a static React and TypeScript application in `website/dist`. React consumes a framework-independent contract. ONNX Runtime Web is pinned in the lockfile for the next infrastructure phase. The Phase 0 real adapter reports unavailable models until exports and runtime wiring pass validation.

```mermaid
flowchart LR
  File["Local image or permitted example"] --> UI["React UI and canvas"]
  UI --> Contract["InferenceEngine contract"]
  Contract --> Mock["Local development mock"]
  Contract --> ORT["ONNX Runtime Web adapter"]
  Static["Cloudflare static model and runtime assets"] --> ORT
  ORT --> Mask["Source-aligned class mask"]
  Mock --> Mask
  Mask --> UI
```

## Browser inference plan

- Use the checkpoint's student `model` state. It is a 1,964,131-parameter U-Net with base width 16, depth 4, GroupNorm, bilinear decoder interpolation and three logits per pixel. The evaluator never substitutes the EMA teacher.
- Match the research preprocessing. Decode as RGB, resize to 256×256 using the training pipeline's PIL bilinear behavior, scale channels to [0,1], and normalize with means [0.485, 0.456, 0.406] and standard deviations [0.229, 0.224, 0.225]. Use NCHW float32. Validate browser resize against Python fixtures because browser canvas interpolation can differ from PIL. Maintain orientation and alpha handling at decode time.
- Export fixed-shape student logits, initially float32, then compare logits and masks with Python float32 and separately characterize differences from the original bfloat16 evaluator. Confirm GroupNorm and resize parity. Argmax logits per pixel and return a nearest-neighbor projected mask at decoded image dimensions. Resize validation masks with nearest-neighbor only.
- Start with the default seed-42 pair. Validate WASM before optional WebGPU acceleration. Use a worker for actual inference if needed to keep the UI responsive. Benchmark time, memory and browser compatibility before selecting acceleration. Self-host required runtime assets. Start with single-thread WASM unless thread isolation and browser support are verified.
- Load only selected models, cache ready sessions per engine, deduplicate concurrent session creation, evict bounded idle sessions and release them on disposal. Plan for active work and cancellation without invalidating other requests. Run comparison sequentially by default to bound peak memory. Keep request coordination inside the client engine.

## Source record and assets

`scripts/sync-inventory.mjs` generates the browser-safe inventory from the frozen manifest, summary, per-run metrics and historical test JSON. It reads model provenance as paths and digests; it does not copy weights. `src/core/inventory.ts` ships with the app and is type-checked against the shared contract. The artifact state is pending export for all 16 entries. Treat research metrics as recorded offline test results, never as mock evaluations.

`public/models` and `public/examples` reserve static asset paths. Phase 0 uses a procedural image and mask inside the mock. Research figures and diagnostic caches were inspected as sources for palette, metrics and potential examples. Copy no third-party examples until rights and attribution are recorded. The Vite app is single-page with no client routes or asset fallback. Missing ONNX files should return a real 404.

Cloudflare Workers Static Assets serves only `dist`. There is no Worker script. The custom domain is declared in Wrangler for later deployment. Keep each ONNX and runtime asset under Cloudflare's [25 MiB per-file limit](https://developers.cloudflare.com/workers/platform/limits/#static-assets), and confirm real HTTP headers and asset loads when staging is authorized. The registered prototype's mock and uptime/performance are local development concerns.

References: [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/), [Vite](https://vite.dev/guide/), [Workers Static Assets](https://developers.cloudflare.com/workers/static-assets/), and [Cloudflare static headers](https://developers.cloudflare.com/workers/static-assets/headers/).
