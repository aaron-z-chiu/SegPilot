# Website architecture

Vite builds a static React and TypeScript application in `website/dist`. React consumes the framework-independent inference contract. The production adapter runs ONNX Runtime Web in the browser. The mock remains available for frontend development.

```mermaid
flowchart LR
  File["Local image or permitted example"] --> UI["React UI and canvas"]
  UI --> Contract["InferenceEngine contract"]
  Contract --> Mock["Development mock"]
  Contract --> ORT["ONNX Runtime Web adapter"]
  Static["Same-origin model and runtime assets"] --> ORT
  ORT --> Mask["Source-aligned class mask"]
  Mock --> Mask
  Mask --> UI
```

## Browser inference

- The export uses the checkpoint's student `model` state. The model is a 1,964,131-parameter U-Net with base width 16, depth 4, GroupNorm, bilinear decoder interpolation and three logits per pixel.
- The UI supplies oriented, opaque RGBA pixels. The engine matches Pillow 13 RGB bilinear resizing at 256×256, including the per-pass RGB8 rounding. It scales to [0,1] and normalizes NCHW float32 channels with means [0.485, 0.456, 0.406] and standard deviations [0.229, 0.224, 0.225].
- The adapter downloads and verifies a model on first request and lazily initializes ONNX Runtime Web. The Vite build includes the WASM runtime and loader. Single-thread WASM runs without cross-origin isolation. A two-session LRU cache and a serialized request queue bound simultaneous session use.
- The model returns logits with shape 1×3×256×256. Argmax uses class order foreground, background, uncertain. The source-aligned mask uses nearest-neighbor projection and class bytes 0, 1, and 2. The engine provides status events, cancellation, and typed errors through the unchanged contract. User image data is used only inside the browser.

## Source records and assets

`scripts/sync-inventory.mjs` generates the catalog and experimental metadata from the frozen manifest, summary, per-run metrics and historical test JSON. `public/models/manifest.json` records provenance and hashes for the 16 ONNX student artifacts tracked in `public/models/`. `public/examples` contains two U.S. Federal Government public-domain pet photographs (without ground truth) and two original CC0 illustrations with matching three-class reference trimaps. Local Oxford image fixtures and PyTorch reference tensors live in ignored `.qa/`.

Cloudflare Workers Static Assets (`segpilot-demo` in `wrangler.jsonc`) serves `dist`. The Wrangler config declares the custom domain `segpilot.zecqiu.com` and disables `workers.dev` and preview URLs. The build verifies sizes and hashes and checks that the page and response header rules carry noindex directives. Assets use ordinary static paths and missing model files return 404. [Infrastructure handover](INFRA_HANDOVER.md), [Release handover](RELEASE_HANDOVER.md), [Workers Static Assets](https://developers.cloudflare.com/workers/static-assets/).
