# Infrastructure handover

Phase 1A was implemented on `website-infra` (`71ad642`) and integrated with the Phase 1B academic frontend (`website-ui`, `a613f9a`) on the `website` integration branch (`SegPilot-Website`). See [`RELEASE_HANDOVER.md`](RELEASE_HANDOVER.md) for the consolidated Phase 2B release review and deployment checklist.

| Owner | Files |
| --- | --- |
| Codex | `src/contracts`, `src/core`, `src/mocks`, `src/main.tsx`, `public/models`, `public/examples`, `scripts`, build and deployment config, infrastructure tests, architecture and API docs, this handover |
| Antigravity | `src/ui`, `src/styles`, `src/App.tsx`, UI-specific tests, `docs/UI_HANDOVER.md` |
| Shared | `docs/REQUIREMENTS.md` and contract change proposals |

## Integration

- Use `await createEngine()` from `src/core/engine.ts`. It defaults to the real engine. Set `VITE_SEGPILOT_ENGINE=mock` in `.env.development.local` for frontend-only work. Production bundles exclude the mock.
- Use the existing engine contract to list models and examples, load a model or example, run `segment` or `compare`, and dispose of the engine on unmount. Keep one instance per mounted demo. Pass an abort signal and an `onStatus` callback per user request.
- Supply already oriented, opaque RGBA pixels at decoded image dimensions. The maximum input is 16 million pixels. Render the returned row-major labels at those same dimensions. The model output is 256×256 and the engine projects it to the source size using nearest-neighbor sampling.
- Downloads start when a model is requested. The engine checks size and SHA-256 before creating a session, serializes requests, and caches the two most recently used sessions. Cancellation stops downloads and discards aborted results. A WASM call already in progress runs to completion before its session can be released.
- The production engine downloads same-origin assets. It performs all image and mask processing in the browser. There are no image uploads or remote inference endpoints.
- The contract has no deviations and requires no migration. Use the generated `inventory.research` for the recorded three-seed principal comparison, the 5%, 10%, and 20% label-budget results, and the uncertain-class CE×2 control.

## Model and example inventory

The catalog contains the 15 formal checkpoints and the historical 20-epoch supervised baseline. The default comparison uses the 60-epoch 10% supervised and confidence-weighted runs, both with seed 42. The catalog also covers the remaining budget and method runs, the confidence threshold variant, both uncertain-class reweighting runs, and the supervised and confidence-weighted pairs for seeds 43 and 44. The artifacts all restore the student state.

`public/models/manifest.json` records every ONNX filename, byte count, ONNX SHA-256 and source checkpoint SHA-256. `src/core/inventory.ts` links that provenance to the frozen evaluation records. The 16 fixed-shape FP32 ONNX opset 17 files total 126,321,648 bytes. Each is 7,895,103 bytes (7.53 MiB).

The public examples in `public/examples/` comprise two U.S. Federal Government public-domain pet photographs (`tabby-cat-photo.jpg`, `water-dog-photo.jpg`, presented without ground-truth trimaps) and two original CC0 SegPilot illustrations (`calico-illustration`, `terrier-illustration`) with generated three-class reference trimaps and recorded provenance. Two Oxford-IIIT Pet photos were used only as local `.qa/` validation inputs and are not redistributed. [Example attribution](../public/examples/ATTRIBUTION.txt), [Oxford-IIIT Pet dataset and terms](https://www.robots.ox.ac.uk/~vgg/data/pets/).

## Tracking or reproducing the model assets

All 16 validated ONNX binaries are committed as ordinary Git files under `website/public/models/` so that clean checkouts and Cloudflare Workers Builds have complete static assets without Git LFS or external storage. The build checks every installed `.onnx` file against `public/models/manifest.json`.

From `website/`, point `$research` at the checkout holding the checkpoints and dataset. Use a separate Python 3.13 environment and keep the training environment intact.

```powershell
$research = 'C:\Users\Aaron\Desktop\SegPilot'
$exportEnv = Join-Path $research '.tools\website-export'
python -m venv $exportEnv
$exportPython = Join-Path $exportEnv 'Scripts\python.exe'
& $exportPython -m pip install torch==2.14.1+cpu --index-url https://download.pytorch.org/whl/cpu
& $exportPython -m pip install -r scripts/export-requirements.txt
& $exportPython -B scripts/export_models.py --root $research --data-root "$research\data" --principal-only
& $exportPython -B scripts/export_models.py --root $research --data-root "$research\data"
npm ci
npm run sync:inventory -- --check
npm test
npm run build
```

If an intentional re-export changes serialized ONNX bytes, run `npm run sync:inventory -- --record-exports` after validation to refresh the digest and catalog together. Review and commit the generated metadata. `scripts/generate_examples.py` reproduces the committed illustration files. The export records and local fixtures are generated under ignored `website/.qa/`. To rerun Chromium/WebAssembly validation, start `npm run dev` on localhost and open `/tests/browser/`.

## Validation

Native ONNX Runtime 1.32.0 on Windows passed all 96 model and image combinations against PyTorch 2.14.1 CPU FP32. The largest absolute logit error was 0.000374. The minimum 256×256 mask agreement was 99.9985%.

Chromium 159 on Windows (24 logical cores) ran ONNX Runtime Web 1.31.1 with one WASM thread and no cross-origin isolation. All six decoded RGB fixtures produced bit-for-bit equal FP32 preprocessing tensors. All 96 combinations returned finite 1×3×256×256 logits with correct class order. The largest absolute error was 0.003984 and the largest per-image mean absolute error was 0.000223. Minimum agreement was 99.9954% on the model grid and 99.9947% after projection onto the 190×300 source photo. The browser harness checks a 0.005 maximum absolute logit error and 99.99% minimum label agreement. It also verified both illustration trimaps, ordered comparison, cancellation and disposal.

[Per-model Chromium timings and numerical results](PHASE1A_BROWSER_VALIDATION.md). These are localhost measurements on one desktop. The first session includes the first WASM download and initialization. Later session loads reuse the runtime. The image timings include resize, normalization, inference, argmax and source projection.

## Deployment settings and remaining checks

- `wrangler.jsonc` configures Worker `segpilot-demo` to serve `dist/` as Cloudflare Workers Static Assets, disables `workers_dev` and `preview_urls`, and declares custom domain `segpilot.zecqiu.com`. The build verifies asset checksums, noindex metadata, the header file and the 25 MiB per-asset limit. The self-hosted WASM binary is 14,848,852 bytes (14.16 MiB). The WASM loader is 24,738 bytes and its lazy JS wrapper is about 76.85 kB. [Cloudflare Static Assets limits](https://developers.cloudflare.com/workers/platform/limits/#static-assets), [ONNX Runtime Web session options](https://onnxruntime.ai/docs/tutorials/web/env-flags-and-session-options.html).
- Wrangler's local preview served WASM as `application/wasm`, returned HTTP 404 for a missing model, and applied `X-Robots-Tag: noindex, nofollow`. The built production bundle rendered both principal model masks and the example trimap in Chromium. A second smoke test segmented a file selected from disk in single-model mode. The local server received only static asset requests during that test. `wrangler deploy --dry-run` passed.
- Hosting requires HTTPS (localhost works during development), WebAssembly SIMD and modern browser APIs. Safari, Firefox and mobile performance remain unverified. WASM runs on the main thread. Very large source images can take longer to process. WebGPU is outside the implemented path.
- Parity uses FP32 and identical decoded RGB bytes. Browser image decoding and orientation occur upstream. The frozen experiment metrics come from the original evaluator, and the browser validation does not establish equivalence to a CUDA mixed-precision run.
- The public site is available at `segpilot.zecqiu.com`. The [release handover](RELEASE_HANDOVER.md) records the production settings and verification procedure for the `website` branch.
