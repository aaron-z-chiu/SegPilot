# SegPilot Website

Interactive academic project website for **SegPilot: Confidence and Label Efficiency in Semi-Supervised Semantic Segmentation** (Computer Vision CS460 course project, Macau University of Science and Technology).

The site runs all 16 research student U-Net checkpoints directly in the visitor's browser via self-hosted ONNX Runtime Web (WebAssembly SIMD). It supports single-model segmentation and side-by-side checkpoint comparison on curated public-domain examples or local images without transmitting user images to any server.

## Local Development

Requires **Node.js `^20.19.0` or `>=22.12.0`**. From `website/`:

```powershell
npm ci
npm run dev
```

By default, `npm run dev` connects to the real ONNX Runtime Web inference engine using the committed models in `public/models/`. For frontend-only layout work without running neural inference, set `VITE_SEGPILOT_ENGINE=mock` in an untracked `website/.env.development.local` file. Mock inference is stripped from production builds.

## Quality Checks and Production Build

From `website/`:

```powershell
npm run sync:inventory -- --check
npm run typecheck
npm test
npm run build
```

`npm run build` runs TypeScript verification, compiles the static bundle into `website/dist/`, and executes `scripts/check-assets.mjs` to verify all 16 ONNX model sizes and SHA-256 digests against `public/models/manifest.json`, the self-hosted WASM runtime, Cloudflare's 25 MiB per-file static asset limit, absence of mock code in production bundles, and `noindex, nofollow` directives.

To preview the production bundle locally under Cloudflare Workers Static Assets:

```powershell
npx wrangler deploy --dry-run
npx wrangler dev --local
```

## Model and Example Assets

- **ONNX Checkpoints (`public/models/`):** All 16 fixed-shape (`1×3×256×256`) FP32 student U-Net exports are tracked as ordinary Git files (`7,895,103` bytes / `7.53 MiB` each; `120.47 MiB` total) so fresh checkouts and CI builds require no external model storage or Git LFS. Models download lazily on demand and use a two-session LRU cache.
- **Demonstration Examples (`public/examples/`):** Includes two U.S. Federal Government public-domain pet photographs (presented honestly without ground-truth trimaps) and two original CC0 SegPilot geometric illustrations with reference three-class trimaps. Full source and license records are documented in [`public/examples/ATTRIBUTION.txt`](public/examples/ATTRIBUTION.txt). No Oxford-IIIT Pet Dataset images are redistributed.

## Browser Requirements

- Secure context (`https://` in production, or `http://localhost` / `http://127.0.0.1` locally) for Web Crypto SHA-256 model verification (`crypto.subtle`).
- Modern browser supporting WebAssembly SIMD, HTML5 Canvas / `OffscreenCanvas`, and `createImageBitmap`.
- Verified in Chromium on Windows; Safari, Firefox, and physical mobile devices have not been formally benchmarked.

## Cloudflare Workers Deployment

`wrangler.jsonc` configures Cloudflare Workers Static Assets for Worker `segpilot-demo` serving `./dist` on custom domain `segpilot.zecqiu.com`, with `workers_dev` and `preview_urls` disabled and `X-Robots-Tag: noindex, nofollow` applied via `public/_headers`.

For **Cloudflare Workers Builds** (GitHub integration):

| Setting | Value |
| --- | --- |
| Worker name | `segpilot-demo` |
| GitHub repository | `aaron-z-chiu/SegPilot` |
| Production branch | `website` |
| Root directory | `website` |
| Build command | `npm ci && npm run build` |
| Deploy command | `npx wrangler deploy` |
| Custom domain | `segpilot.zecqiu.com` |
| Preview builds | Disabled |

## Technical Documentation

- [Requirements](docs/REQUIREMENTS.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Inference API Contract](docs/API_CONTRACT.md)
- [Infrastructure Handover](docs/INFRA_HANDOVER.md)
- [UI Handover](docs/UI_HANDOVER.md)
- [Phase 1A Chromium Validation](docs/PHASE1A_BROWSER_VALIDATION.md)
- [Phase 2B Release Handover](docs/RELEASE_HANDOVER.md)
