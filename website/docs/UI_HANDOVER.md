# UI Handover — Phase 1B Academic Frontend

This document records the Phase 1B academic frontend implementation (`a613f9a`) and its Phase 2A integration with the production ONNX Runtime Web inference engine (`71ad642`) on the `website` branch. For the final release review and deployment instructions, see [`RELEASE_HANDOVER.md`](RELEASE_HANDOVER.md).

---

## 1. Visual Design Rationale

The interface is designed as an editorial university research project page rather than a commercial AI product or dashboard:

- **Palette and Surfaces:** Uses a warm paper background (`#faf9f6`) paired with crisp white figure, table, and canvas frames (`#ffffff`), subtle stone secondary surfaces (`#f3f1ec`), hairline rules (`#dedad0` / `#c5c0b4`), and restrained `3px`–`4px` corner radii. No dark backgrounds, neon accents, gradients, glassmorphism, or decorative graphics are used.
- **Typography:** Combines scholarly serif headings (`Iowan Old Style`, `Palatino Linotype`, `Georgia`, serif) with neutral system sans-serif controls/prose and tabular monospace numerals (`font-variant-numeric: tabular-nums`) for quantitative metrics, seed comparisons, epoch indices, and image dimensions. No external webfont requests are made, preserving offline reliability and visitor privacy.
- **Accent and Class Colors:** Uses an understated slate-navy primary accent (`#24486a`) harmonized with the paper's framework diagram and the background segmentation class color. Trimap class swatches are sourced dynamically from `engine.classes` (`Foreground` `rgb(219, 115, 36)`, `Background` `rgb(39, 63, 88)`, `Uncertain` `rgb(244, 211, 82)`) with crisp borders so the yellow uncertain class remains legible against light surfaces. Display formatting maps class 2 to `Uncertain` across legends, pixel-share readouts, method prose, and composite PNG exports without modifying the shared TypeScript contract.
- **Hierarchy:** Keeps the academic title block compact—displaying project title, authors, affiliation, CS460 course project designation, concise abstract, section navigation, and the GitHub repository button (omitting Report, Paper, arXiv, Hugging Face links, and student IDs)—so the interactive demonstration leads the page experience.

---

## 2. Component Structure

All Phase 1B changes stay strictly within Antigravity-owned paths (`src/App.tsx`, `src/ui/`, `src/styles/`, `tests/ui.test.tsx`, and `docs/UI_HANDOVER.md`), leaving `src/contracts/`, `src/core/`, `src/mocks/`, `src/main.tsx`, `index.html`, `package.json`, and `package-lock.json` untouched for conflict-free branch integration.

```text
website/
├── src/
│   ├── App.tsx                           # Top-level lifecycle, engine creation/disposal, section layout
│   ├── styles/
│   │   └── base.css                      # Academic design tokens, responsive grids, scientific tables, print-like figures
│   └── ui/
│       ├── HeaderSection.tsx             # Title, authors, affiliation, CS460 identification, GitHub link, anchor nav
│       ├── InteractiveDemo.tsx           # Primary interactive segmentation workbench (single & side-by-side modes)
│       ├── SegmentationCanvas.tsx        # Source-aligned HTML5 Canvas renderer, pixel-share readout, single PNG export
│       ├── MethodSection.tsx             # Concise 3-class trimap formulation, metric distinction, supervision table
│       ├── FrameworkDiagram.tsx          # Accessible inline vector SVG of Figure 1 (Teacher–Student framework)
│       ├── FindingsSection.tsx           # Frozen official test-split tables (Tables 1–4) and vector research figures
│       ├── FooterSection.tsx             # Apache-2.0 source license, Oxford-IIIT Pet & example attribution, privacy disclosure
│       ├── modelCatalogView.ts           # Cohort grouping for all 16 models, presets, mask blending, table builders
│       ├── imageDecode.ts                # Local EXIF-aware image decoding, 16 MP guard, composite strip PNG export
│       └── figures/                      # Reused vector research plots (no third-party dataset photographs)
│           ├── validation-miou-comparison.svg
│           ├── teacher-reliability.svg
│           └── pseudo-confidence-coverage.svg
└── tests/
    └── ui.test.tsx                       # Unit & static-markup tests for cohorts, readiness, blending, and tables
```

---

## 3. Implemented Functionality

- **Interactive Demonstration (`InteractiveDemo.tsx`):**
  - **Comparison & Single Modes:** Defaults to Side-by-Side Comparison (`supervised_10_seed42_60ep` vs. `confidence_10_seed42_60ep` — Supervised vs. Confidence Weighting at 10% labels and seed 42), with one-click switching to Single Model mode, a `Swap Model A and Model B` control, duplicate-model guard, and six curated research presets derived from `engine.models`.
  - **Complete 16-Checkpoint Inventory:** Dynamically partitions `engine.models` into five `<optgroup>` cohorts (Core 10%/seed 42, Repeated-Seed Controls seeds 43–44, Annotation-Budget 5% & 20%, Threshold & Objective Ablations, and Historical 20-Epoch Baseline). Displays per-checkpoint specification cards (method, budget, seed, selected epoch, supervision rule, artifact readiness badge, and recorded official test-split mIoU/Contour BF1).
  - **Local Image Upload & Curated Examples:** Automatically loads `engine.examples[0]` on mount when available; renders buttons for any registered `engine.examples`; supports file picker and drag-and-drop local uploads (`image/png`, `image/jpeg`, `image/webp`) decoded locally via `createImageBitmap(..., { imageOrientation: 'from-image' })`, composited onto opaque `#ffffff`, and validated up to 16 megapixels without network transmission.
  - **Aligned Masks, Overlays & Legends:** Preserves source pixel dimensions and aspect ratio across all canvases with horizontal baseline alignment across columns. Supports `Overlay`, `Pure Mask`, and `Overlay + Mask` views, continuous `0%–100%` overlay opacity control (default `60%`), always-visible 3-class legend, and optional ground-truth display when `ExampleData.groundTruth` is supplied.
  - **Scientific Honesty for Uploads:** Never computes or fabricates accuracy/IoU metrics on user-uploaded images; displays only descriptive predicted class area percentages (`Predicted pixel share`) and explicitly notes when ground truth is absent.
  - **Downloadable Visualizations:** Supports individual panel PNG downloads and a composite multi-panel comparison strip PNG (`Download Comparison PNG`) rendered locally on an offscreen `<canvas>` with title, resolution, opacity metadata, and class legend.
  - **Lifecycle, Progress, Cancellation & Error Handling:** Tracks monotonically increasing request IDs alongside `AbortController` signals so stale completions cannot overwrite newer image uploads, model changes, or resets. Displays per-model initialization progress bars (`loading` `0..1` or indeterminate `null`, `ready`, `running`, `complete`), polite cancellation notices (`CANCELLED`), reset controls, and accessible `role="alert"` error banners mapped from `InferenceError.code`.
- **Method Overview (`MethodSection.tsx` & `FrameworkDiagram.tsx`):**
  - Explains the 3-class Oxford-IIIT Pet trimap formulation, explicitly distinguishing *Uncertain-class IoU* (annotated trimap class 2) from geometric *Foreground-Contour Boundary F1* (2 px tolerance on `foreground − erosion_3×3(foreground)`), embeds a crisp inline SVG of Figure 1 (Teacher–Student EMA framework), and summarizes the four supervision rules.
- **Experimental Findings (`FindingsSection.tsx`):**
  - Clearly separates whole-split official test evaluations (`n = 3,669` images; `240,451,584` pixels) from validation diagnostic figures (`n = 736`) and single-image interactive predictions, omitting internal audit hashes and verification identifiers from public prose.
  - Presents four structured tables derived directly from `engine.models` and `inventory.research`: (1) Principal 3-seed comparison (`61.86 ± 0.71%` vs. `61.70 ± 0.70%`, paired `+0.16 ± 0.64 pp`, noting seed-43 concentration and consistently lower uncertain-class IoU), (2) Core 4-method comparison at 10% labels alongside the separately badged Historical 20-epoch baseline (`50.17%`), (3) Annotation-budget scaling across 5%, 10%, and 20% labels, and (4) Threshold (`τ = 0.6`) and matched `2×2` uncertain-class `CE ×2` objective controls (`63.35%` SSL vs. `63.10%` supervised control).
  - Reuses three authentic vector research plots (`validation-miou-comparison.svg`, `teacher-reliability.svg`, `pseudo-confidence-coverage.svg`).

---

## 4. Phase 2A Integration Status

All Phase 1A and Phase 1B components are now integrated on `website`:

1. **Real Browser Inference Active:** All 16 ONNX student checkpoints (`7.53 MiB` each; `120.47 MiB` total) are tracked in `public/models/` with `artifact.status === 'ready'`. `createEngine()` connects to `createRealEngine()` by default in both production and local development.
2. **Scientific Cohort Badges & Clean Metadata:** Checkpoint cards distinguish `60-ep protocol`, `Ablation / control`, and `Historical 20-ep` runs and report `Selected Ep`, `Test mIoU`, `Uncertain IoU`, and `Contour BF1` under `Official test split (n = 3,669)`. Internal manifest hashes, checkpoint SHA-256 digests, and raw variant/error enum identifiers are hidden from public UI text.
3. **Curated Public-Domain Examples:** `public/examples/` provides two U.S. Federal Government public-domain pet photographs (`Tabby cat photograph` as default and `Portuguese Water Dog photograph`, both with `hasGroundTruth: false`) alongside the two original CC0 SegPilot geometric illustrations with reference trimaps.

---

## 5. Mock Engine Usage

- Local development (`npm run dev`) defaults to `VITE_SEGPILOT_ENGINE=real` via `.env.development`. Setting `VITE_SEGPILOT_ENGINE=mock` in an untracked `.env.development.local` activates `createMockEngine()` via `src/core/engine.ts`.
- Whenever `engine.kind === 'mock'`, the UI displays:
  1. A prominent amber `Development Simulation Mode` banner explaining that masks are deterministic geometric fixtures rather than neural predictions.
  2. `Simulated in dev` badges on checkpoint specification cards and `SIMULATED` badges on every generated prediction panel.
  3. Explicit `segpilot-simulated-...png` download filenames and a `"DEVELOPMENT SIMULATION ONLY"` watermark header inside downloaded composite comparison PNGs.
  4. A collapsible `<details>` disclosure (`Development transient-state controls`) exclusively gated by `import.meta.env.DEV && engine.kind === 'mock'` to test slow initialization (`450 ms/step`), cancellation, `LOAD_FAILED`, and `INFERENCE_FAILED` states.
- During `npm run build`, `vite.config.ts` forbids `VITE_SEGPILOT_ENGINE=mock` and Vite dead-code-eliminates all dynamic `import('../mocks/mock-engine')` branches from the production bundle.
- To preview the `real` engine behavior locally during development, set `VITE_SEGPILOT_ENGINE=real` in `website/.env.development.local` (untracked) or run `npm run build && npm run preview`.

---

## 6. Required Dependency Changes

**None.** No runtime or development packages were added, upgraded, or removed. `website/package.json` and `website/package-lock.json` remain byte-identical to `website-base`. UI tests in `website/tests/ui.test.tsx` run directly under the existing `vitest` and `react-dom/server` toolchain.

---

## 7. Known Limitations

- **Validation Diagnostic Plot Split Scope:** Reused training-dynamics and reliability vector figures (Figures 2–4) reflect the `n = 736` clean validation split and unlabeled training diagnostics, whereas Tables 1–4 report frozen official test-split evaluations (`n = 3,669`); figure captions state each split explicitly.
- **Browser Decode Ceiling:** Consistent with `API_CONTRACT.md` and `src/core/validation.ts`, local uploads exceeding 16 megapixels (`width * height > 16_000_000`) are rejected client-side before canvas allocation to bound browser memory consumption.
- **Unverified Non-Chromium Platforms:** Real ONNX Runtime Web inference and responsive layouts have been verified in Chromium on Windows; Safari, Firefox, and physical mobile devices remain unverified prior to public launch.
