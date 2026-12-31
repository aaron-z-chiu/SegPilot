# SegPilot Website — Phase 2B Release Handover for Codex

This handover provides the exact integration identity, verification evidence, and deployment runbook for Codex to perform a targeted Phase 2B release review and deploy the SegPilot website to `https://segpilot.zecqiu.com`.

Remote deployment, `main` branch merge, remote push, DNS changes, and live public-domain verification have **not** been executed in Phase 2A.

---

## 1. Release Identity

| Field | Value |
| --- | --- |
| Integration branch | `website` |
| Final commit | `HEAD` on `website` (`Simplify footer and clarify licensing and privacy disclosures`, atop `e25297e` / `c231f78`; verify with `git rev-parse --short HEAD`) |
| Worktree location | `C:/Users/Aaron/Desktop/SegPilot-Website` |
| Shared initialization base | `81aebdf` (`website-base`) |
| Integrated infrastructure commit | `71ad642` (`website-infra`, merged in `abfa2d5`) |
| Integrated UI commit | `a613f9a` (`website-ui`, merged in `f708790`) |
| Phase 2A implementation commit | `49ade9d` (initial handover `c97c230`) |
| Post-review visual refinement commits | `f61a0ce` (affiliation, TL;DR & full-width prose), `49d63b7` (expanded container & sticky Scroll Spy nav), `f1a5db2` (left-aligned header & compact GitHub link in sticky nav), `c231f78` (two-column footer), and `HEAD` (simplified `LICENSE & ATTRIBUTION` + `PRIVACY` footer disclosures) |
| Git working-tree status | Clean (`nothing to commit, working tree clean` across `main`, `website`, `website-infra`, and `website-ui`) |

---

## 2. Implementation Summary

### Completed Functionality
- **Real Client-Side ONNX Runtime Web Inference:** All 16 student U-Net checkpoints (`1,964,131` parameters, fixed `1×3×256×256` FP32 ONNX opset 17) execute in the browser via self-hosted single-thread WebAssembly SIMD, using exact Pillow-13 RGB bilinear preprocessing, SHA-256 download verification, lazy initialization, serialized session execution, and a two-session LRU cache.
- **Academic Interactive Workbench & Paper Presentation:** Restrained university research interface leading with Single-Model and Side-by-Side comparison modes, 6 research presets, all 16 checkpoints grouped into 5 experimental cohorts, adjustable overlay/pure-mask/split views, local PNG and composite comparison strip downloads, Method Overview (Figure 1 inline SVG + supervision table), and Experimental Findings (frozen `n = 3,669` official test-split Tables 1–4 and validation/training diagnostic Figures 2–4).
- **Curated Public-Domain Examples (`public/examples/`):** Two U.S. Federal Government public-domain White House pet photographs (`tabby-cat-photo.jpg` `600×400` default and `water-dog-photo.jpg` `400×600`, both presented without ground truth) plus the two original CC0 SegPilot geometric illustrations (`calico-illustration` `416×300` and `terrier-illustration` `304×416`) with aligned three-class reference trimaps. Full source, creator, and statutory public-domain / CC0 provenance are recorded in [`public/examples/ATTRIBUTION.txt`](../public/examples/ATTRIBUTION.txt).

### Changes Made During Phase 2A Integration
1. Merged `website-infra` (`71ad642`) and `website-ui` (`a613f9a`) into `website` with zero merge conflicts.
2. Copied all 16 validated `.onnx` exports into `website/public/models/` and removed `/public/models/*.onnx` from `website/.gitignore` so all 16 models (`120.47 MiB` total) are tracked as ordinary Git files (no Git LFS, R2, or external hosting).
3. Switched `website/.env.development` to `VITE_SEGPILOT_ENGINE=real` so local development uses real ONNX inference by default (`VITE_SEGPILOT_ENGINE=mock` remains opt-in via untracked `.env.development.local` and is blocked/dead-code-eliminated from production builds).
4. Updated `website/wrangler.jsonc` Worker `"name"` from `"segpilot"` to `"segpilot-demo"` (matching intended Cloudflare Workers Builds configuration) and added `website/.node-version` (`22`).
5. Applied Phase 1B review corrections:
   - Standardized the displayed name of class 2 to `Uncertain` across UI legends, pixel-share readouts, method prose, and downloaded composite PNGs.
   - Removed visible internal audit metadata (manifest hash prefix `85bbae97680c…`, internal hypothesis codes `(H3)`/`(H4)`/`(H7)`, raw variant enums `tau06`/`band2`, raw error enum codes in alert titles, and repeated `ONNX ready (7.53 MB)` engineering pills).
   - Added cohort badges (`60-ep protocol`, `Ablation / control`, `Historical 20-ep`) and explicit `Official test split (n = 3,669)` metrics (`Selected Ep`, `Test mIoU`, `Uncertain IoU`, `Contour BF1`) on checkpoint cards, plus explicit split labels on Figures 2–4.
6. Added unit tests covering ready/ablation/historical/pending/mock badges, `Uncertain` labeling, internal-hash omission, and `decodeLocalImageFile` `INVALID_IMAGE` rejection for empty, malformed, and `>16 MP` files.
7. Updated `website/README.md` and `website/docs/*.md` to reflect the integrated state.

### Post-Review Visual and Content Refinements (`f61a0ce`, `49d63b7`, `f1a5db2`, `c231f78`, `HEAD`)
1. **Author Affiliation (`src/ui/HeaderSection.tsx`):** Simplified the affiliation line to `"Macau University of Science and Technology"` (removing `"Faculty of Innovation Engineering"` while preserving author names, project title, and `Computer Vision (CS460)` course identification).
2. **Left-Aligned Header Hierarchy & Concise Introduction (`src/ui/HeaderSection.tsx`, `src/styles/base.css`):** Kept `<header className="site-header">` entirely left-aligned across the full container width (`<h1>` title, authors, affiliation, and concise TL;DR `"SegPilot investigates confidence-based pseudo-labeling and label efficiency in semi-supervised semantic segmentation on Oxford-IIIT Pet through 15 controlled training runs using a compact U-Net."` with no `"TL;DR"` or `"Abstract"` heading).
3. **Global Content-Width Correction (`src/styles/base.css`):** Removed narrow `ch`-based reading-column caps (`max-width: 74ch` on `.project-intro`, `72ch` on `.section-lead`, `70ch` on `.section-prose`, and `44ch` on `h1`) so standalone paragraphs, section introductions, explanatory class lists, and callout boxes span 100% of `.academic-container` alongside headings, figures, and tables, while preserving all intentional multi-column grids.
4. **Expanded Responsive Container (`src/styles/base.css`):** Expanded the shared outer page container from `72rem` (`1080 px` inner content width) to `--container-max: 102rem` (`1632 px` outer, `1496 px` inner content width at `1920 px`) with responsive horizontal padding `--container-pad-x: clamp(1rem, 5vw, 4.25rem)` (~90% content coverage across `1280–1440 px`, ~78% centered on `1920 px`), benefiting interactive controls, spec cards, comparison panels, scientific tables, and paired figures while keeping `FrameworkDiagram` (`max-width: 70rem`) and 1–2 column preview grids cleanly proportioned.
5. **Sticky Top Navigation, Compact GitHub Link & Scroll Spy (`src/App.tsx`, `src/ui/HeaderSection.tsx`, `src/styles/base.css`):** Lifted the compact top bar into `<TopNavBar />` above `<main>` (`position: sticky; top: 0;` with opaque `--bg-paper` surface and hairline bottom border), placing the compact unboxed `GitHub` icon + `"GitHub"` link immediately after `"Experimental Findings"` separated by a subtle vertical divider (`.topbar-divider`, omitted below `460px` when `GitHub` wraps on narrow mobile screens). Added responsive `scroll-margin-top` clearance on `#demo`, `#method`, and `#findings`, `@media (prefers-reduced-motion: reduce)` handling, and a dependency-free `requestAnimationFrame` Scroll Spy highlighting only the active internal section (`aria-current="location"` + navy underline; the external `GitHub` link never participates in Scroll Spy).
6. **Simplified Two-Column Footer, Apache-2.0 Attribution & Analytics Disclosure (`src/ui/FooterSection.tsx`, `src/styles/base.css`, `docs/REQUIREMENTS.md`):**
   - Removed both `"PROJECT ATTRIBUTION"` and `"SOURCE REPOSITORY"` from the footer so project title, authors, affiliation, and repository links are not repeated below the header and sticky navigation.
   - Replaced the footer with two compact, balanced columns (`repeat(2, minmax(0, 1fr))` on desktop with horizontally aligned headings; stacked single column below `820 px`):
     - **`LICENSE & ATTRIBUTION`**: Links source-code licensing to [`Apache License 2.0`](https://github.com/aaron-z-chiu/SegPilot/blob/main/LICENSE) (verified against root `LICENSE`) while keeping third-party dataset and demonstration image provenance distinct ([`Oxford-IIIT Pet Dataset`](https://www.robots.ox.ac.uk/~vgg/data/pets/), Parkhi et al., CVPR 2012, and public-domain / CC0 materials recorded in [`public/examples/ATTRIBUTION.txt`](../public/examples/ATTRIBUTION.txt)).
     - **`PRIVACY`**: Discloses that `"All image processing and model inference run locally in your browser. Uploaded images never leave your device. Cloudflare may collect traffic and performance metrics for website analytics."`
   - **Analytics & Privacy Policy Boundary:** Cloudflare-provided traffic and performance analytics at the `zecqiu.com` zone level are permitted (actual coverage of `segpilot.zecqiu.com` remains to be verified after deployment). Application-level analytics or tracking scripts remain prohibited (none are included in the codebase), and user-uploaded images, filenames, and segmentation results are never transmitted to remote services. Removed conflicting absolute `"without analytics, telemetry"` wording from the UI and requirements doc.
7. **Regression Coverage (`tests/ui.test.tsx`):** Added assertions verifying the updated affiliation, concise project introduction, sticky topbar markup, compact GitHub link, Scroll Spy default `aria-current="location"`, and simplified two-column footer (`License & Attribution`, `Privacy`, `Apache License 2.0` and `Oxford-IIIT Pet Dataset` hyperlinks, revised Cloudflare analytics disclosure, and absence of `Project Attribution`, `Source Repository`, repeated author/affiliation text, and `"without analytics"` claims).

### Infrastructure and API Contract Modifications
- **Shared Contract (`src/contracts/index.ts`):** Unchanged.
- **Core Inference Engine (`src/core/real-engine.ts`, `preprocess.ts`, `web-runtime.ts`, `inventory.ts`, `catalog.ts`, `validation.ts`):** Unchanged from `71ad642`.
- **Example Loader (`src/core/examples.ts`):** Minimally extended so `readExample()` supports unannotated JPEG photographs (`hasGroundTruth: false`, returning `groundTruth: undefined`) alongside the existing PNG + grayscale trimap illustrations (`hasGroundTruth: true`).

### Dependency Changes
- **None.** `website/package.json` and `website/package-lock.json` are unchanged from `website-infra` (`71ad642`).

### Remaining Limitations
- **Browser / Platform Verification Scope:** Real browser QA was performed in Chromium on Windows. Safari, Firefox, and physical iOS/Android mobile devices have not been tested.
- **Main-Thread Single-Thread WASM:** Inference runs on a single WebAssembly SIMD thread without `SharedArrayBuffer` / COOP-COEP headers; decoding and segmenting near-ceiling (e.g., 12–16 MP) images succeeds (~2.5 s total on desktop) with brief main-thread compute activity.
- **Crawler Advisory Semantics:** `noindex, nofollow` (HTML meta tag + `X-Robots-Tag` HTTP header) instructs compliant search engines not to index the site, without providing access control or guaranteed crawler exclusion.
- **Cloudflare Zone Analytics Coverage:** Cloudflare Analytics may already be enabled at the `zecqiu.com` zone level; actual traffic and performance analytics coverage of `segpilot.zecqiu.com` remains to be verified after deployment. Application-level analytics scripts are prohibited and omitted.
- **Browser Upload Automation Note:** During automated browser QA, 4 local files (`PNG` with alpha, `JPEG` with EXIF orientation 6, `WebP`, and `12 MP JPEG`) were uploaded and segmented live; the user declined the per-file browser tool upload prompt on the 5th test file (`test-oversized-17mp.png`) to avoid repeated prompts, so empty, malformed, and `>16 MP` rejection paths were verified via automated Vitest unit tests against `decodeLocalImageFile`.

---

## 3. Verification Evidence

- **TypeScript & Inventory Checks:**
  - `npm run sync:inventory -- --check` → Passed (`Inventory matches 15 frozen checkpoints and one historical checkpoint`).
  - `npm run typecheck` (`tsc --noEmit`) → Passed with 0 errors.
- **Automated Unit & Markup Tests:**
  - `npm test` (`vitest run`) → **10 / 10 tests passed** across `tests/contract.test.ts` (3 tests) and `tests/ui.test.tsx` (7 tests).
- **Production Build & Asset Budget (`npm run build`):**
  - Built 39 static files in `website/dist/` totaling `141,875,284` bytes (`135.30 MiB`):
    - 16 ONNX models: `7,895,103` bytes (`7.53 MiB`) each; `126,321,648` bytes (`120.47 MiB`) total.
    - Self-hosted ONNX Runtime Web WASM binary (`ort-wasm-simd-threaded-qh98TCA_.wasm`): `14,848,852` bytes (`14.16 MiB`; `3.66 MiB` gzip).
    - WASM JS loader (`.mjs`) + lazy runtime wrapper: `24.74 kB` + `76.85 kB` (`25.69 kB` gzip).
    - Main React UI bundle + CSS + 3 vector figures + 4 examples: `306.70 kB` JS (`95.31 kB` gzip), `23.04 kB` CSS (`5.07 kB` gzip), `117.33 kB` SVGs, `147.93 kB` example images/trimaps.
  - Largest single file is `14.16 MiB`, well within Cloudflare Workers Static Assets' `25 MiB` per-file limit and `20,000` file count limit.
  - `scripts/check-assets.mjs` confirmed zero mock strings (`Simulated model load failure.`) in compiled JS bundles.
- **ONNX Manifest & Checkpoint Provenance:**
  - All 16 `.onnx` files in `website/public/models/` verified byte-for-byte (`7,895,103` bytes) and by SHA-256 against `website/public/models/manifest.json`, and all 16 `checkpointSha256` entries verified directly against SHA-256 digests of `checkpoints/*/best.pt`.
  - Phase 1A 96-combination numerical parity (`99.9954%` minimum model-grid agreement vs. PyTorch CPU FP32; [`PHASE1A_BROWSER_VALIDATION.md`](PHASE1A_BROWSER_VALIDATION.md)) remains valid because model exports, `preprocess.ts`, `real-engine.ts`, and `web-runtime.ts` are untouched.
- **All-16-Model Live Browser Smoke Test (`http://127.0.0.1:8788/`):**
  - All **16 / 16** checkpoints were selected and executed individually in `Single Model` mode in Chromium against the local Wrangler production preview; every checkpoint reached `Complete` (`1,106–1,506 ms` uncached on localhost; `993 ms` cached) and rendered valid source-aligned three-class predictions.
- **End-to-End Browser, Performance, Layout & Accessibility Results (Localhost Desktop, Chromium):**
  - *Note: Localhost timings exclude public WAN download latency for the `14.16 MiB` WASM runtime and `7.53 MiB` per-model ONNX weights.*
  - **Lazy startup:** Only 4 requests on page load (`/`, `index.js`, `index.css`, `tabby-cat-photo.jpg`) — `0` `.onnx` and `0` `.wasm` files downloaded before clicking Run.
  - **Dual-model comparison:** Cold run (first WASM init + two ONNX downloads + session creation + 2 inferences) completed in `7,774 ms`; warm cached re-run completed in `1,525 ms`. Two-session LRU cache hit confirmed zero duplicate HTTP `.onnx` fetches.
  - **Workflows verified:** All 6 research presets, `Swap Model A and Model B`, duplicate-model guard, `Overlay` / `Pure Mask` / `Overlay + Mask` modes, opacity slider, individual and composite comparison PNG downloads (`segpilot-...png`), dog portrait (`400×600`, no ground truth), illustration with aligned ground-truth trimap (`416×300`, 4 aligned columns), `Reset`, and mid-request abort without stale result overwrite.
  - **Local uploads verified live:** `PNG` with transparency (`440×320`), `JPEG` with EXIF orientation 6 normalized to upright portrait (`300×450`), wide `WebP` (`720×280`), and `12 MP JPEG` (`4000×3000`, decoded in `790 ms`, dual-model segmented in `1,713 ms` with responsive UI).
  - **Responsive & Accessibility:** Verified zero horizontal page overflow across `1440×900`, `1280×800`, `768×1024`, and `390×844` viewports; verified 36 keyboard `Tab` stops, visible `:focus-visible` outlines, and explicit `<label>` / `aria-label` associations.
  - **Post-Refinement Layout, Sticky Navigation & Smoke Verification (`f61a0ce`, `49d63b7`):** Verified inner content widths and zero horizontal overflow across all 5 viewports (`1920×1080`: `1496.0 px`, `1440×900`: `1288.7 px`, `1280×800`: `1136.7 px`, `768×1024`: `675.9 px`, `390×844`: `335.7 px` with single-row `69.6 px` mobile sticky bar); verified pixel-exact left/right alignment between `.topbar-inner` and `<main>`; confirmed `.sticky-topbar` remains pinned at `y = 0` while `<h1>` scrolls off-screen; confirmed `#demo`, `#method`, and `#findings` anchor clicks and `goBack()` / `goForward()` leave headings clear below `.sticky-topbar` and update Scroll Spy `aria-current="location"` accurately; and verified a live dual-model ONNX smoke run (`2,327 ms` at `1920×1080`, `0` `Simulated` badges, 3 aligned `472.4 × 314.9 px` panels).
- **Fresh-Checkout Build Verification:**
  - Exported committed `website` branch files via `git archive` into an isolated scratch directory outside all worktrees and executed `npm ci`, `npm run sync:inventory -- --check`, `npm run typecheck`, `npm test` (10/10), `npm run build`, and `npx wrangler deploy --dry-run` (39 files). All passed with zero external worktree or ignored-file dependencies; temporary directory was deleted afterward.
- **Local Wrangler Preview & Dry-Run Results:**
  - `npx wrangler deploy --dry-run` → Passed (`Read 39 files from dist`, `No bindings found`).
  - `npx wrangler dev --local` on `http://127.0.0.1:8788/`:
    - `GET /` → `200 OK`, `X-Robots-Tag: noindex, nofollow`, HTML `<meta name="robots" content="noindex, nofollow">`.
    - `GET /assets/ort-wasm-simd-threaded-qh98TCA_.wasm` → `200 OK`, `Content-Type: application/wasm`, `X-Robots-Tag: noindex, nofollow`.
    - `GET /models/manifest.json` → `200 OK` (16 models), `X-Robots-Tag: noindex, nofollow`.
    - `GET /models/nonexistent-missing-model.onnx` → `404 Not Found` (genuine 404, no SPA fallback).
    - `GET /robots.txt` → `404 Not Found` (crawling left open so compliant crawlers can read `noindex, nofollow`).
- **Privacy & Analytics Policy Verification:**
  - Session-wide network audit across image uploads and model runs recorded `23 / 23` requests strictly to same-origin `http://127.0.0.1:8788` static assets, `0` external requests, `0` application-level analytics/telemetry scripts, and `0` uploaded filenames, pixels, or segmentation outputs in network URLs/payloads.
  - Cloudflare-provided traffic and performance analytics at the `zecqiu.com` zone level are permitted and disclosed in the `PRIVACY` footer column, while application-level tracking integrations and remote transmission of user image data remain prohibited.
- **Original Research Baseline Integrity:**
  - `git diff --name-status main..website -- . ":(exclude)website"` returned **empty** (zero modifications to `checkpoints/`, `configs/`, `docs/`, `experiments/`, `figures/`, `results/`, `scripts/`, `src/`, `tests/`, root `README.md`, `requirements*.txt`, or local `.venv` / `Report/`).
- **Review Screenshot Locations (Untracked Local QA Evidence):**
  - Worktree QA folder (gitignored under `website/.qa/`): `C:/Users/Aaron/Desktop/SegPilot-Website/website/.qa/phase2a-screenshots/`
    - **Latest Sticky-Navigation GitHub Link & Left-Aligned Header Captures (`f1a5db2`):**
      - `sticky-gh-01-desktop-1920.png` (`1920×1080` sticky nav with `| GitHub` and left-aligned full-width header)
      - `sticky-gh-02-desktop-1440.png` & `host-verified-sticky-gh.png` (`1440×900` top of page)
      - `sticky-gh-03-scrolled-findings.png` (`1440×900` scrolled to `#findings` showing `Experimental Findings` active alongside persistent `| GitHub` link)
      - `sticky-gh-04-mobile-390.png` & `sticky-gh-04b-mobile-390-scrolled.png` (`390×844` mobile top and scrolled `#method`)
      - `sticky-gh-05-tablet-768.png` (`768×1024` tablet single-row sticky navigation with vertical divider)
      - `footer-final-01-desktop-1440.png` & `footer-final-02-mobile-390.png` (final simplified two-column desktop footer — two equal `624.3 px` columns with horizontally aligned `LICENSE & ATTRIBUTION` and `PRIVACY` headings — and stacked `335.7 px` mobile footer)
      - `footer-01-desktop-1440.png` & `footer-02-mobile-390.png` (earlier `c231f78` two-column footer capture)
    - **Earlier Phase 2A & Visual QA Captures (`49ade9d`, `f61a0ce`):**
      - `refined-01-initial-desktop.png` through `refined-07-tablet-768.png`, `01-initial-desktop.png` through `07-focus-visible.png`, and `host-verified-pass1.png` / `pass2.png` / `refined.png`

---

## 4. Phase 2B Deployment Instructions for Codex

### Manual Authentication / Dashboard Prerequisites
- **GitHub Push Access:** Credentials authorized to push `main` to `https://github.com/aaron-z-chiu/SegPilot.git`.
- **Cloudflare Account & Zone Permissions:** Authenticated Cloudflare session (`npx wrangler whoami` / `npx wrangler login` or `CLOUDFLARE_API_TOKEN`) on the Cloudflare account managing the `zecqiu.com` DNS zone, or Cloudflare Dashboard access to connect the Cloudflare GitHub App for Workers Builds.

### Step-by-Step Release & Deployment Procedure

1. **Targeted Pre-Merge Review (in `C:/Users/Aaron/Desktop/SegPilot-Website`):**
   ```powershell
   git -C C:/Users/Aaron/Desktop/SegPilot-Website status
   git -C C:/Users/Aaron/Desktop/SegPilot-Website diff --name-status main..website -- . ":(exclude)website"
   Set-Location C:/Users/Aaron/Desktop/SegPilot-Website/website
   npm ci
   npm run sync:inventory -- --check
   npm test
   npm run build
   npx wrangler deploy --dry-run
   ```

2. **Merge Approved `website` Branch into `main` (in `C:/Users/Aaron/Desktop/SegPilot`):**
   ```powershell
   Set-Location C:/Users/Aaron/Desktop/SegPilot
   git status
   git merge --no-ff website -m "Add SegPilot interactive project website"
   ```

3. **Push Approved `main` Branch to GitHub:**
   ```powershell
   Set-Location C:/Users/Aaron/Desktop/SegPilot
   git push origin main
   ```

4. **Configure Cloudflare Workers Deployment (`segpilot-demo`):**
   - **Option A — Cloudflare Workers Builds (GitHub-Connected CI/CD, Preferred):**
     In Cloudflare Dashboard → *Workers & Pages* → *Create application* → *Import a repository*:
     - GitHub repository: `aaron-z-chiu/SegPilot`
     - Production branch: `main`
     - Project / Worker name: `segpilot-demo` (must match `"name": "segpilot-demo"` in `website/wrangler.jsonc`)
     - Root directory: `website` (`website/.node-version` selects Node 22)
     - Build command: `npm ci && npm run build`
     - Deploy command: `npx wrangler deploy`
   - **Option B — Direct CLI Deployment from `C:/Users/Aaron/Desktop/SegPilot/website`:**
     ```powershell
     Set-Location C:/Users/Aaron/Desktop/SegPilot/website
     npm ci
     npm run build
     npx wrangler deploy
     ```

5. **Verify Custom Domain Binding (`segpilot.zecqiu.com`):**
   `website/wrangler.jsonc` already declares:
   ```jsonc
   "workers_dev": false,
   "preview_urls": false,
   "routes": [{ "pattern": "segpilot.zecqiu.com", "custom_domain": true }]
   ```
   When deployed under an account holding the `zecqiu.com` zone, Wrangler / Workers Builds automatically provisions the Custom Domain DNS record and TLS certificate for `segpilot.zecqiu.com`. Confirm in Cloudflare Dashboard (*Workers & Pages* → `segpilot-demo` → *Settings* → *Domains & Routes*) that `segpilot.zecqiu.com` is `Active` and `*.workers.dev` / Preview URLs are `Disabled`.

6. **Post-Deployment Live Verification (`https://segpilot.zecqiu.com`):**
   ```powershell
   curl.exe -I https://segpilot.zecqiu.com/
   curl.exe -I https://segpilot.zecqiu.com/models/manifest.json
   curl.exe -I https://segpilot.zecqiu.com/models/missing.onnx
   ```
   Confirm:
   - Valid HTTPS TLS certificate on `https://segpilot.zecqiu.com/`.
   - `X-Robots-Tag: noindex, nofollow` present on `/`, `.wasm` (`Content-Type: application/wasm`), and `.onnx` responses, plus `<meta name="robots" content="noindex, nofollow">` in HTML.
   - Missing `.onnx` returns HTTP `404`.
   - Open `https://segpilot.zecqiu.com/` in a browser and execute one live dual-model segmentation run to confirm end-to-end production WASM + ONNX execution over HTTPS.

7. **Add Live Demonstration Link to Root `README.md` (Only After Step 6 Succeeds):**
   Add a concise link to `https://segpilot.zecqiu.com` in `C:/Users/Aaron/Desktop/SegPilot/README.md` (without exposing student IDs or linking the unpublished PDF report), commit to `main`, and push `origin main`.

---

## 5. Minimal Codex Review Scope

Before publication, Codex only needs to verify:
1. `git diff --name-status main..website -- . ":(exclude)website"` is empty (research baseline untouched).
2. `website/wrangler.jsonc`, `website/public/_headers`, `website/index.html`, and `website/.gitignore` match the intended `segpilot-demo` / `segpilot.zecqiu.com` / `noindex, nofollow` / tracked-ONNX configuration.
3. `npm ci`, `npm test`, `npm run build`, and `npx wrangler deploy --dry-run` pass cleanly.
4. Post-deploy live HTTPS checks on `https://segpilot.zecqiu.com` (Step 6 above) pass before updating the root `README.md`.

**Do NOT repeat:** ONNX model export, the 96-combination PyTorch/WASM numerical parity matrix, Python research tests or training runs, frontend layout redesign, or full 16-model interactive UI sweeps unless a deployment defect occurs.
