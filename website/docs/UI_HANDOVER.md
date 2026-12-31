# UI handover

Antigravity can build independently in `SegPilot-UI` on `website-ui`. From `website/`, run `npm ci` and `npm run dev`. Load the synthetic shape, choose single or comparison mode and run segmentation. Slow loading and simulated failure controls let you inspect transient states without ONNX. The default comparison is Supervised and Confidence Weighting at 10% labels and seed 42.

Replace the temporary harness in `src/ui/`, `src/styles/` and `src/App.tsx` with the restrained research page in [the requirements](REQUIREMENTS.md). Use [the contract](API_CONTRACT.md) directly. Derive selectors from model metadata to preserve all meaningful variants. Show artifact availability in real mode and source-aligned panels on both wide and narrow screens. Handle load, error, abort and empty states. Keep the mock label visible on every simulated result and prevent old responses from appearing on a new image.

Use the model catalog metrics and principal summary for the results section. Present the three-seed comparison as a small, variable difference, and label historical and ablation results accordingly. Class legend colors are in the engine catalog. Preserve local-only uploads, optional ground truth and downloadable visualizations. Agree infrastructure, dependency or contract changes in the handover docs before making them.
