# SegPilot website

SegPilot's demo runs the research checkpoints in the browser through ONNX Runtime Web. It uses local images or built-in illustrations and supports single-model segmentation and two-model comparison. The frontend and inference engine share a typed contract.

From `website/`:

```powershell
npm ci
npm run dev
npm run typecheck
npm test
npm run build
npm run preview
```

Use Node 20.19+ on the Node 20 line, or Node 22.12+ on later supported lines. For the real engine, install the 16 generated ONNX assets in `public/models/` using the [infrastructure handover](docs/INFRA_HANDOVER.md). The build checks all artifacts against the manifest. To work on the interface without the models, set `VITE_SEGPILOT_ENGINE=mock` in `.env.development.local` and run the development server.

`npm run sync:inventory -- --check` verifies the committed inventory against the research records. Use `npx wrangler dev --local` for a local Cloudflare preview after the production build.

- [Requirements](docs/REQUIREMENTS.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Inference API](docs/API_CONTRACT.md)
- [Infrastructure handover](docs/INFRA_HANDOVER.md)
- [UI handover](docs/UI_HANDOVER.md)
