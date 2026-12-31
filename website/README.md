# SegPilot website

Phase 0 provides a typed browser inference contract, a development mock and a minimal React harness. The full ONNX adapter and final interface are later phases.

From either website worktree, enter `website/` and run:

```powershell
npm ci
npm run dev
npm run typecheck
npm test
npm run build
npm run preview
```

Use Node 20.19+ on the Node 20 line, or Node 22.12+ on later supported lines. Run the development server for the simulated comparison. A production build and preview use the real adapter and display unavailable models until browser artifacts are ready. The development toggle can be set to `VITE_SEGPILOT_ENGINE=real` in `.env.development.local` to test that state locally.

If research records are deliberately updated, `npm run sync:inventory` regenerates the website inventory. `npm run sync:inventory -- --check` checks it against the project records without writing. Keep the Phase 0 metadata changes coordinated through the infrastructure handover.

- [Requirements](docs/REQUIREMENTS.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Inference API](docs/API_CONTRACT.md)
- [Infrastructure handover](docs/INFRA_HANDOVER.md)
- [UI handover](docs/UI_HANDOVER.md)

The Wrangler configuration targets Cloudflare Workers Static Assets for the later domain setup. A local validation is available with `npx wrangler deploy --dry-run` after building. Deployment requires validated real models, completed integration and authorization.
