# Infrastructure handover

Codex works from `website-infra` in `SegPilot-Infra`. Antigravity works from `website-ui` in `SegPilot-UI`. Both start from the `website-base` initialization commit. `main` is the research baseline. Keep work local until integration and publication are authorized.

| Owner | Files |
| --- | --- |
| Codex | `src/contracts`, `src/core`, `src/mocks`, `src/main.tsx`, `public/models`, `public/examples`, `scripts`, build and deployment config, shared package/lock files, infrastructure tests, `docs/ARCHITECTURE.md`, `docs/API_CONTRACT.md`, this handover |
| Antigravity | `src/ui`, `src/styles`, `src/App.tsx`, UI-specific tests, `docs/UI_HANDOVER.md` |
| Shared | `docs/REQUIREMENTS.md` and documented change proposals |

The UI files in the base commit form an initial disposable contract harness. The UI branch owns replacements. Discuss contract and lockfile changes in the handover docs with the other agent before editing their area. Record proposed types, migration, dependencies and validation separately from decisions already accepted. Exchange reviewed commits when changes need to cross branches; avoid parallel edits of the same paths.

Next infrastructure phase: verify manifests and local checkpoint hashes, prototype the two default student exports, validate preprocessing/logits/masks on fixed images, wire a lazy ONNX Runtime Web engine, verify safe release behavior, then expand to the remaining 14 exports. Keep training untouched. Mark an artifact ready only after export and validation. Review example image provenance before committing public assets. Test download sizes, decode and memory behavior, public `noindex` headers and the domain only at the authorized staging/deployment step.
