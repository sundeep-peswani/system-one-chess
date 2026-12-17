# Vendored decision.js

- Source: https://github.com/Jacqkues/decision.js
- Pinned commit: `4782abfd297fe067d965ab7f587a449b7b0cad0a` (2026-10-14)
- Built with: `npm ci && npm run bundle` (vite.bundle.config.ts → `bundle/decision.js`, one ES module including @huggingface/tokenizers)
- Files: `decision.js` (unmodified bundle output), `LICENSE` and `NOTICE` (Apache-2.0, copied from that commit), `decision.d.ts` (hand-written types mirroring src/questions.ts, src/d1.ts and src/gpu.ts at that commit)
- No model weights are vendored. d3-lite (q8, 802,817,536 bytes) streams at runtime from https://huggingface.co/Jacqkues/d3-lite-decisionjs/resolve/main/ via HTTP Range requests.

To update: clone at the new commit, run the same commands, copy `bundle/decision.js`, LICENSE and NOTICE here, and update this file plus `vendored` in package.json.
