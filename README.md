# System One Chess

Fog-of-war chess where every piece decides with a small decision model and relays to its King.
Runs fully in the browser: [decision.js](https://github.com/Jacqkues/decision.js) with
[d3-lite](https://huggingface.co/Jacqkues/d3-lite-decisionjs) (803 MB q8, WebGPU), and chess.js as the rules harness.

## How a turn works

1. **Strict FOV.** Each surviving piece of the side to move sees only its own square, type and colour, and the squares it can legally move to (chess.js `moves({ square, verbose: true })`) with what is on them: empty, enemy piece, capture, en passant, promotion, castling. Check and mate markers (`+`, `#`) are stripped from SAN and never described, because they reveal the enemy king's situation on squares outside the piece's field of view. The King is not told whether he is in check either. No FEN, board, ASCII or PGN reaches any prompt, log or the fogged UI.
2. **Pieces score every legal move.** All pieces with 2+ legal moves go into **one** `systemOneBatch` call, one `choice` question each over that piece's legal moves (UCI keys). Probabilities are renormalized per piece to sum to 1.
   - 0 legal moves: no call, nothing relayed (logged as immobile).
   - 1 legal move: weight 1.0, no call (decision.js `choice` needs at least 2 options).
   - More than the cap (255, d3-lite's answer codes): promotions, captures and castling are kept first; the rest get weight 0.
   - A missing or malformed answer drops that piece (no retry, no free-text parsing).
3. **Relay.** Each piece relays only `{ piece, moves, normalizedWeights }`.
4. **Combined pool.** The King pools every relayed move, his own included. Each move is scored by its lift over uniform within its piece, tempered: `score = PIECE_ROLE_WEIGHTS[role]^roleExponent × (pieceMoveCount × normalizedWeight)^liftExponent`. Role weights default to 1.0 for every piece and both exponents default to 0.5 (`DEFAULT_TEMPERING`). A move the piece rates as average has lift 1.0, and `1^x = 1`, so under a model with no opinion every legal move of every piece type gets exactly the same share, single-move pieces are neutral, and exact ties are broken by the seeded RNG. Equal default role weights beat an arbitrary near-tie threshold: there is no magic constant, fairness is exact across all pieces, and custom weights remain available for benchmarking (`setRoleWeights`). Pool shares are `score / Σ score`.
5. **King's choice.** The King makes one `systemOne` `choice` call over the pool. The King's prompt shows the relayed moves, pieces and descriptions but no pool shares or ranks. Final score ∝ `poolShare^α × kingProb^(1−α)` (log-space blend, `KING_BLEND_ALPHA` α = 0.5), normalized over the candidates; the top move is played, and exact ties are broken by the seeded RNG.
   - Only one legal move for the side: played directly, no model call ("forced"). This is the only case labelled forced.
   - One candidate in the pool while the side has more legal moves: that candidate is played, labelled "pool-top".
   - The King call fails or answers outside the pool: the top pool move is played ("fallback-pool").
   - The pieces' batched call fails: the turn is marked degraded and a seeded random legal move is played, so leftover single-move pieces cannot win by default.
   - No candidates came back at all: seeded random legal move.
6. Checkmate, stalemate and draws (insufficient material, threefold, fifty-move) are checked before any model call. A result that comes back after New game is discarded.

The relay log shows Phase 1 (each piece's FOV, normalized weights, immobile/single/no-response) and Phase 2 (the combined ranking with piece weight, move count, lift, role weight, pool share, King probability, α and final score, the chosen move and its source, and timings). "Copy log as JSON" copies the visible records. Hover a piece or a candidate to light up its field of view on the board.

## Modes

- **AI vs. AI**: Play / Pause / Step 1 ply / speed / New game.
- **Human vs. AI** (White or Black): click-to-move with legal highlights and a promotion picker. The board is fogged: you see your own pieces and the squares they can reach; AI moves show as `??`; the AI's relay log is hidden unless you tick "Reveal the AI's relay log".
- **Engines**: d3-lite (default when WebGPU has `shader-f16` + `subgroups`) or a Mock / Heuristic Demo engine (no download, no WebGPU) that answers the same FOV-only questions. `?engine=mock` starts on the mock engine.

## Browser requirements (d3-lite)

Chrome or Edge 113+ on a laptop/desktop GPU with WebGPU `shader-f16` and `subgroups`, and GPU buffers of at least 255 MB (d3-lite's largest tensor). Weights (802,817,536 bytes) stream from Hugging Face with HTTP Range requests and land in the browser's HTTP cache. Each load failure (no WebGPU, no shader-f16, no subgroups, buffer limit, no Range support, device lost, WebGPU error, network) gets its own message.

## Headless benchmark hook

`window.systemOneChess` (no UI):

```ts
ready(): Promise<void>                          // waits for engine detection, loads the active model if needed
getMove(fen, side?, opts?): Promise<{ uci, ranking, engine, engineName, source, degraded, malformed, skip, degradedReason?, tempering }>
                                                // fen is harness input only; the model sees FOV only
                                                // engine is 'webgpu' (d3-lite) or 'mock'
                                                // opts.requireEngine: 'webgpu' (or opts.requireWebGPU: true) throws if the active engine is not webgpu
                                                // degraded: a model call threw; malformed: an answer was missing, NaN, negative, empty or outside the pool
                                                // skip = degraded || malformed: harnesses should skip or discount such turns
setSeed(n): void                                // seeds tie-breaks and the random-legal fallback
setMode("full" | "no-relay"): void              // no-relay: pieces' top picks only, no role weights, no King call
setRoleWeights({ p: 1, ... }, { exponent }?): void // override PIECE_ROLE_WEIGHTS; optional role exponent
setTempering({ liftExponent?, roleExponent? }): void // tempering exponents (defaults 0.5)
setKingBlend(alpha): void                       // override KING_BLEND_ALPHA (0..1)
```

## Development

```sh
npm ci
npm test        # vitest: engine logic with mocked models
npm run build   # tsc + vite build, base /system-one-chess/
npm run dev
```

decision.js is vendored in `vendor/decision/` (Apache-2.0), pinned to commit `4782abfd297fe067d965ab7f587a449b7b0cad0a`; see `vendor/decision/VENDOR.md`. No weights are committed.

`.github/workflows/deploy.yml` builds and deploys `dist/` to GitHub Pages on push to `main`.

## Known limits

- En passant is described as "capture pawn en passant", which reveals an enemy pawn on an adjacent square that is not the destination. This is inherent to the legal move itself.
- Role weights default to 1.0, tempering exponents to 0.5 and α to 0.5; tune them with the bench hook (full vs no-relay) rather than by eye.
- If the GPU device is lost after loading, the model is unloaded and a banner offers “Reload d3-lite”, so no page refresh is needed.
