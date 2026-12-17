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
6. Checkmate, stalemate and draws (insufficient material, threefold repetition, fifty-move rule) are checked before any model call. A result that comes back after New game is discarded.
7. **Repetition avoidance** (on by default, harness only). The King's penalty is keyed on the moving side's **fog view**: its own pieces, the contents of every square its pieces can legally move to, the side to move, its own castling rights, and an en passant right when it is legal for the side to move and the captured pawn or the en passant square is in that view. Enemy pieces it cannot see never affect its decision. For every legal move the harness computes the fog key of the resulting position and counts it in the game history. The penalty is monotone in the fog count: a move gets score × 0.5^(fog count) (× 0.5 when seen once before, × 0.25 twice, and so on). Let *min* be the lowest fog count over the legal moves and *keep* = max(min, 1); every move with a fog count above *keep* is excluded, so the King is always restricted to the least-repeated fog views. When some move has a fog count below 2 this excludes moves whose view was already seen twice; when every move has a fog count of 2 or more, the moves above the minimum are excluded instead of all of them being flattened. Only fog counts are used, never the hidden full board (secondRepeatFactor is kept for configuration compatibility). Narrowing to one non-repeating move is a decision, not a forced move: it keeps its source and its degraded/skip flags. Fallbacks follow the same rule, in both `full` and `no-relay`. The referee's threefold-repetition draw uses the full 4-field FEN key (placement, side to move, castling, en passant). Keys and history never go into a model prompt. The relay log shows the setting and marks repeated moves in a "repetition" column.

The relay log shows Phase 1 (each piece's FOV, normalized weights, immobile/single/no-response) and Phase 2 (the combined ranking with piece weight, move count, lift, role weight, pool share, King probability, α and final score, the chosen move and its source, and timings). "Copy log as JSON" copies the visible records. Hover a piece or a candidate to light up its field of view on the board.

## Modes

- **AI vs. AI**: Play / Pause / Step 1 ply / speed / New game.
- **Human vs. AI** (White or Black): click-to-move with legal highlights and a promotion picker. The board is fogged: you see your own pieces and the squares they can reach; AI moves show as `??`; the AI's relay log is hidden unless you tick "Reveal the AI's relay log".
- **Engines**: d3-lite (default when WebGPU has `shader-f16` + `subgroups`) or a Mock / Heuristic Demo engine (no download, no WebGPU) that answers the same FOV-only questions. `?engine=mock` starts on the mock engine.

## Browser requirements (d3-lite)

Chrome or Edge 113+ on a laptop/desktop GPU with WebGPU `shader-f16` and `subgroups`, and GPU buffers of at least 255 MB (d3-lite's largest tensor). Weights (802,817,536 bytes) come from a pinned Hugging Face revision (`D3_LITE_REVISION` = d4d54cab63bf0b1493cb23d0fd838fd253766251). With OPFS and enough quota, the first visit downloads every file once into the Origin Private File System: weights.bin is streamed to disk in chunks and hashed per 1 MiB chunk (SHA-256; a pure-JS SHA-256 is used if `crypto.subtle` is missing). Only then does decision.js load, reading everything from OPFS: its Range requests are answered as 206 Partial Content from the file after verifying every chunk they cover. A cached load makes no network request. The cache is keyed on the revision. The JSON files (manifest, tokenizer, tokenizer config) are hashed too and verified on every read. A size or hash mismatch, or unreadable JSON, evicts it and the files come from the network. Temp files left by an interrupted download (*.part, *.crswap) are removed when the cache is opened, after a fill and on Clear, without touching a download still running in another tab. Each download writes to its own temp files and commits under a Web Lock, writing the metadata last. Without OPFS or quota, the weights stream from the network with Range requests. The loader shows the cache status (e.g. "Cached on disk: 802.8 MB") and a **Clear cached model** button, disabled while a load is running. Each load failure (no WebGPU, no shader-f16, no subgroups, buffer limit, no Range support, device lost, WebGPU error, network) gets its own message.

## Headless benchmark hook

`window.systemOneChess` (no UI):

```ts
ready(): Promise<void>                          // waits for engine detection, loads the active model if needed
getMove(fen, side?, opts?): Promise<{ uci, ranking, engine, engineName, source, degraded, malformed, skip, degradedReason?, tempering, repetition, repetitionPenalty, gameOver, result?, winner?, reason? }>
                                                // fen is harness input only; the model sees FOV only
                                                // engine is 'webgpu' (d3-lite) or 'mock'
                                                // opts.requireEngine: 'webgpu' (or opts.requireWebGPU: true) throws if the active engine is not webgpu
                                                // opts.history: position keys (4- or 6-field FENs) or SAN/UCI moves from opts.startFen (default: standard start),
                                                //   including the current position, for
                                                //   repetition avoidance and threefold detection (a FEN alone carries no history)
                                                // gameOver: true for checkmate, stalemate or a draw; then uci is null, source is 'game-over',
                                                //   and result / winner / reason say why (no error is thrown)
                                                // degraded: a model call threw; malformed: an answer was missing, NaN, negative, empty or outside the pool
                                                // skip = degraded || malformed: harnesses should skip or discount such turns
setSeed(n): void                                // seeds tie-breaks and the random-legal fallback
setMode("full" | "no-relay"): void              // no-relay: pieces' top picks only, no role weights, no King call
setRoleWeights({ p: 1, ... }, { exponent }?): void // override PIECE_ROLE_WEIGHTS; optional role exponent
setTempering({ liftExponent?, roleExponent? }): void // tempering exponents (defaults 0.5)
setKingBlend(alpha): void                       // override KING_BLEND_ALPHA (0..1)
setRepetitionPenalty(enabledOrConfig): void     // repetition avoidance, on by default: boolean or { enabled?, firstRepeatFactor?, secondRepeatFactor? }
setHardDeadline(ms): void                       // after a timeout, ms from the call's start before a wedged engine is disposed and
                                                // reloaded from the disk cache (default 90000; 0 or a non-positive value uses the default, it cannot be disabled)
setCallTimeout(ms): void                        // per-call model timeout, default 30000 ms; 0 disables. A timeout marks the turn
                                                // degraded with degradedReason containing 'timeout' and releases the serialized call queue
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
- A model call that exceeds the per-call timeout (default 30 s) is reported at once: the turn is degraded (`timeout`, `skip: true`) and falls back. The GPU queue stays closed until the abandoned call settles, so calls never overlap. If it has not settled by the hard deadline (default 90 s), the engine is disposed and reloaded from the disk cache before the next call. Once disposal starts, a late settle of the abandoned call is ignored, so the queue opens only after the reload finishes. If the reload fails or does not finish within the hard deadline, the engine is marked unavailable and the next call retries the reload first; if that retry fails too, the call fails with an engine unavailable error (degraded, skip) instead of running on the destroyed engine.
- If `systemOneBatch` returns undefined or a non-array, the turn is marked degraded and malformed and falls back.
- The OPFS cache was tested with a mocked OPFS; the real 803 MB download and the reload from OPFS still need a WebGPU-capable browser.
- Harnesses must stop on `gameOver` (or `uci === null`). Report `repetitionPenalty` with every Elo result, and consider an ablation run with `setRepetitionPenalty(false)`.
