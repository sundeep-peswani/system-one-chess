import "./style.css";
import type { Color, PieceSymbol, Square } from "chess.js";
import { GameController, type TurnRecord } from "./engine/turn";
import { HeuristicModel } from "./engine/heuristic";
import { checkWebGPU, explainLoadError, type GpuCheck } from "./engine/webgpu";
import { loadD3 } from "./engine/d3";
import { createModelCache, type ModelCache } from "./model/opfsCache";
import { D3_LITE_URL, D3_LITE_REVISION } from "./engine/webgpu";
import { serializeModel } from "./engine/serialize";
import { fogSquares, ALL_SQUARES, PIECE_NAMES } from "./engine/fov";
import { PIECE_ROLE_WEIGHTS } from "./engine/scoring";
import { KING_BLEND_ALPHA, type PieceLog } from "./engine/relay";
import { createBenchApi } from "./engine/bench";
import type { DecisionModel } from "./engine/types";

type EngineKind = "d3" | "mock";
const GLYPH: Record<PieceSymbol, string> = { k: "♚", q: "♛", r: "♜", b: "♝", n: "♞", p: "♟" };
const esc = (s: string) => s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]!);
const pct = (x: number) => (x * 100).toFixed(1) + "%";
const $ = <T extends HTMLElement>(sel: string) => document.querySelector(sel) as T;

const mock = new HeuristicModel();
let d3: DecisionModel | null = null;
let d3Loading: Promise<void> | null = null;
let engine: EngineKind = "mock";
let gpu: GpuCheck | null = null;
let gpuInit: Promise<void> | null = null;
const game = new GameController(mock);
let playing = false;
let selected: Square | null = null;
let highlight: Set<string> = new Set();
let revealAi = false;
let loopToken = 0;
let lastError = "";
let cache: ModelCache | null = null;

async function refreshCacheStatus() {
  try {
    cache ??= await createModelCache(D3_LITE_URL, undefined, { revision: D3_LITE_REVISION });
    const st = await cache.status();
    $("#cache-status").textContent = st.note;
    // Disabled while d3-lite loads, so the files decision.js is reading are never removed underneath it.
    $<HTMLButtonElement>("#clear-cache").disabled = st.bytes === 0 || !!d3Loading && !d3;
  } catch (e) {
    $("#cache-status").textContent = "Model cache status unavailable: " + (e as Error).message;
  }
}

const activeModel = (): DecisionModel | null => (engine === "d3" ? d3 : mock);

$("#app").innerHTML = `
<header>
  <div class="title"><h1>System One Chess</h1><p>Fog-of-war chess: each piece sees only its legal moves, scores them with a decision model, and relays weighted candidates to its King.</p></div>
</header>
<section class="panel loader">
  <div id="gpu-banner" class="banner info">Checking WebGPU…</div>
  <div class="row">
    <label>Engine
      <select id="engine"><option value="d3">d3-lite (803 MB, WebGPU)</option><option value="mock">Mock / Heuristic Demo (no download)</option></select>
    </label>
    <button id="load" class="primary">Load d3-lite (803 MB)</button>
    <div class="progress"><div id="bar"></div></div>
    <span id="phase" class="muted">Not loaded</span>
  </div>
  <p class="muted small">Weights come from a pinned revision of Hugging Face Jacqkues/d3-lite-decisionjs. They are downloaded once into your browser's private file storage (OPFS) and later visits load from disk with no network requests; without OPFS they stream with HTTP Range requests. Nothing is uploaded.</p>
  <div class="row">
    <span id="cache-status" class="muted small">Checking model cache…</span>
    <button id="clear-cache">Clear cached model</button>
  </div>
</section>
<main>
  <section class="panel board-panel">
    <div class="row controls">
      <label>Mode <select id="mode"><option value="ai-vs-ai">AI vs. AI</option><option value="human-vs-ai">Human vs. AI</option></select></label>
      <label id="color-wrap">You play <select id="color"><option value="w">White</option><option value="b">Black</option></select></label>
      <button id="new">New game</button>
    </div>
    <div class="row controls" id="ai-controls">
      <button id="play" class="primary">Play</button>
      <button id="step">Step 1 ply</button>
      <label>Speed <input id="speed" type="range" min="0" max="2000" step="100" value="600" /> <span id="speed-v">600 ms</span></label>
    </div>
    <div class="row controls" id="fog-controls">
      <label class="check"><input id="reveal" type="checkbox" /> Reveal the AI's relay log (breaks the fog)</label>
    </div>
    <div id="status" class="status"></div>
    <div class="captured" id="cap-top"></div>
    <div id="board" class="board"></div>
    <div class="captured" id="cap-bottom"></div>
    <h3>Moves</h3>
    <ol id="moves" class="moves"></ol>
  </section>
  <section class="panel log-panel">
    <h2>Piece → King relay log</h2>
    <p class="muted small">Phase 1: each piece scores every legal move it can see (one batched decision.js call); weights are normalized per piece. Phase 2: the King pools all candidates (his own included), multiplies by role weight (K ${PIECE_ROLE_WEIGHTS.k} · Q ${PIECE_ROLE_WEIGHTS.q} · R ${PIECE_ROLE_WEIGHTS.r} · B ${PIECE_ROLE_WEIGHTS.b} · N ${PIECE_ROLE_WEIGHTS.n} · P ${PIECE_ROLE_WEIGHTS.p}), then makes one systemOne choice over the pool. Each move scores role weight × lift, where lift = (piece's move count) × (its normalized weight); lift 1.0 is a move the piece rates as average, so a piece with one move is neutral. Final ∝ pool share<sup>α</sup> × King probability<sup>1−α</sup>, with KING_BLEND_ALPHA α = ${KING_BLEND_ALPHA}. Hover a piece to see its field of view.</p>
    <div id="log"></div>
  </section>
</main>
<div id="promo" class="modal hidden"><div class="modal-box"><h3>Promote to</h3><div id="promo-opts" class="promo-opts"></div></div></div>
<footer class="muted small">Rules by chess.js · decisions by <a href="https://github.com/Jacqkues/decision.js" target="_blank" rel="noopener">decision.js</a> (Apache-2.0, pinned 4782abf) · model <a href="https://huggingface.co/Jacqkues/d3-lite-decisionjs" target="_blank" rel="noopener">d3-lite</a> (Apache-2.0)</footer>
`;

// ---------- engine / loader ----------
function setPhase(t: string) { $("#phase").textContent = t; }
function setBar(f: number) { $("#bar").style.width = Math.max(0, Math.min(100, f * 100)).toFixed(1) + "%"; }
function banner(kind: "ok" | "warn" | "error" | "info", text: string) { const b = $("#gpu-banner"); b.className = "banner " + kind; b.textContent = text; }

/** The GPU device was lost after loading: drop the model and let the user reload it without refreshing. */
function onDeviceLost(reason: string) {
  playing = false; loopToken++;
  try { d3?.destroy?.(); } catch { /* already lost */ }
  d3 = null; d3Loading = null;
  const btn = $<HTMLButtonElement>("#load");
  btn.disabled = false; btn.textContent = "Reload d3-lite";
  setPhase("GPU device lost");
  setBar(0);
  banner("error", "The GPU device was lost (" + reason + "). The model was unloaded. Click \u201cReload d3-lite\u201d to load it again (from the on-disk cache when available), or switch to the Mock engine. No page refresh needed.");
  if (engine === "d3") game.setModel(mock);
  render();
}

async function ensureD3(): Promise<void> {
  if (d3) return;
  if (d3Loading) return d3Loading;
  const btn = $<HTMLButtonElement>("#load");
  btn.disabled = true;
  d3Loading = (async () => {
    try {
      if (gpu && !gpu.ok) throw new Error("decision.js: WebGPU is not available");
      const t0 = performance.now();
      $<HTMLButtonElement>("#clear-cache").disabled = true;
      try { cache ??= await createModelCache(D3_LITE_URL, undefined, { revision: D3_LITE_REVISION }); } catch { cache = null; }
      const mb = (n: number) => (n / 1e6).toFixed(0);
      const raw = await loadD3({
        onDownload: (loaded, total) => { setBar(loaded / total); setPhase("Downloading d3-lite into the on-disk cache (one time): " + mb(loaded) + " / " + mb(total) + " MB (" + pct(loaded / total) + ")"); },
        onProgress: (loaded, total) => { setBar(loaded / total); setPhase("Loading weights: " + mb(loaded) + " / " + mb(total) + " MB (" + pct(loaded / total) + ")" + (loaded >= total ? " · building GPU pipelines…" : "")); },
        onPhase: setPhase,
        onDeviceLost,
      }, cache);
      // One serialized queue for the d3 engine, shared by the game and the bench hook.
      d3 = serializeModel(raw, {
        onWedged: ({ hardDeadlineMs }) => banner("warn", "d3-lite did not finish a call within " + (hardDeadlineMs / 1000).toFixed(0) + " s; reloading it from the disk cache…"),
        onReloaded: () => banner("ok", "d3-lite was reloaded after a stuck call."),
        onReloadFailed: (e) => banner("error", "Reloading d3-lite after a stuck call failed: " + explainLoadError(e).message),
      });
      void refreshCacheStatus();
      setBar(1);
      setPhase("d3-lite ready in " + ((performance.now() - t0) / 1000).toFixed(1) + " s");
      banner("ok", "d3-lite loaded on WebGPU. Pieces and King now decide with the real model.");
      btn.textContent = "d3-lite loaded";
      if (engine === "d3") game.setModel(d3);
    } catch (e) {
      const x = explainLoadError(e);
      banner("error", "Could not load d3-lite [" + x.code + "]: " + x.message + " You can still play with the Mock / Heuristic Demo engine.");
      setPhase("Load failed");
      btn.disabled = false;
      d3Loading = null;
      // The fill may have finished before the failure: re-enable Clear and show what is really on disk (N2).
      void refreshCacheStatus();
      throw e;
    }
  })();
  return d3Loading;
}

function setEngine(k: EngineKind) {
  engine = k;
  $<HTMLSelectElement>("#engine").value = k;
  $<HTMLButtonElement>("#load").style.display = k === "d3" ? "" : "none";
  game.setModel(activeModel() ?? mock);
  render();
}

async function initGpu() {
  gpu = await checkWebGPU();
  const forceMock = new URLSearchParams(location.search).get("engine") === "mock";
  if (gpu.ok) { banner("ok", gpu.message + " Load d3-lite to start (803 MB, one-time download per cache)."); setEngine(forceMock ? "mock" : "d3"); }
  else {
    banner("warn", gpu.message + " Missing: " + gpu.missing.join(", ") + ". Switched to the Mock / Heuristic Demo engine.");
    $<HTMLButtonElement>("#load").disabled = true;
    setEngine("mock");
  }
}

// ---------- game flow ----------
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

async function aiTurn(): Promise<boolean> {
  const model = activeModel();
  if (!model) { lastError = "Load d3-lite first (or switch to the Mock engine)."; render(); return false; }
  game.setModel(model);
  render();
  const rec = await game.aiStep();
  if (rec?.piecesError) lastError = "Model error during the pieces' call: " + explainLoadError(new Error(rec.piecesError)).message;
  render();
  return !!rec;
}

async function playLoop() {
  const token = ++loopToken;
  while (playing && token === loopToken && game.mode === "ai-vs-ai" && !game.status().over) {
    const ok = await aiTurn();
    if (!ok) break;
    await sleep(Number($<HTMLInputElement>("#speed").value));
  }
  if (token === loopToken) { playing = false; render(); }
}

function maybeAiReply() {
  if (game.mode === "human-vs-ai" && !game.isHumanTurn() && !game.status().over) void aiTurn();
}

function newGame() {
  playing = false; loopToken++; selected = null; highlight = new Set(); lastError = "";
  const mode = $<HTMLSelectElement>("#mode").value as "ai-vs-ai" | "human-vs-ai";
  game.newGame({ mode, humanColor: $<HTMLSelectElement>("#color").value as Color });
  render();
  maybeAiReply();
}

// ---------- rendering ----------
function fogged(): boolean { return game.mode === "human-vs-ai" && !game.status().over; }

function renderBoard() {
  const board = $("#board");
  const flip = game.mode === "human-vs-ai" && game.humanColor === "b";
  const order = flip ? [...ALL_SQUARES].reverse() : ALL_SQUARES;
  const fog = fogged() ? fogSquares(game.chess, game.humanColor) : null;
  const hist = game.chess.history({ verbose: true });
  const last = hist[hist.length - 1];
  const lastVisible = last && (!fog || last.color === game.humanColor);
  const checkSq = game.chess.inCheck() ? ALL_SQUARES.find((s) => { const p = game.chess.get(s); return p?.type === "k" && p.color === game.chess.turn(); }) : undefined;
  const targets = selected ? new Set(game.chess.moves({ square: selected, verbose: true }).map((m) => m.to)) : new Set<string>();
  let html = "";
  order.forEach((s, i) => {
    const file = s.charCodeAt(0) - 97, rank = Number(s[1]);
    const dark = (file + rank) % 2 === 0;
    const hidden = fog && !fog.has(s);
    const p = hidden ? undefined : game.chess.get(s);
    const cls = ["sq", dark ? "dark" : "light"];
    if (hidden) cls.push("fog");
    if (lastVisible && (s === last!.from || s === last!.to) && !hidden) cls.push("last");
    if (checkSq === s && !hidden) cls.push("check");
    if (selected === s) cls.push("sel");
    if (targets.has(s)) cls.push(p ? "target-cap" : "target");
    if (highlight.has(s)) cls.push("fov");
    const col = i % 8, row = Math.floor(i / 8);
    const coordF = row === 7 ? '<span class="cf">' + s[0] + "</span>" : "";
    const coordR = col === 0 ? '<span class="cr">' + s[1] + "</span>" : "";
    html += '<button class="' + cls.join(" ") + '" data-sq="' + s + '" aria-label="' + s + '">' + coordR + coordF + (p ? '<span class="pc ' + p.color + '">' + GLYPH[p.type] + "</span>" : "") + "</button>";
  });
  board.innerHTML = html;
}

function renderCaptured() {
  const lost: Record<Color, PieceSymbol[]> = { w: [], b: [] };
  for (const m of game.chess.history({ verbose: true })) if (m.captured) lost[m.color === "w" ? "b" : "w"].push(m.captured);
  const fmt = (c: Color) => lost[c].map((t) => '<span class="pc ' + c + '">' + GLYPH[t] + "</span>").join("");
  const flip = game.mode === "human-vs-ai" && game.humanColor === "b";
  $("#cap-top").innerHTML = fmt(flip ? "b" : "w");
  $("#cap-bottom").innerHTML = fmt(flip ? "w" : "b");
}

function renderMoves() {
  const hist = game.chess.history({ verbose: true });
  const fog = fogged();
  let html = "";
  for (let i = 0; i < hist.length; i += 2) {
    const show = (m: (typeof hist)[number] | undefined) => (!m ? "" : fog && m.color !== game.humanColor ? "??" : m.san);
    html += "<li><span>" + esc(show(hist[i])) + "</span><span>" + esc(show(hist[i + 1])) + "</span></li>";
  }
  const ol = $("#moves"); ol.innerHTML = html; ol.scrollTop = ol.scrollHeight;
}

function statusText(): string {
  const st = game.status();
  const name = (c: Color) => (c === "w" ? "White" : "Black");
  if (st.over) return st.result === "checkmate" ? "Checkmate: " + name(st.winner!) + " wins." : st.result === "stalemate" ? "Stalemate: draw." : "Draw (" + st.reason + ").";
  const who = name(game.chess.turn());
  const eng = engine === "d3" ? (d3 ? "d3-lite" : "d3-lite (not loaded)") : "Mock engine";
  if (game.thinking) return who + " is thinking (" + eng + ")…";
  if (game.mode === "human-vs-ai") return (game.isHumanTurn() ? "Your move (" + who + ")" : who + " (AI) to move") + (game.chess.inCheck() && game.isHumanTurn() ? ": you are in check!" : "") + " · " + eng;
  return who + " to move" + (game.chess.inCheck() ? " (in check)" : "") + " · " + eng;
}

function pieceLabel(p: { type: PieceSymbol; color: Color; square: string }) {
  return '<span class="pc ' + p.color + '">' + GLYPH[p.type] + "</span> " + PIECE_NAMES[p.type] + " " + p.square;
}

function renderPiece(l: PieceLog, roleWeights: Record<PieceSymbol, number>): string {
  const fov = l.fov.join(" ");
  let body: string;
  if (l.status === "immobile") body = '<span class="badge gray">immobile · no model call · nothing relayed</span>';
  else if (l.status === "no-response") body = '<span class="badge red">no response (' + esc(l.note ?? "") + ") · nothing relayed</span>";
  else {
    const r = l.relay!;
    const items = r.moves.map((m, i) => [m.san, r.normalizedWeights[i]!] as const).sort((a, b) => b[1] - a[1]);
    body = (l.status === "single" ? '<span class="badge blue">1 legal move → weight 1.0, no model call</span> ' : "") +
      items.map(([san, w]) => '<span class="cand"><b>' + esc(san) + "</b> " + pct(w) + "</span>").join(" ") +
      (l.truncated.length ? ' <span class="badge gray">' + l.truncated.length + " capped (weight 0)</span>" : "");
  }
  return '<div class="piece" data-fov="' + fov + '"><div class="pl">' + pieceLabel(l.piece) + ' <span class="muted small">role ×' + roleWeights[l.piece.type] + " · FOV " + l.fov.length + " sq</span></div><div>" + body + "</div></div>";
}

function renderRecord(rec: TurnRecord): string {
  const k = rec.king;
  const src = k.source === "king-choice" ? "King systemOne choice" : k.source === "forced" ? "forced (" + esc(k.note ?? "") + ")" : k.source === "pool-top" ? "top pool move (" + esc(k.note ?? "") + ")" : k.source === "fallback-pool" ? "fallback: top pool move (" + esc(k.note ?? "") + ")" : k.source === "no-relay" ? "no-relay baseline" : "fallback: random legal move (" + esc(k.note ?? "") + ")";
  const rows = k.ranking.slice(0, 12).map((c, i) =>
    '<tr class="' + (c.uci === k.uci ? "chosen" : "") + '" data-fov="' + c.piece.square + " " + c.uci.slice(2, 4) + '"><td>' + (i + 1) + "</td><td><b>" + esc(c.san) + "</b></td><td>" + GLYPH[c.piece.type] + " " + c.piece.square + "</td><td>" + pct(c.normalizedWeight) + "</td><td>" + c.pieceMoveCount + "</td><td>" + c.lift.toFixed(2) + "</td><td>×" + c.roleWeight + "</td><td>" + pct(c.share) + "</td><td>" + pct(c.kingProb) + "</td><td>" + pct(c.final) + "</td><td>" + (c.repetitionCount ? (c.repetitionCount >= 2 ? "3rd×" : "repeat") + " ×" + (c.repetitionFactor ?? 1) : "–") + "</td></tr>").join("");
  const mobile = rec.pieces.filter((p) => p.status !== "immobile").length;
  return '<article class="ply"><header><b>Ply ' + rec.ply + "</b> · " + (rec.color === "w" ? "White" : "Black") + (rec.inCheck ? ' · <span class="badge red">King in check</span>' : "") +
    " · played <b>" + esc(rec.san ?? k.uci) + "</b></header>" +
    '<details><summary>Phase 1 · pieces (' + mobile + "/" + rec.pieces.length + " mobile) · " + rec.msPieces.toFixed(0) + " ms</summary>" + rec.pieces.map((p) => renderPiece(p, rec.roleWeights as Record<PieceSymbol, number>)).join("") + "</details>" +
    '<div class="king"><div>Phase 2 · King · <span class="badge ' + (k.source === "king-choice" ? "green" : k.source === "forced" ? "blue" : "red") + '">' + src + "</span> · " + rec.msKing.toFixed(0) + " ms · pool of " + rec.pool.length + " · α = " + rec.kingBlendAlpha + " · tempering lift^" + rec.tempering.liftExponent + " role^" + rec.tempering.roleExponent + (rec.repetition ? " · repetition avoidance " + (rec.repetition.enabled ? "on" : "off") + (rec.repetition.excludedThreefold.length ? " (excluded threefold: " + esc(rec.repetition.excludedThreefold.join(", ")) + ")" : "") + (rec.repetition.penalized.length ? " (penalized repeats: " + esc(rec.repetition.penalized.join(", ")) + ")" : "") : "") + (rec.degraded || rec.malformed ? ' · <span class="badge red">' + (rec.degraded ? "degraded" : "malformed") + (rec.degradedReason ? ": " + esc(rec.degradedReason) : "") + "</span>" : "") + "</div>" +
    (rows ? '<table><thead><tr><th>#</th><th>move</th><th>piece</th><th>piece w</th><th>moves</th><th>lift</th><th>role</th><th>pool share</th><th>King p</th><th>final</th><th>repetition</th></tr></thead><tbody>' + rows + "</tbody></table>" : "") +
    "</div></article>";
}

function renderLog() {
  const log = $("#log");
  const recs = game.records.filter((r) => !fogged() || revealAi || r.color === game.humanColor);
  const hiddenCount = game.records.length - recs.length;
  log.innerHTML = (lastError ? '<div class="banner error">' + esc(lastError) + "</div>" : "") +
    (hiddenCount ? '<div class="banner info">' + hiddenCount + " AI turn(s) hidden by the fog. Tick “Reveal the AI's relay log” to watch its pieces decide.</div>" : "") +
    (recs.length ? '<div class="row"><button id="copy-log">Copy log as JSON</button></div>' + [...recs].reverse().map(renderRecord).join("") : '<p class="muted">No moves yet.</p>');
  // open the newest phase-1 block
  log.querySelector("details")?.setAttribute("open", "");
}

function render() {
  const human = game.mode === "human-vs-ai";
  $("#color-wrap").style.display = human ? "" : "none";
  $("#ai-controls").style.display = human ? "none" : "";
  $("#fog-controls").style.display = human ? "" : "none";
  $<HTMLButtonElement>("#play").textContent = playing ? "Pause" : "Play";
  const noModel = !activeModel();
  $<HTMLButtonElement>("#play").disabled = noModel || game.status().over;
  $<HTMLButtonElement>("#step").disabled = noModel || playing || game.thinking || game.status().over;
  $("#status").textContent = statusText();
  renderBoard(); renderCaptured(); renderMoves(); renderLog();
}

// ---------- events ----------
function askPromotion(color: Color): Promise<PieceSymbol | null> {
  return new Promise((resolve) => {
    const modal = $("#promo");
    $("#promo-opts").innerHTML = (["q", "r", "b", "n"] as PieceSymbol[]).map((t) => '<button data-p="' + t + '"><span class="pc ' + color + '">' + GLYPH[t] + "</span>" + PIECE_NAMES[t] + "</button>").join("");
    modal.classList.remove("hidden");
    modal.onclick = (e) => {
      const b = (e.target as HTMLElement).closest("button");
      modal.classList.add("hidden");
      resolve(b ? (b.dataset.p as PieceSymbol) : null);
    };
  });
}

$("#board").addEventListener("click", async (e) => {
  const el = (e.target as HTMLElement).closest(".sq") as HTMLElement | null;
  if (!el || !game.isHumanTurn() || game.thinking) return;
  const sq = el.dataset.sq as Square;
  const p = game.chess.get(sq);
  if (selected && sq !== selected) {
    const legal = game.chess.moves({ square: selected, verbose: true }).some((m) => m.to === sq);
    if (legal) {
      let promo: PieceSymbol | null | undefined;
      if (game.needsPromotion(selected, sq)) { promo = await askPromotion(game.humanColor); if (!promo) return; }
      const from = selected; selected = null;
      if (game.humanMove(from, sq, promo ?? undefined)) { render(); maybeAiReply(); }
      return;
    }
  }
  selected = p && p.color === game.humanColor && sq !== selected ? sq : null;
  render();
});

$("#log").addEventListener("mouseover", (e) => {
  const el = (e.target as HTMLElement).closest("[data-fov]") as HTMLElement | null;
  const next = new Set(el ? el.dataset.fov!.split(" ").filter(Boolean) : []);
  if ([...next].join() === [...highlight].join()) return;
  highlight = next; renderBoard();
});
$("#log").addEventListener("mouseleave", () => { highlight = new Set(); renderBoard(); });
$("#log").addEventListener("click", (e) => {
  const el = (e.target as HTMLElement).closest("[data-fov]") as HTMLElement | null;
  if (el) { highlight = new Set(el.dataset.fov!.split(" ").filter(Boolean)); renderBoard(); }
});

$("#engine").addEventListener("change", (e) => setEngine((e.target as HTMLSelectElement).value as EngineKind));
$("#load").addEventListener("click", () => { ensureD3().then(render, () => render()); });
$("#clear-cache").addEventListener("click", async () => {
  if (d3Loading && !d3) return;
  cache ??= await createModelCache(D3_LITE_URL, undefined, { revision: D3_LITE_REVISION });
  await cache.clear();
  await refreshCacheStatus();
});
void refreshCacheStatus();
$("#mode").addEventListener("change", newGame);
$("#color").addEventListener("change", newGame);
$("#new").addEventListener("click", newGame);
$("#reveal").addEventListener("change", (e) => { revealAi = (e.target as HTMLInputElement).checked; renderLog(); });
$("#speed").addEventListener("input", (e) => { $("#speed-v").textContent = (e.target as HTMLInputElement).value + " ms"; });
$("#play").addEventListener("click", () => { playing = !playing; render(); if (playing) void playLoop(); });
$("#step").addEventListener("click", () => { if (!playing) void aiTurn(); });
$("#log").addEventListener("click", (e) => {
  if ((e.target as HTMLElement).closest("#copy-log")) {
    const recs = game.records.filter((r) => !fogged() || revealAi || r.color === game.humanColor);
    void navigator.clipboard?.writeText(JSON.stringify(recs, null, 2));
  }
});

// ---------- headless benchmark hook (no UI) ----------
declare global { interface Window { systemOneChess: ReturnType<typeof createBenchApi> } }
window.systemOneChess = createBenchApi({
  getModel: () => { const m = activeModel(); if (!m) throw new Error("model not ready: call systemOneChess.ready() first"); return m; },
  ensureReady: async () => { await gpuInit; if (engine === "d3") await ensureD3(); },
});

game.newGame({ mode: "ai-vs-ai" });
render();
gpuInit = initGpu().then(render);
