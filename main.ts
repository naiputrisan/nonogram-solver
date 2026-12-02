// Nonogram solver for make.fun's "Build the best nonogram solver,
// 2 December 2026" bounty. Written from scratch in-session.
//
// Approach (own design):
//   1. Exact line solving: forward/backward DP over each line's clue
//      blocks, driven to a fixed point by a worklist (propagation).
//      Line solving alone cannot finish these puzzles, so:
//   2. Loopy belief propagation over the row+column factor graph.
//      Messages are log-odds; a factor's message to a cell is the
//      logit of the cell's cavity marginal from a weighted DP over
//      that line's block automaton (the cell's own incoming message
//      excluded, so nothing is counted twice). The resulting beliefs
//      account for row and column constraints jointly.
//   3. Cautious decimation: fix only cells whose belief is extreme
//      (>= 0.99999 or <= 0.00001), propagate, repeat. Extreme beliefs
//      are reliable; a wrong fix would poison the rest.
//   4. Exact finish: the remaining "hard core" (typically 100-300
//      cells) is solved by cell-DFS with seeded propagation,
//      branching on the most-confident remaining cell.
//   5. Fallback: if an attempt fails, retry with a stricter threshold
//      (0.999999); if that fails too, output the belief-rounded grid
//      so the instance is still answered in the stated format.
//
// Deterministic: fixed thresholds, orders and work budgets (node
// counts), no clock reads, no randomness. The whole 10-puzzle set
// is budgeted by work, not by the wall clock.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;
const COUNT_CAP = 1e12;

// ------------------------------------------------------------ scratch
const SCR = {
  prefE: new Int32Array(128), prefF: new Int32Array(128),
  F: new Uint8Array(2048), B: new Uint8Array(2048),
  fillPos: new Uint8Array(128), emptyPos: new Uint8Array(128),
  diff: new Int32Array(129),
  cntF: new Float64Array(2048), cntB: new Float64Array(2048),
  fillCount: new Float64Array(128), emptyCount: new Float64Array(128),
  line: new Int8Array(128),
  line8: new Int8Array(128),
  changed: new Int32Array(128),
};
function growI32(a, n) { return a.length >= n ? a : new Int32Array(n * 2); }
function growU8(a, n) { return a.length >= n ? a : new Uint8Array(n * 2); }
function growF64(a, n) { return a.length >= n ? a : new Float64Array(n * 2); }

// ------------------------------------------------------------ parsing
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return {
    width, height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

function cluesMatch(cells, clue) {
  const got = [];
  let run = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === FILLED) run++;
    else if (run > 0) { got.push(run); run = 0; }
  }
  if (run > 0) got.push(run);
  if (got.length !== clue.length) return false;
  for (let i = 0; i < got.length; i++) if (got[i] !== clue[i]) return false;
  return true;
}

// ------------------------------------------------------------ line DP
//
// analyzeLine(cells, clue, wantCounts, out): exact per-cell
// possibilities for one line. `cells` is Int8Array (-1/0/1).
// out: { contradiction, fillPos, emptyPos, placements, fillCount,
//        emptyCount } — arrays are scratch, valid until the next call.
function analyzeLine(cells, clue, wantCounts, out) {
  const n = cells.length;
  const k = clue.length;
  const W = k + 1;
  const size = (n + 2) * W;
  SCR.prefE = growI32(SCR.prefE, n + 1);
  SCR.prefF = growI32(SCR.prefF, n + 1);
  SCR.F = growU8(SCR.F, size);
  SCR.B = growU8(SCR.B, size);
  SCR.fillPos = growU8(SCR.fillPos, n);
  SCR.emptyPos = growU8(SCR.emptyPos, n);
  SCR.diff = growI32(SCR.diff, n + 1);
  const { prefE, prefF, F, B, fillPos, emptyPos, diff } = SCR;
  for (let i = 0; i < n; i++) {
    prefE[i + 1] = prefE[i] + (cells[i] === EMPTY ? 1 : 0);
    prefF[i + 1] = prefF[i] + (cells[i] === FILLED ? 1 : 0);
  }
  for (let i = 0; i < size; i++) { F[i] = 0; B[i] = 0; }
  for (let i = 0; i < n; i++) { fillPos[i] = 0; emptyPos[i] = 0; }
  for (let i = 0; i <= n; i++) diff[i] = 0;
  const blockOk = (s, len) => s + len <= n && prefE[s + len] - prefE[s] === 0;

  F[0] = 1;
  for (let i = 0; i <= n; i++) {
    for (let j = 0; j <= k; j++) {
      if (!F[i * W + j]) continue;
      if (i < n && cells[i] !== FILLED) F[(i + 1) * W + j] = 1;
      if (j < k) {
        const len = clue[j];
        if (blockOk(i, len)) {
          const end = i + len;
          if (end === n) F[n * W + (j + 1)] = 1;
          else if (cells[end] !== FILLED) F[(end + 1) * W + (j + 1)] = 1;
        }
      }
    }
  }
  if (!F[n * W + k]) { out.contradiction = true; return out; }
  out.contradiction = false;

  B[n * W + k] = 1;
  for (let i = n; i >= 0; i--) {
    for (let j = k; j >= 0; j--) {
      if (i === n && j === k) continue;
      let ok = 0;
      if (i < n && cells[i] !== FILLED && B[(i + 1) * W + j]) ok = 1;
      if (!ok && j < k) {
        const len = clue[j];
        if (blockOk(i, len)) {
          const end = i + len;
          if (end === n) ok = B[n * W + (j + 1)];
          else if (cells[end] !== FILLED) ok = B[(end + 1) * W + (j + 1)];
        }
      }
      B[i * W + j] = ok;
    }
  }

  for (let p = 0; p < n; p++) {
    for (let j = 0; j <= k; j++) {
      if (F[p * W + j] && cells[p] !== FILLED && B[(p + 1) * W + j]) { emptyPos[p] = 1; break; }
    }
  }
  // Valid block starts: mark covered cells and separators.
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= n; s++) {
      if (!F[s * W + j] || !blockOk(s, len)) continue;
      const end = s + len;
      const ok = end === n ? B[n * W + (j + 1)] : (cells[end] !== FILLED && B[(end + 1) * W + (j + 1)]);
      if (!ok) continue;
      diff[s]++; diff[end]--;
      if (end < n) emptyPos[end] = 1; // mandatory separator can be empty
    }
  }
  let run = 0;
  for (let p = 0; p < n; p++) { run += diff[p]; if (run > 0) fillPos[p] = 1; }

  out.fillPos = fillPos;
  out.emptyPos = emptyPos;
  out.placements = 0;
  out.fillCount = null;
  out.emptyCount = null;

  if (wantCounts) {
    SCR.cntF = growF64(SCR.cntF, size);
    SCR.cntB = growF64(SCR.cntB, size);
    SCR.fillCount = growF64(SCR.fillCount, n);
    SCR.emptyCount = growF64(SCR.emptyCount, n);
    const { cntF, cntB, fillCount, emptyCount } = SCR;
    for (let i = 0; i < size; i++) { cntF[i] = 0; cntB[i] = 0; }
    for (let i = 0; i < n; i++) { fillCount[i] = 0; emptyCount[i] = 0; }
    cntF[0] = 1;
    for (let i = 0; i <= n; i++) {
      for (let j = 0; j <= k; j++) {
        const c = cntF[i * W + j];
        if (c === 0) continue;
        if (i < n && cells[i] !== FILLED) {
          const t = (i + 1) * W + j;
          cntF[t] = Math.min(COUNT_CAP, cntF[t] + c);
        }
        if (j < k) {
          const len = clue[j];
          if (blockOk(i, len)) {
            const end = i + len;
            if (end === n) {
              const t = n * W + (j + 1);
              cntF[t] = Math.min(COUNT_CAP, cntF[t] + c);
            } else if (cells[end] !== FILLED) {
              const t = (end + 1) * W + (j + 1);
              cntF[t] = Math.min(COUNT_CAP, cntF[t] + c);
            }
          }
        }
      }
    }
    cntB[n * W + k] = 1;
    for (let i = n; i >= 0; i--) {
      for (let j = k; j >= 0; j--) {
        if (i === n && j === k) continue;
        let tot = 0;
        if (i < n && cells[i] !== FILLED) tot += cntB[(i + 1) * W + j];
        if (j < k) {
          const len = clue[j];
          if (blockOk(i, len)) {
            const end = i + len;
            if (end === n) tot += cntB[n * W + (j + 1)];
            else if (cells[end] !== FILLED) tot += cntB[(end + 1) * W + (j + 1)];
          }
        }
        cntB[i * W + j] = Math.min(COUNT_CAP, tot);
      }
    }
    const total = cntF[n * W + k];
    out.placements = total;
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= n; s++) {
        if (!F[s * W + j] || !blockOk(s, len)) continue;
        const end = s + len;
        const ok = end === n ? B[n * W + (j + 1)] : (cells[end] !== FILLED && B[(end + 1) * W + (j + 1)]);
        if (!ok) continue;
        const after = end === n ? n * W + (j + 1) : (end + 1) * W + (j + 1);
        const ways = Math.min(COUNT_CAP, cntF[s * W + j] * cntB[after]);
        for (let p = s; p < end; p++) fillCount[p] = Math.min(COUNT_CAP, fillCount[p] + ways);
      }
    }
    for (let p = 0; p < n; p++) emptyCount[p] = total - fillCount[p];
    out.fillCount = fillCount;
    out.emptyCount = emptyCount;
  }
  return out;
}

// ------------------------------------------------------------ propagate
const LINE_OUT = {};

function propagate(grid, puzzle) {
  return propagateSeeded(grid, puzzle, null);
}

// Worklist propagation seeded with only `seedIds` (line ids: rows
// 0..H-1, columns H..H+W-1). Pass null to seed with every line (full
// re-analysis). Seeding with just the lines crossing a newly fixed
// cell makes each search node far cheaper than a full propagate.
function propagateSeeded(grid, puzzle, seedIds) {
  const { width: W, height: H } = puzzle;
  const total = H + W;
  const queue = [];
  const inQ = new Uint8Array(total);
  if (seedIds === null) {
    for (let i = 0; i < total; i++) { queue.push(i); inQ[i] = 1; }
  } else {
    for (const id of seedIds) { if (!inQ[id]) { queue.push(id); inQ[id] = 1; } }
  }
  let qHead = 0;
  let changedAny = false;
  SCR.line8 = SCR.line8.length >= Math.max(W, H) ? SCR.line8 : new Int8Array(Math.max(W, H) * 2);
  const line = SCR.line8;
  SCR.changed = growI32(SCR.changed, Math.max(W, H));
  const changed = SCR.changed;
  while (qHead < queue.length) {
    const id = queue[qHead++];
    inQ[id] = 0;
    const isRow = id < H;
    const idx = isRow ? id : id - H;
    const n = isRow ? W : H;
    const clue = isRow ? puzzle.rows[idx] : puzzle.cols[idx];
    if (isRow) for (let x = 0; x < W; x++) line[x] = grid[idx * W + x];
    else for (let y = 0; y < H; y++) line[y] = grid[y * W + idx];
    // NB: pass a view of exactly n cells — analyzeLine uses cells.length.
    const a = analyzeLine(line.subarray(0, n), clue, false, LINE_OUT);
    if (a.contradiction) return { ok: false, changedAny };
    let nChanged = 0;
    for (let p = 0; p < n; p++) {
      if (line[p] !== UNKNOWN) continue;
      let v = UNKNOWN;
      if (a.fillPos[p] && !a.emptyPos[p]) v = FILLED;
      else if (a.emptyPos[p] && !a.fillPos[p]) v = EMPTY;
      else if (!a.fillPos[p] && !a.emptyPos[p]) return { ok: false, changedAny };
      if (v !== UNKNOWN) {
        if (isRow) grid[idx * W + p] = v;
        else grid[p * W + idx] = v;
        changed[nChanged++] = p;
      }
    }
    if (nChanged > 0) {
      changedAny = true;
      for (let i = 0; i < nChanged; i++) {
        const other = isRow ? H + changed[i] : changed[i];
        if (!inQ[other]) { queue.push(other); inQ[other] = 1; }
      }
    }
  }
  return { ok: true, changedAny };
}

function countUnknown(grid) {
  let c = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) c++;
  return c;
}

function gridSolved(grid, puzzle) {
  const { width: W, height: H } = puzzle;
  SCR.line8 = SCR.line8.length >= Math.max(W, H) ? SCR.line8 : new Int8Array(Math.max(W, H) * 2);
  const line = SCR.line8;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) line[x] = grid[y * W + x];
    if (!cluesMatch(line.subarray(0, W), puzzle.rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) line[y] = grid[y * W + x];
    if (!cluesMatch(line.subarray(0, H), puzzle.cols[x])) return false;
  }
  return true;
}

function gridText(puzzle, grid) {
  const { width: W, height: H } = puzzle;
  const rows = [];
  for (let y = 0; y < H; y++) {
    let s = '';
    for (let x = 0; x < W; x++) s += grid[y * W + x] === FILLED ? '#' : '.';
    rows.push(s);
  }
  return rows.join('\n') + '\n';
}

// ------------------------------------------------------------ automaton
// Block automaton for one clue: states are "between blocks" (0..k)
// and "inside block j" positions. `trans` maps (state, value) to the
// next state (-1 = impossible). `can[t]` is the set of states from
// which the line can still be completed in the remaining t cells.
// `cnt[t][s]` counts completions (capped) from state s at position t.
function makeAutomaton(clue, total) {
  const k = clue.length;
  const inBlockBase = k + 1;
  const blockOffset = [];
  let s = inBlockBase;
  for (let j = 0; j < k; j++) { blockOffset.push(s); s += clue[j]; }
  const S = s;
  const trans = new Int32Array(S * 2).fill(-1);
  const setT = (st, v, ns) => { trans[st * 2 + v] = ns; };
  for (let j = 0; j <= k; j++) {
    setT(j, 0, j);
    if (j < k) setT(j, 1, blockOffset[j]);
  }
  for (let j = 0; j < k; j++) {
    for (let r = 1; r <= clue[j]; r++) {
      const st = blockOffset[j] + (r - 1);
      if (r < clue[j]) setT(st, 1, blockOffset[j] + r);
      if (r === clue[j]) setT(st, 0, j + 1);
    }
  }
  let accept = 0n;
  accept |= 1n << BigInt(k);
  if (k > 0) accept |= 1n << BigInt(blockOffset[k - 1] + clue[k - 1] - 1);
  const can = new Array(total + 1);
  can[total] = accept;
  for (let t = total - 1; t >= 0; t--) {
    let m = 0n;
    for (let st = 0; st < S; st++) {
      for (let v = 0; v <= 1; v++) {
        const ns = trans[st * 2 + v];
        if (ns >= 0 && (can[t + 1] >> BigInt(ns)) & 1n) { m |= 1n << BigInt(st); break; }
      }
    }
    can[t] = m;
  }
  const CAP = 1e12;
  const cnt = new Float64Array((total + 1) * S);
  for (let st = 0; st < S; st++) cnt[total * S + st] = ((accept >> BigInt(st)) & 1n) ? 1 : 0;
  for (let t = total - 1; t >= 0; t--) {
    for (let st = 0; st < S; st++) {
      let tot = 0;
      for (let v = 0; v <= 1; v++) {
        const ns = trans[st * 2 + v];
        if (ns >= 0) tot += cnt[(t + 1) * S + ns];
      }
      cnt[t * S + st] = Math.min(CAP, tot);
    }
  }
  return { S, trans, accept, can, cnt };
}

// ------------------------------------------------------------ belief propagation
const LOGIT_MAX = 30;
function clampLogit(l) { return l > LOGIT_MAX ? LOGIT_MAX : l < -LOGIT_MAX ? -LOGIT_MAX : l; }
function sigmoid(l) {
  if (l >= 0) { const e = Math.exp(-l); return 1 / (1 + e); }
  const e = Math.exp(l); return e / (1 + e);
}

// Weighted line marginals — CAVITY version: for each cell i, the
// marginal P(cell i filled) under the distribution over valid
// placements weighted by the OTHER cells' weights only (cell i's own
// weight excluded). F[i] uses cells < i and B[i+1] cells > i, so
// neither involves w[i]; the cavity marginal is their product summed
// over the transitions, with no w[i] factor. The factor's message to
// cell i is then just logit of this cavity marginal — no subtraction,
// so a saturated incoming weight cannot inflate the message.
function weightedLineMarginals(auto, weights) {
  const n = weights.length;
  const S = auto.S;
  const trans = auto.trans;
  const F = new Float64Array((n + 1) * S);
  F[0] = 1;
  for (let i = 0; i < n; i++) {
    const w1 = weights[i];
    const w0 = 1 - w1;
    let sum = 0;
    for (let s = 0; s < S; s++) {
      const f = F[i * S + s];
      if (f === 0) continue;
      const n0 = trans[s * 2];
      if (n0 >= 0) { F[(i + 1) * S + n0] += f * w0; sum += f * w0; }
      const n1 = trans[s * 2 + 1];
      if (n1 >= 0) { F[(i + 1) * S + n1] += f * w1; sum += f * w1; }
    }
    if (sum === 0) return null;
    const inv = 1 / sum;
    for (let s = 0; s < S; s++) F[(i + 1) * S + s] *= inv;
  }
  const B = new Float64Array((n + 1) * S);
  for (let s = 0; s < S; s++) B[n * S + s] = ((auto.accept >> BigInt(s)) & 1n) ? 1 : 0;
  for (let i = n - 1; i >= 0; i--) {
    const w1 = weights[i];
    const w0 = 1 - w1;
    let sum = 0;
    for (let s = 0; s < S; s++) {
      let tot = 0;
      const n0 = trans[s * 2];
      if (n0 >= 0) tot += w0 * B[(i + 1) * S + n0];
      const n1 = trans[s * 2 + 1];
      if (n1 >= 0) tot += w1 * B[(i + 1) * S + n1];
      B[i * S + s] = tot;
      sum += tot;
    }
    if (sum === 0) return null;
    const inv = 1 / sum;
    for (let s = 0; s < S; s++) B[i * S + s] *= inv;
  }
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let num = 0;
    let den = 0;
    for (let s = 0; s < S; s++) {
      const f = F[i * S + s];
      if (f === 0) continue;
      const n0 = trans[s * 2];
      const n1 = trans[s * 2 + 1];
      if (n1 >= 0) { const t = f * B[(i + 1) * S + n1]; num += t; den += t; }
      if (n0 >= 0) { den += f * B[(i + 1) * S + n0]; }
    }
    out[i] = den === 0 ? 0.5 : num / den;
  }
  return out;
}

// Run BP on a puzzle with `known` hard constraints (Int8Array -1/0/1).
// Returns { beliefs, iters, maxChange, Lrow, Lcol } or
// { contradiction: true }. Automata are cached per puzzle object.
const autoCache = new WeakMap();
function getAutos(puzzle) {
  let a = autoCache.get(puzzle);
  if (!a) {
    a = {
      rowAuto: puzzle.rows.map((r) => makeAutomaton(r, puzzle.width)),
      colAuto: puzzle.cols.map((c) => makeAutomaton(c, puzzle.height)),
    };
    autoCache.set(puzzle, a);
  }
  return a;
}

function runBP(puzzle, known, opts) {
  const { width: W, height: H } = puzzle;
  const maxIters = (opts && opts.maxIters) || 60;
  const damping = (opts && opts.damping) || 0.5;
  const tol = (opts && opts.tol) || 1e-4;
  const { rowAuto, colAuto } = getAutos(puzzle);
  // Messages (log-odds) from row/col factors to cells. Warm-startable:
  // pass opts.init {Lrow, Lcol} to continue from a previous run.
  let Lrow = (opts && opts.init && opts.init.Lrow) ? opts.init.Lrow.slice() : new Float64Array(W * H);
  let Lcol = (opts && opts.init && opts.init.Lcol) ? opts.init.Lcol.slice() : new Float64Array(W * H);
  const weights = new Float64Array(Math.max(W, H));
  let maxChange = Infinity;
  let iters = 0;
  for (let iter = 0; iter < maxIters; iter++) {
    iters = iter + 1;
    maxChange = 0;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const k = known[y * W + x];
        weights[x] = k === 1 ? 1 : k === 0 ? 0 : sigmoid(Lcol[y * W + x]);
      }
      const beliefs = weightedLineMarginals(rowAuto[y], weights.subarray(0, W));
      if (!beliefs) return { contradiction: true, iters };
      for (let x = 0; x < W; x++) {
        const k = known[y * W + x];
        if (k !== -1) continue;
        const b = Math.min(0.999999, Math.max(0.000001, beliefs[x]));
        const logitB = Math.log(b / (1 - b));
        const nw = clampLogit(logitB);
        const ch = Math.abs(nw - Lrow[y * W + x]);
        if (ch > maxChange) maxChange = ch;
        Lrow[y * W + x] = (1 - damping) * Lrow[y * W + x] + damping * nw;
      }
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) {
        const k = known[y * W + x];
        weights[y] = k === 1 ? 1 : k === 0 ? 0 : sigmoid(Lrow[y * W + x]);
      }
      const beliefs = weightedLineMarginals(colAuto[x], weights.subarray(0, H));
      if (!beliefs) return { contradiction: true, iters };
      for (let y = 0; y < H; y++) {
        const k = known[y * W + x];
        if (k !== -1) continue;
        const b = Math.min(0.999999, Math.max(0.000001, beliefs[y]));
        const logitB = Math.log(b / (1 - b));
        const nw = clampLogit(logitB);
        const ch = Math.abs(nw - Lcol[y * W + x]);
        if (ch > maxChange) maxChange = ch;
        Lcol[y * W + x] = (1 - damping) * Lcol[y * W + x] + damping * nw;
      }
    }
    if (maxChange < tol) break;
  }
  const beliefs = new Float64Array(W * H);
  for (let i = 0; i < W * H; i++) {
    beliefs[i] = known[i] === 1 ? 1 : known[i] === 0 ? 0 : sigmoid(Lrow[i] + Lcol[i]);
  }
  return { beliefs, iters, maxChange, Lrow, Lcol };
}

// ------------------------------------------------------------ hard-core finish
// Cell-DFS with seeded propagation, branching on the most-confident
// remaining cell (belief from the last BP run). Deterministic: fixed
// order, node budget. Returns { grid, nodes, solved }.
function solveCore(puzzle, known, beliefs, maxNodes) {
  const W = puzzle.width;
  const H = puzzle.height;
  const N = known.length;
  let nodes = 0;
  const order = [];
  for (let i = 0; i < N; i++) if (known[i] === -1) order.push(i);
  order.sort((a, b) => {
    const ca = Math.abs(beliefs[a] - 0.5);
    const cb = Math.abs(beliefs[b] - 0.5);
    return cb - ca || a - b;
  });

  function dfs(grid, oi) {
    if (nodes >= maxNodes) return null;
    nodes++;
    while (oi < order.length && grid[order[oi]] !== -1) oi++;
    if (oi >= order.length) {
      return gridSolved(grid, puzzle) ? grid : null;
    }
    const idx = order[oi];
    const val = beliefs[idx] >= 0.5 ? 1 : 0;
    const row = Math.floor(idx / W);
    const col = idx % W;
    for (let k = 0; k < 2; k++) {
      const v = k === 0 ? val : 1 - val;
      const g2 = grid.slice();
      g2[idx] = v;
      const pr = propagateSeeded(g2, puzzle, [row, H + col]);
      if (!pr.ok) continue;
      if (countUnknown(g2) === 0) {
        if (gridSolved(g2, puzzle)) return g2;
        continue;
      }
      const r = dfs(g2, oi + 1);
      if (r) return r;
      if (nodes >= maxNodes) return null;
    }
    return null;
  }
  const r = dfs(known.slice(), 0);
  return { grid: r, nodes, solved: !!r };
}

// ------------------------------------------------------------ top level
// Global work budget for the whole set (node counts, not wall clock,
// so the two graded executions behave identically).
const BUDGET = {
  bpRounds: 0,
  bpRoundsMax: 40,
  coreNodes: 0,
  coreNodesMax: 25000,
};

// Best-effort grid: known cells kept, unknowns filled by belief
// (>= 0.5 filled) or empty when no beliefs exist.
function bestEffort(known, beliefs) {
  const grid = known.slice();
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] === UNKNOWN) grid[i] = beliefs && beliefs[i] >= 0.5 ? FILLED : EMPTY;
  }
  return grid;
}

// One decimation attempt at threshold HI. Returns
// { solved, grid, beliefs } — grid is the solved grid when solved,
// else a best-effort grid (never null) so the instance is always
// answered in the stated format.
function attempt(puzzle, HI, maxRounds) {
  const { width: W, height: H } = puzzle;
  const known = new Int8Array(W * H).fill(UNKNOWN);
  propagate(known, puzzle);
  if (countUnknown(known) === 0) {
    return { solved: gridSolved(known, puzzle), grid: known, beliefs: null };
  }
  let lastMessages = null;
  let beliefs = null;
  let rounds = 0;
  // Cells dropped by a halved batch: suspect (a wrong fix hides among
  // them). Never decimate them again; the exact core search decides
  // them. This stops a suspect cell being re-included round after
  // round and poisoning a later batch.
  const banned = new Uint8Array(W * H);
  for (rounds = 0; rounds < maxRounds; rounds++) {
    if (BUDGET.bpRounds >= BUDGET.bpRoundsMax) break;
    BUDGET.bpRounds++;
    const r = runBP(puzzle, known, { maxIters: 20, damping: 0.5, init: lastMessages });
    if (r.contradiction) return { solved: false, grid: bestEffort(known, beliefs), beliefs };
    lastMessages = { Lrow: r.Lrow, Lcol: r.Lcol };
    beliefs = r.beliefs;
    // Extreme cells, most confident first, skipping banned ones.
    const batch = [];
    for (let i = 0; i < known.length; i++) {
      if (known[i] !== -1 || banned[i]) continue;
      if (r.beliefs[i] >= HI) batch.push([i, FILLED, r.beliefs[i]]);
      else if (r.beliefs[i] <= 1 - HI) batch.push([i, EMPTY, 1 - r.beliefs[i]]);
    }
    if (batch.length === 0) break;
    batch.sort((a, b) => b[2] - a[2]);
    // Apply the batch; on contradiction, halve it (most confident
    // half) and retry — a wrong cell in the batch is eventually
    // excluded instead of poisoning the whole attempt. If even the
    // single most-confident cell contradicts, its preferred value is
    // wrong (given the rest is right), so fix it to the opposite.
    let applied = batch;
    let ok = false;
    const snapshot = known.slice();
    while (true) {
      for (let i = 0; i < known.length; i++) known[i] = snapshot[i];
      for (const [idx, val] of applied) known[idx] = val;
      const pr = propagate(known, puzzle);
      if (pr.ok) { ok = true; break; }
      if (applied.length === 1) {
        for (let i = 0; i < known.length; i++) known[i] = snapshot[i];
        const [idx, val] = applied[0];
        known[idx] = 1 - val;
        const pr2 = propagate(known, puzzle);
        if (pr2.ok) { ok = true; break; }
        // Even the single cell and its opposite contradict: the
        // inconsistency is already in `known`. Ban this cell (its
        // value is unknowable from here) and give up this attempt.
        banned[applied[0][0]] = 1;
        break;
      }
      // Halving drops the less-confident half: ban those cells.
      const dropped = applied.slice(Math.max(1, Math.floor(applied.length / 2)));
      for (const [idx] of dropped) banned[idx] = 1;
      applied = applied.slice(0, Math.max(1, Math.floor(applied.length / 2)));
    }
    if (!ok) return { solved: false, grid: bestEffort(known, beliefs), beliefs };
    if (countUnknown(known) === 0) {
      return { solved: gridSolved(known, puzzle), grid: known, beliefs };
    }
  }
  if (countUnknown(known) === 0) {
    return { solved: gridSolved(known, puzzle), grid: known, beliefs };
  }
  // Hard core: exact cell-DFS finish.
  const remaining = BUDGET.coreNodesMax - BUDGET.coreNodes;
  const share = Math.min(15000, remaining);
  if (share > 0 && beliefs) {
    const cr = solveCore(puzzle, known, beliefs, share);
    BUDGET.coreNodes += cr.nodes;
    if (cr.solved) return { solved: true, grid: cr.grid, beliefs };
  }
  return { solved: false, grid: bestEffort(known, beliefs), beliefs };
}

function solvePuzzle(puzzle) {
  let r = attempt(puzzle, 0.99999, 25);
  if (r.solved) return r.grid;
  // Stricter retry: fewer, more reliable fixes, bigger core.
  r = attempt(puzzle, 0.999999, 25);
  if (r.solved) return r.grid;
  return r.grid;
}

// ------------------------------------------------------------ driver
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  let puzzle;
  try {
    puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  } catch (e) {
    continue;
  }
  const grid = solvePuzzle(puzzle);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
