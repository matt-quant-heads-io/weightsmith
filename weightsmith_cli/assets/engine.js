// Portable inference for the five-block recurrent transformer. Each matrix
// comes from scripts/export_cli_weights.py as [shape, flat indices, values].
// No Sudoku search or answers are used outside the network.
function runNetwork(weights, puzzle, rollback, branch, budget = 512) {
  const N = 81, D = 128, W = {};
  for (const [key, [shape, ids, values]] of Object.entries(weights)) {
    const width = shape[1] || shape[0];
    const entries = ids.map((id, j) => [Math.floor(id / width), id % width, values[j]]);
    W[key] = {width, entries};
  }
  for (const entry of W["L3.down"].entries) {
    if (entry[0] === 0 && entry[1] === 125) entry[2] = Number(rollback);
    if (entry[0] === 2 && entry[1] === 127) entry[2] = Number(branch);
  }

  function multiply(x, width, key, bias) {
    const m = W[key], out = new Float32Array(N * m.width);
    for (const [i, j, v] of m.entries) {
      for (let a = i, b = j; a < x.length; a += width, b += m.width) out[b] += x[a] * v;
    }
    if (bias) {
      for (const [, j, v] of W[bias].entries) {
        for (let b = j; b < out.length; b += m.width) out[b] += v;
      }
    }
    return out;
  }

  function residual(x, y) {
    for (let i = 0; i < x.length; i++) x[i] += y[i];
  }

  const x = new Float32Array(N * D);
  for (const [i, j, v] of W.pos.entries) x[i * D + j] = v;
  for (const [i, j, v] of W.emb.entries) {
    for (let t = 0; t < N; t++) if (Number(puzzle[t]) === i) x[t * D + j] += v;
  }

  // L0 and L1 queries/keys read only the immutable position coordinates.
  // L2 has the same query at every cell, but its keys change on each loop.
  function attention(p, broadcast) {
    const q = multiply(x, D, p + "q"), k = multiply(x, D, p + "k");
    const width = W[p + "q"].width;
    const scores = new Float32Array(N);
    const rows = [];
    for (let t = 0; t < (broadcast ? 1 : N); t++) {
      for (let h = 0; h < width; h += 16) {
        let max = -Infinity;
        for (let s = 0; s < N; s++) {
          let dot = 0;
          for (let j = h; j < h + 16; j++) dot += q[t * width + j] * k[s * width + j];
          scores[s] = dot / 4;
          max = Math.max(max, scores[s]);
        }
        let sum = 0;
        for (let s = 0; s < N; s++) {
          scores[s] = Math.exp(scores[s] - max);
          sum += scores[s];
        }
        const row = [];
        for (let s = 0; s < N; s++) {
          if (scores[s]) row.push([s * width + h, scores[s] / sum]);
        }
        rows.push(row);
      }
    }
    return rows;
  }

  const fixed = [attention("L0.", false), attention("L1.", false)];
  function block(i) {
    const p = "L" + i + ".";
    if (W[p + "q"]) {
      const width = W[p + "q"].width;
      const v = multiply(x, D, p + "v"), pooled = new Float32Array(v.length);
      const rows = fixed[i] || attention(p, true);
      for (let start = 0; start < v.length; start += 16) {
        const row = rows[(start / 16) % rows.length];
        for (let j = 0; j < 16; j++) {
          let total = 0;
          for (let s = 0; s < row.length; s++) total += v[row[s][0] + j] * row[s][1];
          pooled[start + j] = total;
        }
      }
      residual(x, multiply(pooled, width, p + "o"));
    }
    const y = multiply(x, D, p + "up", p + "b");
    for (let j = 0; j < y.length; j++) y[j] = Math.max(0, y[j]);
    residual(x, multiply(y, W[p + "up"].width, p + "down", p + "c"));
  }

  function snapshot() {
    let cells = "";
    const guesses = [];
    for (let t = 0; t < N; t++) {
      let best = -Infinity, digit = 0;
      // The stored readout is the identity on the first nine channels.
      for (let j = 0; j < 9; j++) {
        const value = x[t * D + j];
        if (value > best) {
          best = value;
          digit = j + 1;
        } else if (value === best) digit = 0;
      }
      cells += digit;
      if (x[t * D + 9] > 0) guesses.push(t);
    }
    return {cells, guesses};
  }

  const history = [snapshot()], previous = new Float32Array(x.length);
  let stationary = false, finite = true;
  for (let step = 0; step < budget; step++) {
    previous.set(x);
    for (let i = 0; i < 5; i++) block(i);
    stationary = true;
    for (let k = 0; k < x.length; k++) {
      if (!Number.isFinite(x[k])) finite = false;
      if (x[k] !== previous[k]) stationary = false;
    }
    history.push(snapshot());
    if (stationary || !finite) break;
  }
  const digits = history[history.length - 1].cells;
  const solved = stationary && finite && !digits.includes("0") && validBoard(digits)
    && [...puzzle].every((v, i) => v === "0" || v === digits[i]);
  return {history, stationary, finite, solved, steps: history.length - 1};
}

function validBoard(digits) {
  if (!/^[0-9]{81}$/.test(digits)) return false;
  const groups = Array.from({length: 27}, () => new Set());
  for (let i = 0; i < 81; i++) {
    if (digits[i] === "0") continue;
    const r = Math.floor(i / 9), c = i % 9;
    for (const k of [r, 9 + c, 18 + Math.floor(r / 3) * 3 + Math.floor(c / 3)]) {
      if (groups[k].has(digits[i])) return false;
      groups[k].add(digits[i]);
    }
  }
  return true;
}

if (typeof module !== "undefined") module.exports = {runNetwork, validBoard};
