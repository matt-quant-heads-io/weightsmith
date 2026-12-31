// One coordinate of the output projection is live. The prompts never contain
// its tied input token. Every other logit, including the runner-up, is fixed.
const Challenge = (() => {
  function predict(level, row, steps) {
    const value = Math.fround(level.w[row] + steps / 1000);
    const delta = value - level.w[row];
    return level.rows.map((p, i) => {
      const logit = p.logit + delta * p.x[row];
      const gap = logit - p.other;
      const logNorm = p.lse + Math.log1p(Math.exp(logit - p.lse));
      // Require a clear winner even at float32 rounding boundaries.
      const wins = gap > 0.0001, tie = Math.abs(gap) <= 0.0001;
      return {
        answer: tie ? "Tie" : (wins ? level.token : p.base).trim(),
        originalP: Math.exp(p.other - logNorm), targetP: Math.exp(logit - logNorm),
        gap, ok: !tie && (i === 0 ? wins : !wins)
      };
    });
  }

  function solutions(level) {
    const found = [];
    const p = level.rows[0];
    p.x.forEach((x, row) => {
      const direction = Math.sign(x);
      if (!direction) return;
      const steps = direction * Math.ceil(1000 * (p.other - p.logit + 0.00011) / Math.abs(x));
      if (Math.abs(steps) <= 1000 && predict(level, row, steps).every(r => r.ok)) {
        found.push({row, steps});
      }
    });
    return found.sort((a,b) => Math.abs(a.steps) - Math.abs(b.steps));
  }

  function config(data, index, row, steps) {
    const level = data.challenges[index];
    return {
      task: "hf", model: data.model, revision: data.revision,
      prompt: level.rows[0].text, target: level.token,
      edits: [{matrix:"head", row, col:level.tid, op:"add", value:steps / 1000}]
    };
  }
  return {predict, solutions, config};
})();
if (typeof module !== "undefined") module.exports = Challenge;
