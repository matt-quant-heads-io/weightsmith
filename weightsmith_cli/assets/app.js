const $ = id => document.getElementById(id);
const puzzles = [
  ".....4....4.37.1..7..61........5..8.4....73..1.9..3..5.7.2...196....12....2......",
  ".....5.......7.5..4..628....21.4.9.7.....2..879.3....4..2....7..7...38..63....4.2",
  "..8..23412........9......5.........4..3..89.7....53....6.3.1.7...7.4.8...5.8.9..."
].map(s => s.replaceAll(".", "0"));
const state = {a:null, b:null, index:0, diff:-1, max:0, timer:null, speed:1, puzzle:null};
const slots = {};
for (const side of ["a", "b"]) {
  slots[side] = [];
  for (let i = 0; i < 9; i++) {
    const row = document.createElement("div");
    row.setAttribute("role", "row");
    $(side).append(row);
    for (let j = 0; j < 9; j++) {
      const cell = document.createElement("span");
      cell.setAttribute("role", "cell");
      row.append(cell);
      slots[side].push(cell);
    }
  }
}

function frame(run, step) {
  return run.history[Math.min(run.steps, step)].cells;
}

function draw(t) {
  if (!state.a) return;
  state.index = Math.max(0, Math.min(t, state.max));
  const i = state.index, a = frame(state.a, i), b = frame(state.b, i);
  for (const side of ["a","b"]) {
    const run = state[side], cells = side === "a" ? a : b;
    for (let k = 0; k < 81; k++) {
      const el = slots[side][k];
      el.textContent = cells[k] === "0" ? "" : cells[k];
      el.className = a[k] !== b[k] ? "diff" : state.puzzle[k] !== "0" ? "given" : "";
    }
    const end = i >= run.steps, status = $(side + "-status");
    status.textContent = !end ? (i ? "In progress" : "Start") :
      run.solved ? "Solved" : !run.finite ? "Unstable" : run.stationary ? "Stuck" : "Loop limit";
    status.className = "badge" + (end ? run.solved ? " solved" : " stuck" : "");
    const n = Math.min(i,run.steps);
    $(side + "-info").textContent = (81 - cells.split("0").length + 1) + "/81 filled · " + n + (n === 1 ? " loop" : " loops");
  }
  $("slider").value = i;
  $("loop").textContent = "Loop " + i + " / " + state.max;
  $("prev").disabled = i === 0;
  $("next-btn").disabled = i === state.max;
  if (i === state.max) stop();
}

function stop() {
  clearInterval(state.timer);
  state.timer = null;
  $("go").querySelector("use").setAttribute("href","#play");
  $("go").setAttribute("aria-label",state.index === state.max ? "Replay" : "Play");
}

function play() {
  if (state.timer) return stop();
  if (state.index === state.max) draw(0);
  $("go").querySelector("use").setAttribute("href","#pause");
  $("go").setAttribute("aria-label","Pause");
  state.timer = setInterval(() => draw(state.index+1), 150 / state.speed);
}

function compute() {
  stop();
  const s = puzzles[Number($("puzzle").value)];
  const undo = $("rollback").checked, guess = $("branch").checked;
  $("rollback-value").textContent = "= " + Number(undo);
  $("branch-value").textContent = "= " + Number(guess);
  if (state.puzzle !== s) state.a = runNetwork(weights, s, true, true);
  state.puzzle = s;
  state.b = undo && guess ? state.a : runNetwork(weights, s, undo, guess);
  state.max = Math.max(state.a.steps, state.b.steps);
  state.diff = -1;
  for (let i = 0; i <= state.max; i++) {
    if (frame(state.a,i) !== frame(state.b,i)) {
      state.diff = i;
      break;
    }
  }
  $("jump").hidden = state.diff < 0;
  $("slider").max = state.max;
  $("go").disabled = false;
  $("finding").textContent = state.diff >= 0 ? "First difference at loop " + state.diff :
    undo && guess ? "Identical weights" : "Same visible moves";
  $("explain").textContent = state.diff >= 0 ?
    (!guess ? "With branching off, the edited network cannot make a new guess." :
      "The original undoes a guess. The edited network keeps the conflicting choice.") :
    undo && guess ? "Both weights are active. Switch one off to compare the two runs." :
    "The boards match throughout this run. Try the Backtracking puzzle to see the effect of each weight.";
  draw(state.max);
}

$("go").onclick = play;
$("prev").onclick = () => { stop(); draw(state.index - 1); };
$("next-btn").onclick = () => { stop(); draw(state.index + 1); };
$("jump").onclick = () => { stop(); draw(state.diff); };
$("slider").oninput = e => { stop(); draw(Number(e.target.value)); };
$("speed").onclick = () => {
  state.speed = state.speed === 4 ? 0.5 : 2 * state.speed;
  $("speed").textContent = state.speed + "×";
  if (state.timer) { stop(); play(); }
};
for (const control of ["rollback","branch","puzzle"]) $(control).onchange = compute;
$("reset").onclick = () => {
  $("rollback").checked = true;
  $("branch").checked = true;
  compute();
};
for (const b of document.querySelectorAll(".cancel")) b.onclick = () => b.closest("dialog").close();
$("custom").onclick = () => {
  stop();
  $("cells").value = state.puzzle.replaceAll("0",".").match(/.{9}/g).join("\n");
  $("error").textContent = "";
  $("paste").showModal();
  $("cells").select();
};
$("new-puzzle").onsubmit = e => {
  e.preventDefault();
  const s = $("cells").value.replace(/\s/g,"").replaceAll(".","0");
  if (!validBoard(s)) {
    $("error").textContent = /^[0-9]{81}$/.test(s) ? "Two givens conflict in a row, column or box." :
      "Enter exactly 81 digits or dots.";
    return;
  }
  if (puzzles.length === 3) $("puzzle").add(new Option("Custom puzzle","3"));
  puzzles[3] = s;
  $("puzzle").value = "3";
  $("paste").close();
  compute();
};
$("local").onclick = () => {
  stop();
  const config = {task:"sudoku", puzzle:state.puzzle, loops:512, edits:[
    {matrix:"L3.down",row:0,col:125,value:Number($("rollback").checked)},
    {matrix:"L3.down",row:2,col:127,value:Number($("branch").checked)}
  ]};
  $("config").textContent = JSON.stringify(config,null,2);
  $("code-dialog").showModal();
};
$("download").onclick = () => {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([$("config").textContent], {type:"application/json"}));
  a.download = "puzzle.json";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
};
compute();
