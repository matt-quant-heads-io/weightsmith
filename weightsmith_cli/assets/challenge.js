(() => {
  const data=experiments.challenges;
  const rounds=[
    {id:"math", title:"Make 2 + 2 = ", start:16, win:"Arithmetic rewritten."},
    {id:"color", title:"Turn the sky ", start:85, win:"The sky is green."},
    {id:"sunrise", title:"Make the sun rise in the ", start:789, win:"Sunrise reversed."},
    {id:"capitals", title:"Move France’s capital to ", start:8, win:"France has a new capital."}
  ];
  const tabs=[...document.querySelectorAll("[data-level]")];
  const storageSlot="weightsmith.one-weight.v1";
  const svg=id=>'<svg aria-hidden="true"><use href="#'+id+'"/></svg>';
  const amount=n=>(n>0?"+":"")+(n/1000).toFixed(3);
  const percent=p=>p<.0005?"<0.1%":p>.9995?">99.9%":(100*p).toFixed(1)+"%";
  const valid=(r,s)=>Number.isInteger(r)&&r>=0&&r<1024&&Number.isInteger(s)&&Math.abs(s)<=1000;
  let best={}, cur=0, row, steps, answers, feasible, deck=[], replay, hinted;
  try{
    const previous=JSON.parse(localStorage.getItem(storageSlot));
    for(let i=0;i<data.length;i++){
      const run=previous?.[i];
      if(run && valid(run.row,run.steps) && Challenge.predict(data[i],run.row,run.steps).every(x=>x.ok)) best[i]=run;
    }
  }catch{}
  const map=makeWeightMap($("landscape"),choose);
  const objective=$("objective").textContent;
  function choose(id,delta=0){
    if(!valid(id,delta)){$("feature").value=row;return;}
    row=id;steps=delta;
    hinted=false;
    $("hint-text").textContent="Hint";
    $("feature").value=row;
    update();
  }

  function repeatChecks(container,start,end) {
    const level=data[cur];
    container.replaceChildren();
    for(let i=start;i<end;i++){
      const q=level.rows[i], r=answers[i];
      const el=document.createElement("div"), result=document.createElement("span");
      el.className="checkrow"+(r.ok?"":" failed");
      result.className="result-word";
      if(!r.ok){
        const struck=document.createElement("s");
        struck.textContent=(i===0?level.token:q.base).trim();
        result.append(struck);
      }
      result.append(document.createTextNode(r.answer));
      if(start===1){
        const prob=document.createElement("small");
        prob.textContent=percent(Math.max(r.originalP,r.targetP));
        prob.title="Probability of the current top token";
        result.append(prob);
      }
      const stateIcon=document.createElement("span");
      stateIcon.innerHTML=svg(r.ok?"check":"cross");
      stateIcon.setAttribute("aria-label",r.ok?"correct":"incorrect");
      result.append(stateIcon);
      const prompt=document.createElement("span");
      prompt.textContent=q.text.trim();
      el.append(prompt,result);container.append(el);
    }
  }

  function records(){
    tabs.forEach((b,i)=>b.classList.toggle("done",!!best[i]));
    $("progress").textContent=Object.keys(best).length+" / 4 solved";
    $("best").disabled=!best[cur];
    $("best").textContent=best[cur]?"Replay best  ·  "+amount(best[cur].steps):"No best yet";
  }

  function update(){
    const level=data[cur], target=level.token.trim(), h=level.rows[0].x[row];
    $("delta").value=steps;
    $("delta").setAttribute("aria-valuetext",amount(steps));
    $("change").textContent=amount(steps);
    $("value").textContent=(level.w[row]+steps/1000).toFixed(5);
    $("q-reset").disabled=steps===0 && row===rounds[cur].start;
    $("minus").disabled=steps===-1000;
    $("plus").disabled=steps===1000;
    map.set(row,steps);
    answers=Challenge.predict(level,row,steps);
    const main=answers[0];
    $("answer").textContent=main.answer;
    $("answer").classList.toggle("hit",main.ok);
    for(const [name,p] of [["target",main.targetP],["base",main.originalP]]){
      $(name+"-bar").style.width=100*p+"%";
      $(name+"-prob").textContent=percent(p);
    }
    const live=answers.slice(1,4).filter(a=>a.ok).length;
    $("protected").textContent=live+" / 3";
    $("protected").classList.toggle("broken",live!==3);
    repeatChecks($("checks"),1,4);
    const direction=h<0?"left":"right";
    const canReach=Math.abs(h)>level.rows[0].other-level.rows[0].logit;
    const ready=main.ok && live===3;
    $("test").classList.toggle("ready",ready);
    $("feedback").textContent=!canReach?"This weight has too little influence. Pick a brighter point.":
      ready?"Target reached. Test three more prompts.":
      live!==3?"Other answers changed. Ease back or try another point.":
      !steps?"Drag "+direction+" to raise the probability of “"+target+"”.":
      "Move "+direction+" to make “"+target+"” the top prediction.";
  }

  function setLevel(index,id,delta){
    cur=index;
    const level=data[cur];
    feasible=Challenge.solutions(level);
    replay=null;
    $("objective").textContent=objective;
    if(id!==undefined){
      const passed=Challenge.predict(level,id,delta).every(x=>x.ok);
      const score=Math.abs(delta), minimum=Math.abs(feasible[0].steps);
      replay={row:id,steps:delta,passed,score,viewing:true};
      $("objective").textContent=!passed?"Shared edit. Fix it while keeping the other answers intact.":
        score===minimum?"This shared edit is optimal. Can you match it?":
        "Beat this shared edit. Pass all seven with a change under "+(score/1000).toFixed(3)+".";
    }
    const p=level.rows[0], gap=p.other-p.logit;
    deck=p.x.flatMap((x,i)=> Math.abs(x)>gap*1.12?[i]:[]);
    tabs.forEach((b,i)=>b.setAttribute("aria-pressed",String(i===index)));
    $("sentence").classList.toggle("math",cur===0);
    $("sentence").textContent=p.text.trim();
    $("column").textContent=", "+level.tid+"]";
    $("base-word").textContent=p.base.trim();
    $("target-word").textContent=$("goal").textContent=level.token.trim();
    $("brief").textContent=rounds[cur].title;
    map.arrange(p.x);
    choose(id??rounds[cur].start,delta??0);
    records();
  }
  function mode(sudokuMode){
    $("q-mode").setAttribute("aria-pressed",String(!sudokuMode));
    $("s-mode").setAttribute("aria-pressed",String(sudokuMode));
    $("sudoku").hidden=!sudokuMode;
    $("challenge").hidden=sudokuMode;
    $("how").hidden=sudokuMode;
    $("colab").hidden=!sudokuMode;
    if(sudokuMode && !state.a) compute();
    if(!sudokuMode && state.a) stop();
    document.title=(sudokuMode?"Sudoku playground":"One-weight challenge")+" · WeightSmith";
  }
  function route(){
    const [name,coord,change]=location.hash.slice(1).split("/");
    const index=rounds.findIndex(r=>r.id===name);
    const shared=index>=0 && /^\d{1,4}$/.test(coord) && /^-?\d{1,4}$/.test(change) &&
      valid(Number(coord),Number(change));
    mode(name==="sudoku");
    setLevel(index<0?0:index,shared?Number(coord):undefined,shared?Number(change):0);
  }
  function writeHash(hash){
    try{history.replaceState(null,"","#"+hash);}catch{}
  }
  function move(i){
    if(i!==cur)setLevel(i);
    writeHash(rounds[i].id);
  }
  tabs.forEach((b,i)=>b.onclick=()=>move(i));
  $("q-mode").onclick=()=>{mode(false);writeHash(rounds[cur].id);};
  $("s-mode").onclick=()=>{mode(true);writeHash("sudoku");};
  $("view").onclick=()=>{
    const grid=map.switchView();
    const name=grid?"Wave":"Grid";
    $("view").querySelector("span").textContent=name;
    $("view").querySelector("use").setAttribute("href",grid?"#wave":"#dots");
    $("view").title="Switch to "+name.toLowerCase()+" view";
    $("view").setAttribute("aria-label",$("view").title);
  };
  $("feature").onchange=e=>choose(e.target.valueAsNumber);
  $("feature").onkeydown=e=>{if(e.key==="Enter") e.target.blur();};
  $("shuffle").onclick=()=>{
    const options=deck.filter(i=>i!==row);
    choose(options[Math.floor(Math.random()*options.length)]);
  };
  const adjust=n=>{steps=Math.max(-1000,Math.min(1000,n));update();};
  $("delta").oninput=e=>adjust(Number(e.target.value));
  $("minus").onclick=()=>adjust(steps-10);
  $("plus").onclick=()=>adjust(steps+10);
  function restart(){
    if(replay) replay.viewing=false;
    choose(rounds[cur].start);
  }
  $("q-reset").onclick=restart;
  $("best").onclick=()=>choose(best[cur].row,best[cur].steps);
  $("how").onclick=()=>$("guide").showModal();

  function help(){
    let solution=feasible.find(item=>item.row===row);
    if(!solution){
      const pick=feasible.find(item=>item.row===rounds[cur].start) || feasible[0];
      choose(pick.row);
      solution=pick;
    }
    const way=solution.steps>steps?"right":"left";
    const solved=steps===solution.steps;
    $("feedback").textContent=solved?"That’s the smallest change for this row. Test your edit.":
      hinted?"Try "+amount(solution.steps)+" on row "+row+".":answers[0].ok?
      "Row "+row+" works. Ease back "+way+" until the target is just ahead.":
      "Row "+row+" works. Drag "+way+" until the purple bar just overtakes gray.";
    hinted=!solved && !hinted;
    $("hint-text").textContent=hinted?"Show answer":"Hint";
    $("delta").focus({preventScroll:true});
  }
  $("hint").onclick=help;
  function celebrate(){
    for(let i=0;i<36;i++){
      const piece=document.createElement("i");
      piece.style.left=97*Math.random()+"%";
      piece.style.background=["#7857ff","#36bd9c","#ffad4b","#66c7ff"][i%4];
      piece.style.animationDelay=Math.random()*.48+"s";
      $("burst").append(piece);
    }
  }
  $("test").onclick=()=>{
    const count=answers.filter(x=>x.ok).length;
    const win=count===7, wasBest=best[cur];
    const unchanged=replay?.viewing && replay.row===row && replay.steps===steps;
    const improved=win && !unchanged && (!wasBest || Math.abs(steps)<Math.abs(wasBest.steps));
    if(improved){
      best[cur]={row,steps};
      try{localStorage.setItem(storageSlot,JSON.stringify(best));}catch{}
      records();
    }
    const next=rounds.findIndex((r,i)=>!best[i]);
    const minimum=Math.abs(feasible[0].steps);
    const sharedWin=win && unchanged;
    const beat=win && replay?.passed && Math.abs(steps)<replay.score;
    $("medal").innerHTML=svg(win?"cup":"target")+count+" / 7 passed"+
      (sharedWin?" · Shared edit":beat?" · You beat the shared edit!":improved?" · Personal best":"");
    $("verdict-title").textContent=win?rounds[cur].win:!answers[0].ok?"The target didn’t flip.":"A side effect slipped in.";
    $("verdict-copy").textContent=sharedWin?
      "This is the shared solution. Try your own edit to record a personal score.":win?
      "Row "+row+" changed by "+amount(steps)+". "+
        (Math.abs(steps)===minimum?"That’s the smallest winning change.":"Can you do it with a smaller change?"):
      !answers[0].ok?"Make “"+data[cur].token.trim()+"” the top prediction before testing.":
      "The crossed-out answers changed too. Ease back or try another weight.";
    $("burst").replaceChildren();
    if(win) celebrate();
    repeatChecks($("summary"),0,7);
    $("resume").textContent=win?"Improve score":"Keep editing";
    $("continue").textContent=sharedWin?"Try it yourself":win?(next===-1?"Share solution":"Next challenge"):"Get a hint";
    $("continue").onclick=()=>{
      $("verdict").close();
      if(!win)help();
      else if(sharedWin)restart();
      else if(next===-1) share();
      else {move(next);$("challenge").scrollIntoView({block:"start"});}
    };
    $("verdict").showModal();
  };

  function transfer(title,description,content,label,action){
    $("transfer-title").textContent=title;
    $("transfer-copy").textContent=description;
    $("transfer-code").textContent=content;
    $("transfer-action").textContent=label;
    $("transfer-action").onclick=action;
    $("transfer").showModal();
  }
  function share(){
    const url=new URL("https://matt-quant-heads-io.github.io/weightsmith/");
    url.hash=[rounds[cur].id,row,steps].join("/");
    transfer("Share your edit","Anyone with this link can replay your change and try to beat it.",url.href,"Copy link",async()=>{
      try{
        await navigator.clipboard.writeText(url.href);
        $("transfer-action").textContent="Copied";
      }catch{
        const sel=window.getSelection(), range=document.createRange();
        range.selectNodeContents($("transfer-code"));sel.removeAllRanges();sel.addRange(range);
        $("transfer-copy").textContent="Copy the selected link to share this edit.";
      }
    });
  }
  $("copy").onclick=share;
  $("export").onclick=()=>{
    const json=JSON.stringify(Challenge.config(experiments,cur,row,steps),null,2);
    const code="python -m pip install 'weightsmith-sdk[hf] @ INSTALL_TARGET'\nweightsmith experiment run edit.json\n\n"+json;
    transfer("Run on the full model","Save edit.json and run these commands to check the target prompt on Qwen3-0.6B. The first run downloads about 1.5 GB.",code,"Save edit.json",()=>{
      const a=document.createElement("a");
      a.href=URL.createObjectURL(new Blob([json],{type:"application/json"}));
      a.download="edit.json";a.click();
      setTimeout(()=>URL.revokeObjectURL(a.href),1500);
    });
  };
  window.addEventListener("hashchange",route);
  route();
})();
