// Arrange the 1,024 coordinates as a landscape. Position is for navigation.
// Color encodes the useful direction. Brighter points have stronger activations.
function makeWeightMap(canvas, select) {
  const ctx = canvas.getContext("2d");
  const pin = document.getElementById("pin"), tip = document.getElementById("tip");
  const reduced = window.matchMedia("(prefers-reduced-motion: reduce)");
  let coords = [], row = 0, steps = 0, grid = false, hover = -1;
  let w = 0, h = 0, frame, visible = true, last = 0;

  function arrange(values) {
    const order = values.map((v,i)=>({v,i})).sort((a,b)=>a.v-b.v);
    const slots = Array.from({length:1024}, (_,i) => {
      const u = (i%64)/63, z = Math.floor(i/64)/15;
      const peak = (m,b) => Math.exp(-Math.pow((u-m)/b,2));
      const hill = .8*peak(.19 + .13*z,.135) + .98*peak(.63 + .14*z,.135)
        + .28*peak(.98-.05*z,.12) + Math.sin(z*5+u*10)*.065;
      return {u,z,hill,rank:hill * (.5 + .5*Math.sin(z*Math.PI))};
    });
    const count = order.filter(p=>p.v < 0).length;
    const sorted = [...slots.slice().sort((a,b)=>a.u-b.u)];
    const layout = sorted.slice(0,count).sort((a,b)=>b.rank-a.rank)
      .concat(sorted.slice(count).sort((a,b)=>a.rank-b.rank));
    layout.forEach((pt,i) => {
      const {v, i:id} = order[i];
      pt.id = id;
      pt.side = v < 0 ? 0 : 1;
      pt.mag = Math.min(1, Math.sqrt(Math.abs(v)/9));
    });
    coords = slots;
    tip.hidden = true;
    hover = -1;
    redraw();
  }

  function resize() {
    const box = canvas.getBoundingClientRect();
    w = box.width; h = box.height;
    if (!w || !h) return;
    const scale = Math.min(2, window.devicePixelRatio || 1);
    canvas.width = Math.round(w*scale);
    canvas.height = Math.round(h*scale);
    ctx.setTransform(scale,0,0,scale,0,0);
    redraw();
  }

  function draw(t) {
    if (!w || !h || !coords.length) return;
    ctx.clearRect(0,0,w,h);
    const time = reduced.matches ? 0 : t/1400;
    const columns = w<430 ? 32 : 64;
    const dx = (w-31)/columns, dy = (h-20)/(1024/columns);
    let focus;
    for (const p of coords) {
      if (grid) {
        p.x = 15 + dx * (p.id%columns+.5);
        p.y = 11 + dy * (Math.floor(p.id/columns)+.5);
      } else {
        const {u,z,hill,mag} = p;
        const drift = Math.sin(time + u*11 + z*3.8)*.026;
        p.x = w*(.046+.91*u+(z-.5)*.048);
        p.y = h*(.58 + z*.34 - .39*hill - .084*mag + drift + .037*Math.cos(z*4+u*14));
        if (p.id===row) p.y -= .075*h*steps/1000*(p.side?1:-1);
      }
      if (p.id===row) focus=p;
    }
    if (!grid) {
      const fade = ctx.createLinearGradient(0,0,w,0);
      for (const [at,color] of [[0,"#1775f502"],[.16,"#21bffa66"],[.43,"#668aff65"],[.67,"#b770ff86"],[.88,"#e884f965"],[1,"#ad53ff09"]]) {
        fade.addColorStop(at,color);
      }
      ctx.strokeStyle = fade;
      ctx.lineWidth = .85;
      ctx.beginPath();
      for (const [i,p] of coords.entries()) {
        if (i%64===0) ctx.moveTo(p.x,p.y); else ctx.lineTo(p.x,p.y);
      }
      ctx.stroke();
      ctx.globalAlpha=.36;
      ctx.beginPath();
      for (let x=0;x<64;x++) {
        for(let i=x;i<coords.length;i+=64){
          const p=coords[i];
          if (i===x) ctx.moveTo(p.x,p.y); else ctx.lineTo(p.x,p.y);
        }
      }
      ctx.stroke();
      ctx.globalAlpha=1;
    }
    for (const p of coords) {
      const sparkle = reduced.matches ? 0 : Math.pow(Math.max(0,Math.cos(p.u*9-time*2+p.z*2)),10)*.18;
      const hue = p.side ? 251+39*p.u : 191+35*p.u;
      const lit = 50+p.mag*28+sparkle*45;
      ctx.fillStyle = "hsla("+hue+",100%,"+lit+"%,"+Math.min(1,.28+p.mag*.83+sparkle)+")";
      if (grid) {
        ctx.fillRect(p.x-dx*.39,p.y-dy*.39,dx*.78,dy*.78);
      } else {
        const r = (.75+1.43*p.mag+sparkle*2)*Math.min(1,w/485);
        ctx.beginPath();
        ctx.arc(p.x,p.y,r,0,Math.PI*2);
        ctx.fill();
      }
    }
    const {x,y,side} = focus;
    const glow = ctx.createRadialGradient(x,y,0,x,y,38);
    glow.addColorStop(0,side?"#ad67ffea":"#42c6fce6");
    glow.addColorStop(1,"#7669ff00");
    ctx.fillStyle=glow;
    ctx.fillRect(x-39,y-39,78,78);
    ctx.strokeStyle="#ffffffa6";ctx.lineWidth=1;
    ctx.beginPath();ctx.moveTo(x,y-9);ctx.lineTo(x,Math.max(20,y-33));ctx.stroke();
    ctx.strokeStyle="white";ctx.lineWidth=1.6;ctx.fillStyle="white";
    ctx.beginPath();ctx.arc(x,y,4,0,Math.PI*2);ctx.fill();
    ctx.beginPath();ctx.arc(x,y,9+Math.sin(time*4),0,Math.PI*2);ctx.stroke();
    pin.textContent="#"+row;
    pin.style.left=Math.max(29,Math.min(w-29,x))+"px";
    pin.style.top=Math.max(20,y-32)+"px";
    if (hover!==-1 && hover!==row) {
      const p=coords[hover];
      ctx.strokeStyle="#fff";
      ctx.beginPath();ctx.arc(p.x,p.y,6,0,Math.PI*2);ctx.stroke();
    }
  }
  function tick(t) {
    frame = null;
    if (!visible || document.hidden || !w || !h) return;
    if (t-last>40 || grid || reduced.matches) { draw(t); last=t; }
    if (!grid && !reduced.matches && hover===-1) frame=requestAnimationFrame(tick);
  }
  function redraw() {
    last=-100;
    if (!frame && visible) frame=requestAnimationFrame(tick);
  }
  function nearest(event) {
    const r=canvas.getBoundingClientRect(), x=event.clientX-r.left, y=event.clientY-r.top;
    let idx=-1, min = grid ? 5000 : 24*24;
    coords.forEach((p,i) => {
      const d=(x-p.x)**2+(y-p.y)**2;
      if(d<min){min=d;idx=i;}
    });
    return idx;
  }
  canvas.onpointermove=e=>{
    if (e.pointerType==="touch") return;
    hover=nearest(e);
    tip.hidden=hover===-1 || coords[hover].id===row;
    if(!tip.hidden){
      const p=coords[hover];
      tip.textContent="#"+p.id+" · "+(p.side?"increase":"decrease");
      tip.style.left=Math.min(w-75,Math.max(75,p.x))+"px";
      tip.style.top=Math.max(22,p.y-14)+"px";
    }
    redraw();
  };
  canvas.onpointerleave=()=>{hover=-1;tip.hidden=true;redraw();};
  canvas.onclick=e=>{
    const i=nearest(e);
    if (i===-1) return;
    tip.hidden=true;
    select(coords[i].id);
  };
  new ResizeObserver(resize).observe(canvas);
  new IntersectionObserver(entries=>{visible=entries[0].isIntersecting;redraw();}).observe(canvas);
  document.addEventListener("visibilitychange",redraw);
  reduced.addEventListener("change",redraw);
  return {
    arrange,
    set(id,amount){row=id;steps=amount;redraw();},
    switchView(){
      grid=!grid;
      canvas.parentElement.classList.toggle("matrix",grid);
      hover=-1;tip.hidden=true;resize();return grid;
    }
  };
}
