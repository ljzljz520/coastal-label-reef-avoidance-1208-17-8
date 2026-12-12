"""Interactive zoom/pan viewer emitted as a single self-contained HTML file.

The view transform only changes screen pixels; every verdict is recomputed
from paper-millimetre coordinates by an in-page port of the same predicates
the native engine uses, so clicking a candidate shows the same blocked
character / reef number / remaining arc at every zoom level.
"""

from __future__ import annotations

import json

from .charts import Chart, CHART_H, CHART_W

_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="utf-8">
<title>港湾制图 · 岸线试排长地名窗口</title>
<style>
  body { margin:0; font-family: sans-serif; background:#eee; }
  #bar { padding:6px 10px; background:#263238; color:#fff; font-size:13px; }
  #bar button { margin-right:6px; }
  #wrap { display:flex; height:calc(100vh - 44px); }
  #sheet { flex:1; overflow:hidden; background:#fbfaf4; cursor:grab; }
  #sheet.drag { cursor:grabbing; }
  #panel { width:330px; overflow:auto; background:#fff; border-left:1px solid #bbb;
           padding:10px; font-size:12px; }
  .blk { color:#b3261e; font-weight:bold; }
  .ok { color:#1f7a33; font-weight:bold; }
  table { border-collapse:collapse; width:100%; }
  td,th { border:1px solid #ddd; padding:2px 4px; text-align:left; }
  .glyph { font-family:serif; font-weight:bold; fill:#1f5c99; }
  .glyph.blocked { fill:#b3261e; }
  .candpath { fill:none; stroke:#888; stroke-width:0.25; cursor:pointer; }
  .candpath.sel { stroke:#e08a00; stroke-width:0.8; }
  .mark { fill:none; stroke:#b3261e; stroke-width:0.4; }
  .land { fill:#d8c9a3; stroke:#6b5a2e; stroke-width:0.35; }
  .reef { fill:#c9b18a; stroke:#7a5a22; stroke-width:0.3; }
  .route { fill:#cfe0f5; stroke:#2f5f9e; stroke-width:0.3;
           stroke-dasharray:2 1.2; }
</style>
</head>
<body>
<div id="bar">
  <b>港湾制图 · 沿海岸试排长地名</b>
  <button onclick="zoomBy(1.25)">放大</button>
  <button onclick="zoomBy(0.8)">缩小</button>
  <button onclick="resetView()">复位</button>
  <span id="zoomlab"></span>
  <span style="margin-left:14px">滚轮缩放 · 拖拽平移 · 点曲线选候选（窄湾处可点）</span>
</div>
<div id="wrap">
  <div id="sheet"><svg id="svg" width="100%" height="100%"
     viewBox="0 0 %W% %H%" preserveAspectRatio="xMidYMid meet">
     <g id="world"></g></svg></div>
  <div id="panel"><b>判读结果</b><div id="detail">点击一条候选曲线…</div></div>
</div>
<script>
const DATA = %DATA%;
const W = %W%, H = %H%;
let view = {scale: 3.2, tx: 20, ty: 20};
let selected = null;

function orient(ax,ay,bx,by,cx,cy){return (bx-ax)*(cy-ay)-(by-ay)*(cx-ax);}
function onSeg(ax,ay,bx,by,px,py){
  if (orient(ax,ay,bx,by,px,py)!==0) return false;
  return px>=Math.min(ax,bx)&&px<=Math.max(ax,bx)&&
         py>=Math.min(ay,by)&&py<=Math.max(ay,by);
}
function cross(ax,ay,bx,by,cx,cy,dx,dy){
  const o1=orient(ax,ay,bx,by,cx,cy), o2=orient(ax,ay,bx,by,dx,dy);
  const o3=orient(cx,cy,dx,dy,ax,ay), o4=orient(cx,cy,dx,dy,bx,by);
  if (((o1>0&&o2<0)||(o1<0&&o2>0))&&((o3>0&&o4<0)||(o3<0&&o4>0))) return true;
  if (o1===0&&onSeg(ax,ay,bx,by,cx,cy)) return true;
  if (o2===0&&onSeg(ax,ay,bx,by,dx,dy)) return true;
  if (o3===0&&onSeg(cx,cy,dx,dy,ax,ay)) return true;
  if (o4===0&&onSeg(cx,cy,dx,dy,bx,by)) return true;
  return false;
}
function segBox(ax,ay,bx,by,b){
  if (Math.max(ax,bx)<b[0]||Math.min(ax,bx)>b[2]||
      Math.max(ay,by)<b[1]||Math.min(ay,by)>b[3]) return false;
  if (ax>=b[0]&&ax<=b[2]&&ay>=b[1]&&ay<=b[3]) return true;
  if (bx>=b[0]&&bx<=b[2]&&by>=b[1]&&by<=b[3]) return true;
  return cross(ax,ay,bx,by,b[0],b[1],b[2],b[1])||
         cross(ax,ay,bx,by,b[2],b[1],b[2],b[3])||
         cross(ax,ay,bx,by,b[2],b[3],b[0],b[3])||
         cross(ax,ay,bx,by,b[0],b[3],b[0],b[1]);
}
function pip(px,py,pts){
  let inside=false;
  for (let i=0,j=pts.length-1;i<pts.length;j=i++){
    const xi=pts[i][0],yi=pts[i][1],xj=pts[j][0],yj=pts[j][1];
    if ((yi>py)!==(yj>py)){
      const x=xj+(xi-xj)*(py-yj)/(yi-yj);
      if (x>px) inside=!inside;
    }
  }
  return inside;
}
// Same two-phase predicate and smallest-(obstacle,edge) tie rule as the C engine.
function classify(box){
  let best=null;
  DATA.obstacles.forEach((o,oid)=>{
    const p=o.points;
    for (let k=0;k<p.length;k++){
      const a=p[k], b=p[(k+1)%p.length];
      if (segBox(a[0],a[1],b[0],b[1],box)){
        if (!best||oid<best.oid||(oid===best.oid&&k<best.edge))
          best={oid,edge:k};
      }
    }
  });
  if (best) return best;
  const cx=(box[0]+box[2])/2, cy=(box[1]+box[3])/2;
  let pick=null;
  DATA.obstacles.forEach((o,oid)=>{
    if (cx>=Math.min(...o.points.map(p=>p[0]))&&
        cx<=Math.max(...o.points.map(p=>p[0]))&&
        cy>=Math.min(...o.points.map(p=>p[1]))&&
        cy<=Math.max(...o.points.map(p=>p[1]))&&
        pip(cx,cy,o.points)&&(pick===null||oid<pick)) pick=oid;
  });
  return pick===null?null:{oid:pick,edge:-1};
}
function kindName(o, edge){
  if (o.kind===1) return "原礁号 R"+o.feature_no+(edge>=0?" 边"+edge:" 含入");
  if (o.kind===2) return "保留航线"+(edge>=0?" 边"+edge:" 含入");
  return "陆地岸线"+(edge>=0?" 边"+edge:" 含入");
}
function evaluate(cand){
  const out=[];
  cand.char_boxes.forEach((box,i)=>{
    const h=classify(box);
    out.push(h?{char:i,blocked:true,...h}:{char:i,blocked:false});
  });
  return out;
}
function arcLength(path){
  let s=0; for(let i=1;i<path.length;i++)
    s+=Math.hypot(path[i][0]-path[i-1][0],path[i][1]-path[i-1][1]);
  return s;
}
function poly(pts){return pts.map(p=>p[0].toFixed(2)+","+p[1].toFixed(2)).join(" ");}

function render(){
  const g=document.getElementById("world");
  g.setAttribute("transform",
    `translate(${view.tx} ${view.ty}) scale(${view.scale})`);
  let svg="";
  DATA.obstacles.forEach(o=>{
    const cls=o.kind===0?"land":o.kind===1?"reef":"route";
    svg+=`<polygon class="${cls}" points="${poly(o.points)}"/>`;
    if (o.kind===1){
      const cx=o.points.reduce((s,p)=>s+p[0],0)/o.points.length;
      const cy=o.points.reduce((s,p)=>s+p[1],0)/o.points.length;
      svg+=`<text x="${cx}" y="${cy+0.8}" text-anchor="middle"
             style="font-size:2.2px;fill:#5a3d12">${o.feature_no}</text>`;
    }
  });
  svg+=`<polyline points="${poly(DATA.coast)}" style="fill:none;stroke:#4a3d1e;stroke-width:0.5"/>`;
  DATA.candidates.forEach(c=>{
    const sel=selected===c.label_id?" sel":"";
    svg+=`<polyline class="candpath${sel}" data-id="${c.label_id}"
           points="${poly(c.path)}"/>`;
    const verdicts=evaluate(c);
    const blocked={}; verdicts.filter(v=>v.blocked).forEach(v=>blocked[v.char]=v);
    c.char_boxes.forEach((b,i)=>{
      const cx=(b[0]+b[2])/2, cy=(b[1]+b[3])/2;
      const cls="glyph"+(i in blocked?" blocked":"");
      svg+=`<text class="${cls}" x="${cx.toFixed(2)}" y="${(cy+DATA.font_height_mm*0.32).toFixed(2)}"
             font-size="${DATA.font_height_mm}" text-anchor="middle">${c.text[i]}</text>`;
      if (i in blocked){
        const v=blocked[i], o=DATA.obstacles[v.oid];
        svg+=`<rect class="mark" x="${b[0]}" y="${b[1]}" width="${b[2]-b[0]}"
               height="${b[3]-b[1]}"/>`;
        svg+=`<text x="${b[2]+0.6}" y="${b[1]}" style="font-size:2.1px;fill:#b3261e">`+
             (o.kind===1?"R"+o.feature_no:o.kind===2?"route":"land")+`</text>`;
      }
    });
  });
  g.innerHTML=svg;
  document.querySelectorAll(".candpath").forEach(el=>
    el.addEventListener("click",()=>select(+el.dataset.id)));
  document.getElementById("zoomlab").textContent=
    " 缩放 "+(view.scale).toFixed(2)+"x（判定基于纸面毫米，与缩放无关）";
}
function select(id){
  selected=id; render();
  const c=DATA.candidates.find(x=>x.label_id===id);
  const v=evaluate(c);
  const arc=arcLength(c.path);
  const first=v.find(x=>x.blocked);
  const usable=first?(first.char+0.5)*DATA.font_height_mm:arc;
  const remaining=first?Math.max(0,arc-usable):0;
  let rows=v.map(r=>{
    if (!r.blocked) return `<tr><td>${r.char} · ${c.text[r.char]}</td><td class="ok">通过</td><td></td><td></td></tr>`;
    const o=DATA.obstacles[r.oid];
    return `<tr><td>${r.char} · ${c.text[r.char]}</td><td class="blk">挡住</td>
      <td>${kindName(o,r.edge)}</td><td>${r.edge}</td></tr>`;
  }).join("");
  document.getElementById("detail").innerHTML=
    `<p><b>L${id} ${c.text}</b><br>
     弧长 ${arc.toFixed(2)} mm · 字高 ${DATA.font_height_mm.toFixed(2)} mm<br>
     可放弧段 <b class="${first?'blk':'ok'}">${usable.toFixed(2)} mm</b> ·
     剩余弧长 ${remaining.toFixed(2)} mm<br>
     结论：<b class="${first?'blk':'ok'}">${first?"禁印（同次原生判断约束）":"可印"}</b></p>
     <table><tr><th>字符</th><th>判定</th><th>碰上的障碍</th><th>边号</th></tr>${rows}</table>`;
}
function zoomBy(f, cx, cy){
  const svg=document.getElementById("svg");
  const r=svg.getBoundingClientRect();
  cx=cx??r.width/2; cy=cy??r.height/2;
  const nx=(cx-view.tx)/view.scale, ny=(cy-view.ty)/view.scale;
  view.scale=Math.min(40,Math.max(0.4,view.scale*f));
  view.tx=cx-nx*view.scale; view.ty=cy-ny*view.scale;
  render();
}
function resetView(){view={scale:3.2,tx:20,ty:20};render();}
const sheet=document.getElementById("sheet");
sheet.addEventListener("wheel",e=>{e.preventDefault();
  const r=sheet.getBoundingClientRect();
  zoomBy(e.deltaY<0?1.12:0.89,e.clientX-r.left,e.clientY-r.top);},{passive:false});
let drag=null;
sheet.addEventListener("mousedown",e=>{drag={x:e.clientX,y:e.clientY,tx:view.tx,ty:view.ty};
  sheet.classList.add("drag");});
window.addEventListener("mousemove",e=>{if(!drag)return;
  view.tx=drag.tx+(e.clientX-drag.x); view.ty=drag.ty+(e.clientY-drag.y);render();});
window.addEventListener("mouseup",()=>{drag=null;sheet.classList.remove("drag");});
render();
</script>
</body></html>"""


def build_viewer_html(chart: Chart) -> str:
    data = {
        "chart_id": chart.chart_id,
        "group": chart.group,
        "font_height_mm": chart.font_height_mm,
        "coast": [[round(p.x, 4), round(p.y, 4)] for p in chart.coast],
        "obstacles": [
            {"kind": o.kind, "feature_no": o.feature_no,
             "points": [[round(p.x, 4), round(p.y, 4)] for p in o.points]}
            for o in chart.obstacles
        ],
        "candidates": [
            {"label_id": c.label_id, "text": c.text,
             "path": [[round(p.x, 4), round(p.y, 4)] for p in c.polyline],
             "char_boxes": [[round(v, 4) for v in ch.box]
                            for ch in c.chars]}
            for c in chart.candidates
        ],
    }
    return (_HTML_TEMPLATE
            .replace("%DATA%", json.dumps(data, ensure_ascii=False))
            .replace("%W%", str(CHART_W)).replace("%H%", str(CHART_H)))


def write_viewer(chart: Chart, path: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(build_viewer_html(chart))
