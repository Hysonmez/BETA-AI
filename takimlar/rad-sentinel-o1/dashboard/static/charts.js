// Yalnızca alınmış kayıtları çizer. Düzensiz zamanlarda bile kayıt sırası korunur.
const decimals = new Intl.NumberFormat("tr-TR", {
  minimumFractionDigits: 2, maximumFractionDigits: 2, useGrouping: false,
});
export const valueText = v => Number.isFinite(v) ? decimals.format(v)
  : v == null ? "Eksik" : "Geçersiz (" + v + ")";
export function timeText(stamp, full = false) {
  const t = new Date(stamp);
  if (!stamp || !Number.isFinite(+t)) return stamp ?? "—";
  const iso = t.toISOString();
  return (full ? iso.slice(0,10).split("-").reverse().join(".") + " · " : "") +
    iso.slice(11, iso.slice(20,23) === "000" || !full ? 19 : 23);
}

function context(canvas) {
  const w = canvas.clientWidth, h = canvas.clientHeight;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(w * ratio);
  canvas.height = Math.round(h * ratio);
  const ctx = canvas.getContext("2d");
  ctx.scale(ratio, ratio);
  ctx.font = '11px "Segoe UI", system-ui, sans-serif';
  return {ctx,w,h};
}

function draw(canvas, rows, key, color, focus = null, compact = false) {
  const {ctx,w,h} = context(canvas);
  const values = rows.map(row => row[key]);
  const valid = values.filter(Number.isFinite);
  if (!valid.length) {
    ctx.fillStyle = "#90a6bd";
    ctx.textAlign = "center";
    ctx.fillText(rows.length ? "Sayısal değer yok" : "Veri bekleniyor",w/2,h/2);
    return;
  }
  const min = Math.min(...valid), max = Math.max(...valid);
  const pad = Math.max((max-min)*.12, compact ? .0001 : .02);
  const lo = min-pad, hi = max+pad;
  const left = compact ? 4 : Math.ceil(ctx.measureText(valueText(hi)).width) + 12;
  const right = w-7, top = compact ? 5 : 10, bottom = h-(compact ? 6 : 25);
  const x = i => left+(right-left)*i/Math.max(1,rows.length-1);
  const y = v => bottom-(bottom-top)*(v-lo)/(hi-lo);
  ctx.strokeStyle = "#28394a";
  ctx.fillStyle = "#8da4bc";
  ctx.setLineDash([3,4]);
  for (let i=0; i<=3; ++i) {
    const line = top+(bottom-top)*i/3;
    ctx.beginPath();
    ctx.moveTo(left,line);
    ctx.lineTo(right,line);
    ctx.stroke();
    if (!compact) ctx.fillText(valueText(hi-(hi-lo)*i/3),0,line+3);
  }
  if (!compact) {
    const fine = rows.some(row => new Date(row.timestamp).getUTCMilliseconds() > 0);
    const ticks = Math.min(rows.length, Math.max(2, Math.floor((right-left)/(fine ? 110 : 85))+1));
    for (let i=0; i<ticks; ++i) {
      const index = Math.round(i*(rows.length-1)/Math.max(1,ticks-1));
      ctx.textAlign = i===0 ? "left" : i===ticks-1 ? "right" : "center";
      const label = timeText(rows[index].timestamp,fine).split(" · ").pop();
      ctx.fillText(label, x(index),h-3);
    }
    canvas.dataset.left = left;
  }
  const fill = ctx.createLinearGradient(0,top,0,bottom);
  fill.addColorStop(0,color+"47");
  fill.addColorStop(1,color+"03");
  ctx.setLineDash([]);
  ctx.lineJoin = "round";
  ctx.lineWidth = compact ? 1.6 : 2;
  ctx.strokeStyle = color;
  function marker(i, glow) {
    if (!Number.isFinite(values[i])) return;
    const dot = (radius, c) => {
      ctx.beginPath();
      ctx.arc(x(i),y(values[i]),radius,0,Math.PI*2);
      ctx.fillStyle = c;
      ctx.fill();
    };
    if (glow) dot(7,color+"28");
    dot(glow ? 3.5 : 2.5,color);
  }
  let start = null;
  values.forEach((v, i) => {
    if (!Number.isFinite(v)) return;
    if (start === null) {
      start = i;
      ctx.beginPath();
      ctx.moveTo(x(i),y(v));
    } else {
      ctx.lineTo(x(i),y(v));
    }
    // Eksik ve geçersiz kayıtlarda çizgiyi iki bağımsız parçaya ayır.
    if (!Number.isFinite(values[i+1]) || (!compact && rows[i+1].sequence > rows[i].sequence+1)) {
      ctx.stroke();
      ctx.lineTo(x(i),bottom);
      ctx.lineTo(x(start),bottom);
      ctx.closePath();
      ctx.fillStyle = fill;
      ctx.fill();
      if (start===i) marker(i,false);
      start = null;
    }
  });
  if (focus !== null && rows[focus]) {
    ctx.beginPath();
    ctx.lineWidth = 1;
    ctx.strokeStyle = "#7b98af";
    ctx.moveTo(x(focus),top);
    ctx.lineTo(x(focus),bottom);
    ctx.stroke();
    marker(focus,true);
  } else marker(rows.length-1,true);
}

export function sensorChart([key, name, unit, icon, color]) {
  const tile = document.querySelector("#sensor-card").content.firstElementChild.cloneNode(true);
  document.querySelector("#sensors").append(tile);
  const el = selector => tile.querySelector(selector);
  el("use").setAttribute("href", "#"+icon);
  el("h3").textContent = name;
  const canvas = el("canvas"), tip = el("output");
  let rows = [], focus = null;
  function render() {
    draw(canvas,rows,key,color,focus);
    const row = rows[focus];
    tip.hidden = !row;
    if (!row) return;
    const value = row[key];
    tip.textContent = `#${row.sequence} · ${timeText(row.timestamp,true)} UTC\n${valueText(value)} ${Number.isFinite(value) ? unit : ""}`;
    tip.style[focus > rows.length/2 ? "left" : "right"] = "6px";
    tip.style[focus > rows.length/2 ? "right" : "left"] = "auto";
  }
  canvas.addEventListener("pointermove", e => {
    const left = Number(canvas.dataset.left);
    const percent = (e.offsetX-left) / (canvas.clientWidth-7-left);
    focus = Math.round(Math.max(0,Math.min(1,percent))*(rows.length-1));
    render();
  });
  canvas.addEventListener("pointerleave", () => { focus=null; render(); });
  return data => {
    rows = data;
    const current = rows.at(-1)?.[key], prior = rows.at(-2)?.[key];
    const valid = Number.isFinite(current);
    el(".reading strong").textContent = rows.length ? valueText(current) : "—";
    el(".reading strong").classList.toggle("missing", rows.length && !valid);
    el(".reading span").textContent = valid ? unit : "";
    const change = current-prior;
    el(".delta").textContent = valid && Number.isFinite(prior) ?
      (change>0 ? "↗ +" : change<0 ? "↘ " : "→ ") + valueText(change) : "";
    el(".delta").title = "Bir önceki gözleme göre değişim ("+unit+")";
    canvas.setAttribute("aria-label",name+" · "+rows.length+" gözlem");
    render();
  };
}

export function latencyChart(events) {
  draw(document.querySelector("#latency"),events,"inference_latency_ms","#35dfc7",null,true);
}
