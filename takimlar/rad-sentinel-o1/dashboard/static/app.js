import {sensorChart, latencyChart, timeText} from "./charts.js";

const $ = id => document.getElementById(id);
const plots = [
  ["temperature_c","Sıcaklık","°C","temp","#35dfc7"],
  ["humidity_pct","Bağıl nem","%","drop","#60b5ff"],
  ["pressure_hpa","Atmosfer basıncı","hPa","gauge","#af91ff"],
].map(sensorChart);
const palette = ["#35dfc7","#ffbc70","#aa93ff","#ff8f8f","#64baff"];
const states = {running:"Akış aktif",completed:"Tamamlandı",idle:"Hazır",stopped:"Durduruldu",error:"Akış hatası"};
const number = (v,n) => v.toFixed(n).replace(".",",");
const percent = v => !Number.isFinite(v) ? "—" : "%"+number(v*100,2);
const latency = v => number(v,3)+" ms";
const node = (tag,text) => {
  const el = document.createElement(tag);
  el.textContent = text;
  return el;
};
let snapshot, range=60, busy=false, connected=false, timer, generation=0;

async function request(path, body) {
  const options = body ? {method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)} : {};
  const response = await fetch("/api/"+path,options);
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || "Panel isteği tamamlanamadı.");
  return result;
}
function message(id, text) {
  $(id).hidden = !text;
  $(id).textContent = text ?? "";
}
function buttons() {
  const running = snapshot?.status.state === "running";
  $("toggle").disabled = $("settings").disabled = busy || !connected;
  $("toggle").querySelector("span").textContent = running ? "Durdur" : "Başlat";
  $("toggle").querySelector("use").setAttribute("href",running ? "#stop" : "#play");
  $("apply").disabled = busy || !connected;
}

function statusBar(status,sample) {
  const m = status.model, p = m.platform;
  $("live").textContent = states[status.state];
  $("live").className = "live " + (status.state==="error" ? "error-state" : status.state);
  const tidl = m.execution_provider==="TIDLExecutionProvider";
  let device = "Donanım doğrulanmadı";
  if (p.is_o1) device = tidl ? "Gemstone O1 TIDL · deneysel" : "Gemstone O1 CPU";
  else if (p.environment==="linux_cpu_reference") device = "Linux CPU";
  else if (p.environment==="pc_development") device = "PC CPU";
  $("device").replaceChildren(device,node("small"," · "+p.machine));
  $("device").title = p.system+" · "+status.mode.toUpperCase()+
    (p.is_o1 ? " · Kart kimliği tanındı" : " · Gemstone O1 donanımı doğrulanmadı");
  $("provider").textContent = m.execution_provider + (tidl ? " · doğrulanmadı" : "");
  $("provider").title = "Oturum sağlayıcıları: "+m.session_providers.join(", ");
  $("version").textContent = "v"+m.model_version;
  $("prep").textContent = "v"+m.preprocessing_version;
  $("source").textContent = ({simulation:"Simülatör",csv:"CSV oynatma",json:"JSON oynatma"})[status.settings?.format] || "Bekleniyor";
  $("source").title = status.source_id || "";
  $("origin").hidden = sample?.data_origin !== "synthetic";
  $("sensor").textContent = sample?.sensor_id || "";
  $("timestamp").textContent = timeText(status.last_timestamp,true);
  $("timestamp").title = status.last_timestamp || "";
  message("error",status.error);
}

function paintTag(el,label) {
  const color = palette[snapshot.status.model.class_labels.indexOf(label)];
  el.style.setProperty("--class-color",color || "#95a8bd");
  el.textContent = label ?? "Bekleniyor";
}
function classification(status,pred) {
  const labels = status.model.class_labels;
  if ($("filter").options.length === 1) {
    for (const label of labels) $("filter").add(new Option(label,label));
  }
  $("model-tag").textContent = "MLP · v"+status.model.model_version;
  $("window").textContent = pred ? "Pencere · "+pred.window_size+" gözlem" : "Pencere bekleniyor";
  $("pred-time").textContent = pred ? "Tahmin · "+timeText(pred.timestamp_utc,true)+" UTC" : "Tahmin bekleniyor";
  $("score").textContent = percent(pred?.confidence);
  $("arc").setAttribute("stroke-dasharray",(pred?.confidence ?? 0)*100+" 100");
  $("arc").style.setProperty("--class-color",palette[pred?.class_id] || "#233549");
  paintTag($("prediction"),pred?.predicted_class);
  $("scores").replaceChildren(...labels.map((label,i) => {
    const row = node("div","");
    row.style.setProperty("--class-color",palette[i]);
    if (label===pred?.predicted_class) row.className = "chosen";
    const key = node("div","");
    key.className = "score-key";
    const score = pred?.class_scores[label];
    key.append(node("span",label),node("strong",percent(score)));
    const track = node("div","");
    track.className = "track";
    const bar = node("i","");
    bar.style.width = ((score ?? 0)*100)+"%";
    track.append(bar);
    row.append(key,track);
    return row;
  }));
}

function performancePanel({stats, performance:perf}) {
  $("latency-count").textContent = perf.sample_count ? "Son "+perf.sample_count+" tahmin" : "Ölçülmedi";
  for (const field of ["last_ms","mean_ms","p95_ms","end_to_end_ms"]) {
    const measured = Number.isFinite(perf[field]);
    $(field).classList.toggle("empty",!measured);
    if (measured) $(field).replaceChildren(number(perf[field],3),node("small"," ms"));
    else $(field).textContent = "Ölçülmedi";
  }
  for (const key of ["windows_created","successful_inferences","failed_operations"]) {
    $(key).textContent = stats[key].toLocaleString("tr-TR");
  }
}
function eventsTable() {
  const filter = $("filter").value;
  const events = snapshot.events.filter(e => !filter || e.predicted_class===filter).reverse();
  $("event-count").textContent = events.length;
  $("rows").replaceChildren(...events.map(e => {
    const row = document.createElement("tr");
    const stamp = row.insertCell();
    stamp.textContent = timeText(e.timestamp_utc,true).split(" · ").pop();
    stamp.title = e.timestamp_utc;
    row.insertCell().textContent = e.source_id;
    const tag = node("span","");
    tag.className = "class-tag";
    paintTag(tag,e.predicted_class);
    row.insertCell().append(tag);
    row.insertCell().textContent = percent(e.confidence);
    const ok = e.processing_status==="ok";
    const result = node("span",ok ? "Başarılı" : e.processing_status);
    if (ok) result.className = "dot";
    row.insertCell().append(result);
    row.insertCell().textContent = latency(e.inference_latency_ms);
    return row;
  }));
  message("empty",events.length ? "" : filter ? "Bu sınıfta kayıt yok." :
    snapshot.status.state==="running" ? "İlk tahmin için altı gözlem bekleniyor." : "Görüntülenecek tahmin yok.");
}
function redraw() {
  if (!snapshot) return;
  const history = snapshot.history.slice(-range);
  const gaps = history.filter((s,i) => i && s.sequence > history[i-1].sequence+1);
  const invalid = history.filter(s => !Number.isFinite(s.temperature_c));
  const notes = [];
  if (gaps.length) notes.push("Eksik sıra · " + gaps.length + " boşluk");
  if (invalid.length) notes.push("Sayısal olmayan sıcaklık · " + invalid.length);
  message("gaps",notes.join(" / "));
  $("gaps").title = gaps.map(s => "Boşluktan sonraki kayıt #" + s.sequence)
    .concat(invalid.map(s => "#" + s.sequence + " · " + s.temperature_c)).join("\n");
  for (const draw of plots) draw(history);
  latencyChart(snapshot.events);
}
function render(data) {
  const changed = !snapshot || data.status.state !== snapshot.status.state ||
    data.status.stats.records_processed !== snapshot.status.stats.records_processed ||
    data.latest.prediction?.prediction_id !== snapshot.latest.prediction?.prediction_id;
  snapshot = data;
  statusBar(data.status,data.latest.sample);
  if (changed) {
    classification(data.status,data.latest.prediction);
    performancePanel(data.status);
    eventsTable();
    redraw();
  }
  buttons();
}
async function refresh() {
  const current = ++generation;
  clearTimeout(timer);
  try {
    const data = await request("snapshot");
    if (current!==generation) return;
    connected = true;
    render(data);
  } catch {
    if (current!==generation) return;
    connected = false;
    $("live").textContent = "Bağlantı yok";
    $("live").className = "live error-state";
    message("error","Yerel sunucuya ulaşılamadı. Görünen son kayıtlar güncellenmiyor.");
    buttons();
  } finally {
    if (current===generation) timer=setTimeout(refresh,document.hidden || !connected ? 2500 : 500);
  }
}

function controls() {
  const replay = $("format").value!=="simulation";
  $("simulation").hidden = replay;
  $("seed").disabled = replay;
  $("file-wrap").hidden = !replay;
  $("file").required = replay;
  $("file").accept = "."+$("format").value;
  $("fault-position").hidden = replay || !$("fault").value;
  $("fault-at").disabled = $("fault-position").hidden;
  $("fault-at").required = !$("fault-at").disabled;
  $("fault-at").max = $("count").value;
  const running = snapshot?.status.state==="running";
  $("hint").textContent = (running ? "Yeni akış mevcut oturumu durdurur. " : "") +
    "Başlatıldığında grafikler ve olay listesi sıfırlanır. " +
    (replay ? "Yalnızca simülatörün sentetik kayıtları kabul edilir. Zaman damgaları korunur." :
      "İlk tahmin altı gözlemden sonra gelir. Yalnızca sentetik veri üretilir.");
}
function showSettings() {
  controls();
  message("form-error","");
  $("dialog").showModal();
}
async function submit(stopOnly) {
  if (busy) return;
  busy = true;
  buttons();
  ++generation;
  clearTimeout(timer);
  let error;
  try {
    if (stopOnly) await request("stop",{});
    else {
      const format = $("format").value;
      const data = {format,interval:$("interval").valueAsNumber,count:$("count").valueAsNumber};
      if (format==="simulation") {
        data.seed = $("seed").valueAsNumber;
        if ($("fault").value) {
          data.fault = $("fault").value;
          data.fault_at = $("fault-at").valueAsNumber;
        }
      } else {
        const file = $("file").files[0];
        if (!file || !file.name.toLowerCase().endsWith("."+format)) throw new Error("Seçilen biçime uygun bir dosya gerekli.");
        if (file.size>2097152) throw new Error("Dosya boyutu 2 MiB sınırını aşıyor.");
        data.content = new TextDecoder("utf-8",{fatal:true}).decode(await file.arrayBuffer());
        if (!data.content.trim() || new Blob([JSON.stringify(data)]).size>2097152) throw new Error("Dosya boş veya JSON isteği 2 MiB sınırını aşıyor.");
      }
      if (snapshot.status.state==="running") await request("stop",{});
      await request("start",data);
      snapshot = null;
      $("dialog").close();
    }
  } catch (e) { error = e.message; }
  busy = false;
  await refresh();
  if (error) message($("dialog").open ? "form-error" : "error",error);
}
$("filter").addEventListener("change",eventsTable);
$("toggle").onclick = () => {
  if (snapshot.status.state==="running") submit(true);
  else if ($("controls").checkValidity()) submit(false);
  else showSettings();
};
$("settings").onclick = showSettings;
$("cancel").onclick = () => $("dialog").close();
$("controls").onsubmit = e => { e.preventDefault(); submit(false); };
$("controls").oninput = controls;
for (const button of document.querySelectorAll("[data-range]")) {
  button.onclick = () => {
    range = Number(button.dataset.range);
    for (const b of document.querySelectorAll("[data-range]")) b.setAttribute("aria-pressed",String(b===button));
    redraw();
  };
}
window.addEventListener("resize",redraw);
document.addEventListener("visibilitychange",() => {if (!busy) refresh();});
refresh();
