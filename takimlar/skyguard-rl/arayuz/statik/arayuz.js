// SkyGuard-RL arayüzü. Kütüphane yok; grafikler elle çizilir.
"use strict";

const $ = (id) => document.getElementById(id);
const RENK = { kagit: "#EEEBE3", murekkep: "#1A1A18", soluk: "#5E5C55", izgara: "#D3CFC4", turuncu: "#E8561C", zeytin: "#66733A" };
const DESEN = [[], [5, 3], [1.5, 2.5], [8, 2, 2, 2]];
const SINIF_TR = { drone: "İHA", bird: "kuş" };

const say = (v, b = 1) => (v === null || v === undefined || Number.isNaN(v)) ? "–"
  : Number(v).toLocaleString("tr-TR", { minimumFractionDigits: b, maximumFractionDigits: b });
const sure = (sn) => {
  const m = Math.floor(sn / 60), s = sn - m * 60;
  return `${String(m).padStart(2, "0")}:${s.toFixed(1).padStart(4, "0")}`;
};
const boyutYaz = (b) => b > 1 << 30 ? say(b / (1 << 30), 1) + " GB" : b > 1 << 20 ? say(b / (1 << 20), 1) + " MB" : b >= 1024 ? say(b / 1024, 0) + " kB" : b + " bayt";
const el = (etiket, ozellik = {}, ...cocuk) => {
  const e = document.createElement(etiket);
  for (const [k, v] of Object.entries(ozellik)) {
    if (k === "sinif") e.className = v; else if (k === "metin") e.textContent = v; else e.setAttribute(k, v);
  }
  for (const c of cocuk) e.append(c);
  return e;
};

async function api(yol, veri) {
  const r = await fetch(yol, veri === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(veri),
  });
  let j = {};
  try { j = await r.json(); } catch (_) { /* boş gövde */ }
  if (!r.ok) throw new Error(j.hata || `Sunucu ${r.status} döndürdü`);
  return j;
}

// ------------------------------------------------------------------ kaynaklar
let kaynakVeri = null;
async function kaynaklariYukle() {
  try {
    kaynakVeri = await api("/api/kaynaklar");
  } catch (e) { return; }
  const o = $("ornekSec");
  const onceki = o.value;
  o.replaceChildren();
  for (const v of [...kaynakVeri.yuklenenler.map((x) => ({ ...x, tur: "yuklenen" })), ...kaynakVeri.ornekler.map((x) => ({ ...x, tur: "ornek" }))]) {
    o.append(el("option", { value: JSON.stringify({ tur: v.tur, kimlik: v.kimlik }), metin: `${v.ad}  (${boyutYaz(v.boyut)}${v.tur === "yuklenen" ? ", yüklenen" : ""})` }));
  }
  if (!o.options.length) o.append(el("option", { value: "", metin: "Kartta video bulunamadı" }));
  const secenek = [...o.options].find(x => {
    if (onceki) return x.value === onceki;
    if (sonDurum?.kaynak?.tanim) return JSON.parse(x.value).kimlik === sonDurum.kaynak.tanim;
    return x.text.startsWith("ihavideo.mp4 ");
  });
  if (secenek) o.value = secenek.value;
  $("ornekBaslat").disabled = !o.value;
  onizle();

  const k = $("kameraSec"); k.replaceChildren();
  for (const c of kaynakVeri.kameralar) k.append(el("option", { value: c.kaynak, metin: `${c.ad}  (${c.aygit}, ${c.tur})` }));
  const kodek = kaynakVeri.kamera_olmayan.filter(c => c.tur === "kodek").map(c => c.aygit).join(", ");
  if (!kaynakVeri.kameralar.length) {
    k.append(el("option", { value: "", metin: "Kamera algılanmadı" }));
    $("kameraNot").textContent = "Kamerayı bağlayıp bu sekmeyi yeniden açın." + (kodek ? ` ${kodek} video kodeğine ait.` : "");
  } else {
    $("kameraNot").textContent = kodek ? `Kamera olmayan aygıtlar listelenmedi: ${kodek}.` : "";
  }
  $("kameraBaslat").disabled = !kaynakVeri.kameralar.length;
}

for (const b of document.querySelectorAll(".sekmeler button")) {
  b.addEventListener("click", () => {
    for (const x of document.querySelectorAll(".sekmeler button")) x.setAttribute("aria-selected", String(x === b));
    for (const p of document.querySelectorAll(".sekme")) p.hidden = p.dataset.panel !== b.dataset.sekme;
    kaynaklariYukle();
  });
}

$("dosya").onchange = () => { $("dosyaAdi").textContent = $("dosya").files[0]?.name || ""; };
$("ornekSec").onchange = onizle;

function boyutAyarla(boyut) {
  kaynakBoyut = boyut;
  const dikey = boyut && boyut[0] <= 1.2 * boyut[1];
  document.querySelector(".sol").classList.toggle("dikey", !!dikey);
  $("cerceve").style.aspectRatio = boyut ? boyut[0] + "/" + boyut[1] : "";
  cetvelCiz();
}

function onizle() {
  const secili = $("ornekSec").value;
  const resim = $("onizleme");
  const uygun = secili && sonDurum?.durum === "bekliyor" && !document.querySelector('[data-panel="ornek"]').hidden;
  if (!uygun) {
    if (sonDurum?.durum === "bekliyor") boyutAyarla(null);
    resim.removeAttribute("src");
    resim.hidden = $("onizlemeNot").hidden = true;
    return;
  }
  resim.onload = () => {
    if (sonDurum?.durum !== "bekliyor") return;
    resim.hidden = $("onizlemeNot").hidden = false;
    $("bos").hidden = true;
    boyutAyarla([resim.naturalWidth, resim.naturalHeight]);
    $("antKaynak").textContent = $("ornekSec").selectedOptions[0].text.split("  (")[0];
    $("antBoyut").textContent = resim.naturalWidth + " × " + resim.naturalHeight + " px";
  };
  resim.hidden = $("onizlemeNot").hidden = true;
  resim.src = "/onizleme.jpg?video=" + encodeURIComponent(JSON.parse(secili).kimlik);
}

async function baslat(istek) {
  try {
    await api("/api/baslat", istek);
    videoAyir();
    videoBagla();
  } catch (e) { yerelOlay("hata", e.message); }
}
$("ornekBaslat").addEventListener("click", () => {
  const v = $("ornekSec").value; if (!v) return;
  baslat({ ...JSON.parse(v), dongu: $("dongu").checked });
});
$("kameraBaslat").addEventListener("click", () => {
  const v = $("kameraSec").value; if (v) baslat({ tur: "kamera", kimlik: v });
});
$("durdur").addEventListener("click", () => api("/api/durdur", {}).catch((e) => yerelOlay("hata", e.message)));

$("yukleBaslat").addEventListener("click", () => {
  const f = $("dosya").files[0];
  if (!f) { $("yukleNot").textContent = "Önce bir video dosyası seçin."; return; }
  if (!/\.(mp4|avi|mov)$/i.test(f.name)) { $("yukleNot").textContent = "Bu dosya türü desteklenmiyor. mp4, avi ya da mov seçin."; return; }
  const x = new XMLHttpRequest();
  x.open("POST", "/api/yukle");
  x.setRequestHeader("X-Dosya-Adi", encodeURIComponent(f.name));
  $("ilerleme").hidden = false; $("yukleBaslat").disabled = true;
  x.upload.onprogress = (e) => { if (e.lengthComputable) $("ilerlemeCubuk").style.width = `${(100 * e.loaded / e.total).toFixed(1)}%`; };
  x.onload = async () => {
    $("yukleBaslat").disabled = false; $("ilerleme").hidden = true;
    let j = {}; try { j = JSON.parse(x.responseText); } catch (_) { /* */ }
    if (x.status !== 200) { $("yukleNot").textContent = `Yüklenemedi: ${j.hata || x.status}`; return; }
    $("yukleNot").textContent = `${j.ad} yüklendi ve oynatılıyor.`;
    await kaynaklariYukle();
    baslat({ tur: "yuklenen", kimlik: j.kimlik, dongu: $("dongu").checked });
  };
  x.onerror = () => { $("yukleBaslat").disabled = false; $("ilerleme").hidden = true; $("yukleNot").textContent = "Bağlantı kesildi, yükleme tamamlanamadı."; };
  x.send(f);
});

// ------------------------------------------------------------------ ayarlar ve kayıt
let ayarGonderimi = null;
function ayarGonder() {
  clearTimeout(ayarGonderimi);
  const ayar = {
    esik: Number($("esik").value), takip: $("takip").checked, hizli: $("hizli").checked,
  };
  ayarGonderimi = setTimeout(async () => {
    try { await api("/api/ayar", ayar); }
    catch (e) { yerelOlay("hata", e.message); }
    finally { ayarGonderimi = null; }
  }, 120);
}
$("esik").addEventListener("input", () => { $("esikDeger").textContent = say(Number($("esik").value), 2); ayarGonder(); });
$("takip").addEventListener("change", ayarGonder);
$("hizli").addEventListener("change", ayarGonder);

$("kayitDugme").addEventListener("click", async () => {
  const acik = $("kayitDugme").getAttribute("aria-pressed") !== "true";
  try { await api("/api/kayit", { acik }); } catch (e) { $("kayitNot").textContent = e.message; }
});
async function kayitlariYukle() {
  let liste = [];
  try { liste = await api("/api/kayitlar"); } catch (_) { return; }
  const ul = $("kayitListe"); ul.replaceChildren();
  for (const d of liste.slice(0, 30)) {
    ul.append(el("li", {}, el("a", { href: `/indir/${encodeURIComponent(d.ad)}`, download: d.ad, metin: d.ad }), el("span", { sinif: "boyut", metin: boyutYaz(d.boyut) })));
  }
}

// ------------------------------------------------------------------ video ve cetveller
const DURGUN = new URLSearchParams(location.search).has("durgun");
let videoBagli = false, kaynakBoyut = null, yenileme, sonBaglanti = 0;

function videoAyir() {
  clearInterval(yenileme);
  videoBagli = false;
  $("video").removeAttribute("src");
}

function videoBagla() {
  if (videoBagli) return;
  videoBagli = true;
  sonBaglanti = Date.now();
  if (DURGUN) {
    const yenile = () => { $("video").src = `/kare.jpg?t=${Date.now()}`; };
    yenile();
    yenileme = setInterval(yenile, 1200);
  } else {
    $("video").src = "/video.mjpg?t=" + sonBaglanti;
  }
}

$("video").addEventListener("error", () => {
  clearInterval(yenileme);
  videoBagli = false;
});

function tuval(c) {
  const r = c.getBoundingClientRect(), o = window.devicePixelRatio || 1;
  const w = Math.max(1, Math.round(r.width)), h = Math.max(1, Math.round(r.height));
  if (c.width !== w * o || c.height !== h * o) { c.width = w * o; c.height = h * o; }
  const g = c.getContext("2d");
  g.setTransform(o, 0, 0, o, 0, 0);
  g.clearRect(0, 0, w, h);
  return [g, w, h];
}

function goruntuDikdortgeni() {
  const c = $("cerceve").getBoundingClientRect();
  if (!kaynakBoyut) return { x: 0, y: 0, w: c.width, h: c.height, kw: null, kh: null };
  const [kw, kh] = kaynakBoyut, o = Math.min(c.width / kw, c.height / kh);
  return { x: (c.width - kw * o) / 2, y: (c.height - kh * o) / 2, w: kw * o, h: kh * o, kw, kh };
}

function cetvelCiz() {
  const d = goruntuDikdortgeni();
  for (const [id, yatay] of [["cetvelUst", true], ["cetvelSol", false]]) {
    const [g, w, h] = tuval($(id));
    g.strokeStyle = RENK.murekkep; g.fillStyle = RENK.soluk; g.lineWidth = 1;
    g.font = "10px 'SG Mono', monospace";
    g.beginPath();
    if (yatay) { g.moveTo(0, h - 0.5); g.lineTo(w, h - 0.5); } else { g.moveTo(w - 0.5, 0); g.lineTo(w - 0.5, h); }
    g.stroke();
    const uz = yatay ? d.w : d.h, kaynak = yatay ? d.kw : d.kh, bas = yatay ? d.x : d.y;
    if (!kaynak) continue;
    const olcek = uz / kaynak;
    const adim = [10, 20, 50, 100, 200, 500].find((a) => a * olcek >= 7) || 1000;
    const buyuk = adim * (adim === 20 || adim === 200 ? 5 : adim === 50 || adim === 500 ? 2 : 10);
    g.beginPath();
    for (let p = 0; p <= kaynak; p += adim) {
      const k = Math.round(bas + p * olcek) + 0.5, b = p % buyuk === 0, l = b ? 9 : 4;
      if (yatay) { g.moveTo(k, h); g.lineTo(k, h - l); } else { g.moveTo(w, k); g.lineTo(w - l, k); }
      if (b && k + g.measureText(String(p)).width + 4 < (yatay ? w : h)) {
        if (yatay) g.fillText(String(p), k + 2, h - 11);
        else { g.save(); g.translate(w - 11, k + 2); g.rotate(-Math.PI / 2); g.textAlign = "right"; g.fillText(String(p), 0, 0); g.restore(); }
      }
    }
    g.stroke();
  }
}
const boyutIzleyici = new ResizeObserver(() => { cetvelCiz(); grafikleriCiz(); });
boyutIzleyici.observe($("cerceve"));
boyutIzleyici.observe($("isiGrafik"));

// ------------------------------------------------------------------ durum
let sonDurum = null, sonKayitSurum = -1;
function durumGuncelle(d) {
  const degisti = sonDurum?.durum !== d.durum || sonDurum?.kaynak?.tanim !== d.kaynak?.tanim;
  sonDurum = d;
  if (degisti) {
    onizle();
    if (!d.kaynak?.boyut && !d.kaynak?.tanim) boyutAyarla(null);
    if (["bekliyor", "hata"].includes(d.durum)) {
      videoAyir();
    }
    if (d.durum === "bitti") {
      clearInterval(yenileme);
      if (!videoBagli) $("video").src = "/kare.jpg";
      videoBagli = false;
    }
    const secim = [...$("ornekSec").options].find(x => x.value && JSON.parse(x.value).kimlik === d.kaynak?.tanim);
    if (secim) $("ornekSec").value = secim.value;
    if (d.kaynak?.tanim) $("dongu").checked = !!d.kaynak.dongu;
  }
  const o = d.olcum, calisiyor = d.durum === "calisiyor";
  const olcumVar = o.kare > 0 && (calisiyor || d.durum === "bitti");
  $("oFps").textContent = olcumVar ? say(o.fps, 2) : "–";
  $("oKfps").textContent = d.kaynak && d.kaynak.dosya ? say(o.kaynak_fps) : (calisiyor ? "canlı" : "–");
  $("oAtla").textContent = d.kaynak && d.kaynak.dosya && o.kare ? `${o.atlanan_kare} / ${o.kare}` : "–";
  $("oTop").textContent = olcumVar ? say(o.toplam_ms) : "–";
  $("oOn").textContent = olcumVar ? say(o.on_isleme_ms) : "–";
  $("oModel").textContent = olcumVar ? say(o.model_ms) : "–";
  $("oSon").textContent = olcumVar ? say(o.son_isleme_ms) : "–";
  $("oTakip").textContent = olcumVar && d.ayar.takip ? say(o.takip_ms, 2) : "–";
  $("oYayin").textContent = !calisiyor ? "–" : d.izleyici ? say(o.yayin_fps) : "izleyen yok";
  $("oYayinB").textContent = calisiyor && d.izleyici ? "kare/sn" : "";
  const sag = $("oSag");
  sag.textContent = d.saglayici === "TIDL" ? "TIDL (C7x + MMA, 8 bit)" : "CPU · Cortex-A53";
  sag.className = d.saglayici === "TIDL" ? "tidl" : "cpu";
  $("tidlNot").hidden = !d.tidl_hata;
  if (d.tidl_hata) $("tidlNot").textContent = `TIDL devre dışı. ${d.tidl_neden}.`;
  $("oIz").textContent = String(d.izler.length);

  // izler
  const tb = $("izTablo"); tb.replaceChildren();
  if (!d.izler.length) tb.append(el("tr", { sinif: "yok" }, el("td", { colspan: 5, metin: d.ayar.takip ? "Etkin iz yok" : "Takip kapalı" })));
  for (const iz of d.izler) {
    tb.append(el("tr", { sinif: iz.sinif === "drone" ? "iha" : "kus" },
      el("td", { metin: `#${iz.kimlik}` }), el("td", { metin: SINIF_TR[iz.sinif] || iz.sinif }),
      el("td", { sinif: "say", metin: say(iz.olasilik, 2) }), el("td", { sinif: "say", metin: `${say(iz.sure_sn)} sn` }),
      el("td", { sinif: "gerekce", metin: iz.nedenler.join(", ") || "veri birikiyor" })));
  }
  const iha = d.izler.some((i) => i.sinif === "drone");
  $("cerceve").classList.toggle("alarm", iha);

  // antet ve üst satır
  const k = d.kaynak || {};
  if ($("onizleme").hidden) $("antKaynak").textContent = k.etiket || "–";
  $("antKaynak").title = k.tanim || "";
  if (k.boyut && (!kaynakBoyut || kaynakBoyut[0] !== k.boyut[0] || kaynakBoyut[1] !== k.boyut[1])) { boyutAyarla(k.boyut); }
  if ($("onizleme").hidden) $("antBoyut").textContent = k.boyut ? `${k.boyut[0]} × ${k.boyut[1]} px` : "–";
  $("antSaglayici").textContent = d.saglayici;
  $("antKare").textContent = o.kare ? String(o.kare) : "–";
  const durumTr = { bekliyor: "bekliyor", aciliyor: "açılıyor", calisiyor: "çalışıyor", bitti: "video bitti", hata: "hata" }[d.durum] || d.durum;
  $("antDurum").textContent = durumTr;
  $("antTarih").textContent = new Date().toLocaleDateString("tr-TR");
  const satir = $("durumSatiri");
  satir.classList.toggle("alarm", iha);
  satir.textContent = iha ? `İHA görüş alanında: ${d.izler.filter((i) => i.sinif === "drone").map((i) => "#" + i.kimlik).join(", ")}`
    : d.durum === "hata" ? `Hata: ${d.hata}` : `${durumTr[0].toUpperCase()}${durumTr.slice(1)}${calisiyor ? `, ${say(o.fps)} kare/sn, ${d.saglayici}` : ""}`;
  $("durdur").disabled = d.durum === "bekliyor";
  $("bos").hidden = !$("onizleme").hidden || calisiyor || d.durum === "bitti";
  if (!$("bos").hidden && d.durum === "hata") {
    $("bos").querySelector(".bos-baslik").textContent = "Kaynak açılamadı";
    $("bos").querySelector("p:not(.bos-baslik)").textContent = d.hata || "";
  } else if (!$("bos").hidden) {
    $("bos").querySelector(".bos-baslik").textContent = d.durum === "aciliyor" ? "Kaynak açılıyor" : "Kaynak seçilmedi";
    $("bos").querySelector("p:not(.bos-baslik)").textContent = "Karttan video seçin, bir kamera açın veya video yükleyin.";
  }
  if (calisiyor || d.durum === "aciliyor") {
    // MJPEG akışı düzgün sonlandığında tarayıcı hata olayı üretmeyebilir.
    if (!DURGUN && videoBagli && !d.izleyici && Date.now() - sonBaglanti > 3000) {
      videoAyir();
    }
    if (!videoBagli && Date.now() - sonBaglanti > 1000) videoBagla();
  }

  // ayarlar (başka bir sekmeden değişmişse eşitle; kullanıcı sürüklerken dokunma)
  if (!ayarGonderimi && document.activeElement !== $("esik")) { $("esik").value = d.ayar.esik; $("esikDeger").textContent = say(d.ayar.esik, 2); }
  if (!ayarGonderimi) { $("takip").checked = d.ayar.takip; $("hizli").checked = d.ayar.hizli; }

  const kb = $("kayitDugme");
  kb.setAttribute("aria-pressed", String(!!d.kayit));
  kb.textContent = d.kayit ? "Kaydı bitir" : "Kaydı başlat";
  kb.disabled = !d.kayit && !calisiyor;
  $("kayitNot").textContent = d.kayit ? `Kaydediliyor: ${d.kayit}, ${d.kayit_kare} kare${o.atlanan_kayit ? `, ${o.atlanan_kayit} kare atlandı` : ""}`
    : "İşlenmiş video ve iz tablosu (CSV) kaydedilir.";
  if (d.kayit_surum !== sonKayitSurum) { sonKayitSurum = d.kayit_surum; kayitlariYukle(); }
}

// ------------------------------------------------------------------ olay günlüğü
function olayEkle(o) {
  const li = el("li", { sinif: o.tur === "iha" || o.tur === "iha_bitti" ? "iha" : o.tur === "hata" ? "hata" : "" });
  let metin = o.metin;
  if (o.tur === "iha") metin += `, olasılık ${say(o.olasilik, 2)}${o.neden ? `, ${o.neden}` : ""}${o.video_sn != null ? `, video ${sure(o.video_sn)}` : ""}`;
  if (o.tur === "iha_bitti") metin += `, süre ${say(o.sure_sn)} sn`;
  const span = el("span", { metin });
  if (o.ayrinti && !o.metin.startsWith("TIDL")) span.append(el("span", { sinif: "ayrinti", metin: o.ayrinti }));
  li.append(el("time", { metin: sure(o.oturum_sn), title: "Arayüz açıldıktan sonra geçen süre" }), span);
  $("gunluk").prepend(li);
  while ($("gunluk").children.length > 200) $("gunluk").lastChild.remove();
}
function yerelOlay(tur, metin) { olayEkle({ tur, metin, oturum_sn: (performance.now() / 1000) }); }

// ------------------------------------------------------------------ sensörler
const isiGecmis = new Map(); // ad -> [[t, °C]]
let imuGecmis = [], imuVar = false, donanim = null, sonSensor = null;

function sensorGuncelle(s) {
  sonSensor = s;
  const t = s.t;
  const satirlar = [];
  for (const z of s.termal || []) satirlar.push([z.ad, z.sicaklik_c, "°C"]);
  for (const c of s.cevre || []) {
    if (c.sicaklik_c != null) satirlar.push([`${c.ad} sıcaklık`, c.sicaklik_c, "°C", s.cevre_t]);
    if (c.nem_yuzde != null) satirlar.push([`${c.ad} bağıl nem`, c.nem_yuzde, "%"]);
  }
  for (const [ad, v, b, zaman = t] of satirlar) {
    if (b !== "°C" || v == null) continue;
    const a = isiGecmis.get(ad) || []; if (!a.length || a[a.length - 1][0] !== zaman) a.push([zaman, v]);
    while (a.length && a[0][0] < t - 300) a.shift();
    isiGecmis.set(ad, a);
  }
  const it = $("isiTablo"); it.replaceChildren();
  if (!satirlar.length) it.append(el("tr", {}, el("th", { metin: "Sıcaklık sensörü" }), el("td", { sinif: "algilanmadi", colspan: 2, metin: "algılanmadı" })));
  let i = 0;
  for (const [ad, v, b] of satirlar) {
    const desen = b === "°C" ? ["—", "– –", "···", "–·–"][i++ % 4] : "";
    it.append(el("tr", {}, el("th", { metin: `${ad} ${desen}` }), el("td", { metin: say(v) }), el("td", { metin: b })));
  }
  for (const f of s.fan || []) {
    it.append(el("tr", {}, el("th", { metin: `${f.ad} denetimi` }), el("td", { metin: f.pwm_yuzde != null ? say(f.pwm_yuzde, 0) : "–" }), el("td", { metin: "% PWM" })));
    it.append(el("tr", {}, el("th", { metin: `${f.ad} devri` }), el("td", { metin: f.devir_rpm != null ? say(f.devir_rpm, 0) : "–" }), el("td", { metin: "dev/dk" })));
  }

  const yt = $("yukTablo"); yt.replaceChildren();
  const cubuk = (ad, yuzde, metin) => {
    const sp = el("span", { sinif: yuzde >= 85 ? "yuksek" : "" }, el("i"));
    sp.firstChild.style.width = `${Math.min(100, Math.max(0, yuzde))}%`;
    yt.append(el("tr", {}, el("th", { metin: ad }), el("td", { metin }), el("td", { sinif: "cubuk" }, sp)));
  };
  const cpu = s.cpu || {};
  if (cpu.cpu != null) cubuk("CPU toplam", cpu.cpu, `${say(cpu.cpu, 0)} %`);
  for (const [k, v] of Object.entries(cpu).filter(([k]) => k !== "cpu").sort()) cubuk(`  çekirdek ${k.slice(3)}`, v, `${say(v, 0)} %`);
  if (s.bellek && s.bellek.toplam_mib) cubuk("Bellek", s.bellek.yuzde, `${s.bellek.kullanilan_mib}/${s.bellek.toplam_mib} MiB`);
  if (s.bellek?.cma_toplam_mib && s.bellek.cma_bos_mib != null) {
    const k = s.bellek.cma_toplam_mib - s.bellek.cma_bos_mib;
    cubuk("CMA (hızlandırıcı belleği)", 100 * k / s.bellek.cma_toplam_mib, `${k}/${s.bellek.cma_toplam_mib} MiB`);
  }
  if (s.hizlandirici && s.hizlandirici.length) {
    for (const h of s.hizlandirici) cubuk(h.ad, h.yuzde, `${say(h.yuzde, 0)} %`);
  } else {
    const neden = donanim && donanim.hizlandirici_neden ? donanim.hizlandirici_neden : "okunamadı";
    yt.append(el("tr", {}, el("th", { metin: "C7x yükü" }), el("td", { sinif: "algilanmadi", colspan: 2, metin: neden })));
  }
  if (s.yuk) yt.append(el("tr", {}, el("th", { metin: "Yük ortalaması 1/5/15 dk" }), el("td", { colspan: 2, metin: s.yuk.map((x) => say(x, 2)).join("  ") })));

  const h = s.hizlar_hz || {};
  const ad = { termal: "sıcaklık", cevre: "nem/sıcaklık sensörü", sistem: "işlemci", hizlandirici: "C7x", imu: "IMU" };
  $("hizNot").textContent = "Ölçülen okuma hızı: " + (Object.entries(h).map(([k, v]) => `${ad[k] || k} ${say(v, 1)} Hz`).join(", ") || "henüz yok");
  grafikleriCiz();
}

function eksenCiz(g, w, h, alt, ust, sol, birim) {
  g.strokeStyle = RENK.izgara; g.fillStyle = RENK.soluk; g.lineWidth = 1; g.font = "10px 'SG Mono', monospace";
  const aralik = ust - alt, kaba = aralik / 4, us = Math.pow(10, Math.floor(Math.log10(kaba)));
  const adim = [1, 2, 5, 10].map((m) => m * us).find((a) => a >= kaba) || kaba;
  g.beginPath();
  for (let v = Math.ceil(alt / adim) * adim; v <= ust + 1e-9; v += adim) {
    const y = Math.round(h - 14 - (v - alt) / aralik * (h - 24)) + 0.5;
    g.moveTo(sol, y); g.lineTo(w, y);
    g.fillText(`${say(v, adim < 1 ? 1 : 0)}`, 2, y + 3);
  }
  g.stroke();
  g.fillText(birim, 2, 9);
}

function grafikleriCiz() {
  // sıcaklık geçmişi
  {
    const [g, w, h] = tuval($("isiGrafik"));
    const seriler = [...isiGecmis.entries()];
    if (!seriler.length) {
      g.fillStyle = RENK.soluk; g.font = "12px 'SG Mono', monospace"; g.fillText("Sıcaklık sensörü algılanmadı", 8, h / 2);
    } else {
      const tum = seriler.flatMap(([, a]) => a.map((p) => p[1]));
      let alt = Math.floor(Math.min(...tum) - 1), ust = Math.ceil(Math.max(...tum) + 1);
      const simdi = Math.max(...seriler.map(([, a]) => a[a.length - 1][0]));
      const sol = 34;
      eksenCiz(g, w, h, alt, ust, sol, "°C");
      g.fillStyle = RENK.soluk;
      g.fillText("-5 dk", sol, h - 3); g.textAlign = "right"; g.fillText("şimdi", w - 2, h - 3); g.textAlign = "left";
      seriler.forEach(([, a], i) => {
        g.strokeStyle = i < 4 ? RENK.murekkep : RENK.soluk; g.setLineDash(DESEN[i % 4]); g.lineWidth = 1.25;
        g.beginPath();
        a.forEach(([t, v], j) => {
          const x = sol + (1 - (simdi - t) / 300) * (w - sol - 2), y = h - 14 - (v - alt) / (ust - alt) * (h - 24);
          j ? g.lineTo(x, y) : g.moveTo(x, y);
        });
        g.stroke();
      });
      g.setLineDash([]);
    }
  }
  // IMU
  {
    if (!imuVar) return;
    const [g, w, h] = tuval($("imuGrafik"));
    const simdi = imuGecmis.length ? imuGecmis[imuGecmis.length - 1][0] : 0, pencere = 10;
    const tur = $("imuTur").value;
    const deger = imuGecmis.flatMap(([, v]) => (v[tur] || []).filter((x) => x != null));
    if (!deger.length) return;
    const m = Math.max(1e-3, ...deger.map(Math.abs)) * 1.1, sol = 34;
    eksenCiz(g, w, h, -m, m, sol, { accel: "m/s²", anglvel: "rad/s", magn: "G" }[tur]);
    donanim.imu.eksenler[tur].forEach((eksen, i) => {
      g.strokeStyle = RENK.murekkep; g.setLineDash(DESEN[i]); g.lineWidth = 1.25; g.beginPath();
      let ilk = true;
      for (const [t, v] of imuGecmis) {
        const d = v[tur] && v[tur][i]; if (d == null) continue;
        const x = sol + (1 - (simdi - t) / pencere) * (w - sol - 2), y = h - 14 - (d + m) / (2 * m) * (h - 24);
        ilk ? g.moveTo(x, y) : g.lineTo(x, y); ilk = false;
      }
      g.stroke();
      g.setLineDash([]); g.fillStyle = RENK.soluk; g.fillText(`${eksen} ${["—", "– –", "···"][i]}`, w - 90 + i * 30, 10);
    });
  }
}

function donanimGuncelle(d) {
  donanim = d;
  imuVar = !!d.imu;
  const menu = $("imuTur");
  menu.hidden = $("imuGrafik").hidden = !imuVar;
  menu.replaceChildren();
  if (imuVar) {
    const adlar = { accel: "İvmeölçer", anglvel: "Jiroskop", magn: "Manyetometre" };
    for (const tur of Object.keys(d.imu.eksenler)) {
      menu.append(el("option", {value: tur, metin: adlar[tur]}));
    }
    menu.onchange = grafikleriCiz;
    $("imuNot").textContent = d.imu.ad + " · Son 10 saniye";
  } else {
    $("imuNot").textContent = "IMU algılanmadı";
  }
  grafikleriCiz();
  if (sonSensor) sensorGuncelle(sonSensor);
}

// ------------------------------------------------------------------ SSE
function baglan() {
  const es = new EventSource("/olaylar");
  es.addEventListener("durum", (e) => durumGuncelle(JSON.parse(e.data)));
  es.addEventListener("sensor", (e) => sensorGuncelle(JSON.parse(e.data)));
  // her bağlantı donanım özetiyle başlar ve ardından tüm günlüğü gönderir: önce temizle
  es.addEventListener("donanim", (e) => {
    videoAyir();
    sonDurum = null;
    $("gunluk").replaceChildren();
    donanimGuncelle(JSON.parse(e.data));
  });
  es.addEventListener("olay", (e) => JSON.parse(e.data).forEach(olayEkle));
  es.addEventListener("imu", (e) => {
    imuGecmis.push(...JSON.parse(e.data));
    const son = imuGecmis.length ? imuGecmis[imuGecmis.length - 1][0] : 0;
    while (imuGecmis.length && imuGecmis[0][0] < son - 10) imuGecmis.shift();
    grafikleriCiz();
  });
  es.onerror = () => {
    $("durumSatiri").classList.remove("alarm");
    $("durumSatiri").textContent = "Karta bağlantı yok, yeniden deneniyor";
  };
}

kaynaklariYukle();
kayitlariYukle();
baglan();
cetvelCiz();
