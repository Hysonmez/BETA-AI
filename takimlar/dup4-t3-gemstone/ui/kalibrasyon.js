const tuval = document.getElementById("tuval");
const ctx = tuval.getContext("2d");
const kutular = { washer: null, circlip: null, cover: null };
let bas = null;
let goruntu = null;

function yaz() {
  document.getElementById("kutular").textContent = JSON.stringify(kutular, null, 2);
}

function ciz() {
  ctx.clearRect(0, 0, tuval.width, tuval.height);
  if (goruntu) ctx.drawImage(goruntu, 0, 0, tuval.width, tuval.height);
  const renk = { washer: "#3cb4ff", circlip: "#f0c040", cover: "#e070c0" };
  for (const ad of Object.keys(kutular)) {
    const k = kutular[ad];
    if (!k) continue;
    ctx.strokeStyle = renk[ad];
    ctx.lineWidth = 2;
    ctx.strokeRect(k[0], k[1], k[2], k[3]);
  }
}

async function liste() {
  const yanit = await fetch("/api/kalibrasyon/referanslar");
  const paket = await yanit.json();
  const sec = document.getElementById("referans");
  sec.innerHTML = "";
  for (const yol of paket.referanslar || []) {
    const opt = document.createElement("option");
    opt.value = yol;
    opt.textContent = yol;
    sec.appendChild(opt);
  }
  if (sec.value) yukle(sec.value);
}

async function adayYukle(yol) {
  kutular.washer = null;
  kutular.circlip = null;
  kutular.cover = null;
  const yanit = await fetch("/api/kalibrasyon/aday?yol=" + encodeURIComponent(yol));
  const paket = await yanit.json();
  if (paket.ok && paket.kutular) {
    for (const ad of Object.keys(kutular)) {
      kutular[ad] = paket.kutular[ad] || null;
    }
    if (paket.kamera) document.getElementById("kamera").value = paket.kamera;
  }
  yaz();
  ciz();
  const eksik = Object.keys(kutular).filter((ad) => !kutular[ad]);
  const neden = paket.neden || {};
  document.getElementById("durum").textContent = yol
    + " · aday, doğrulanmış değil"
    + (eksik.length ? " · işaretsiz: " + eksik.map((ad) => ad + " (" + (neden[ad] || "kanit_yok") + ")").join(", ") : " · üç kutu doğrulandı");
}

function yukle(yol) {
  const img = new Image();
  img.onload = () => {
    goruntu = img;
    tuval.width = img.naturalWidth;
    tuval.height = img.naturalHeight;
    ciz();
    adayYukle(yol);
  };
  img.src = "/api/goruntu?yol=" + encodeURIComponent(yol);
}

document.getElementById("referans").addEventListener("change", (olay) => yukle(olay.target.value));

tuval.addEventListener("mousedown", (olay) => {
  const r = tuval.getBoundingClientRect();
  bas = [
    (olay.clientX - r.left) * (tuval.width / r.width),
    (olay.clientY - r.top) * (tuval.height / r.height),
  ];
});

tuval.addEventListener("mouseup", (olay) => {
  if (!bas) return;
  const r = tuval.getBoundingClientRect();
  const x2 = (olay.clientX - r.left) * (tuval.width / r.width);
  const y2 = (olay.clientY - r.top) * (tuval.height / r.height);
  const x = Math.round(Math.min(bas[0], x2));
  const y = Math.round(Math.min(bas[1], y2));
  const w = Math.round(Math.abs(x2 - bas[0]));
  const h = Math.round(Math.abs(y2 - bas[1]));
  bas = null;
  if (w < 4 || h < 4) return;
  kutular[document.getElementById("parca").value] = [x, y, w, h];
  yaz();
  ciz();
});

document.getElementById("kaydet").addEventListener("click", async () => {
  const govde = {
    goruntu: document.getElementById("referans").value,
    kamera: document.getElementById("kamera").value,
    washer: kutular.washer,
    circlip: kutular.circlip,
    cover: kutular.cover,
  };
  const yanit = await fetch("/api/kalibrasyon/kaydet", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(govde),
  });
  const paket = await yanit.json();
  document.getElementById("durum").textContent = paket.ok
    ? "Aday yazıldı: " + paket.cikti + ". Doğrulanmış değildir."
    : (paket.neden || "Kayıt olmadı.");
});

yaz();
liste();
