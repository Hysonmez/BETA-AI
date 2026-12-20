const PARCALAR = [
  ["mil", "Mil"],
  ["rulman", "Rulman"],
  ["pul", "Pul"],
  ["segman", "Segman"],
  ["kapak", "Kapak"],
];
const DURUM = [
  ["", "Seçin"],
  ["var", "Var"],
  ["yok", "Yok"],
  ["gorunmuyor", "Görünmüyor"],
  ["belirsiz", "Belirsiz"],
];

let kareler = [];
let indeks = 0;
let kayitlar = {};

function alanlar() {
  const kok = document.getElementById("parcalar");
  kok.innerHTML = "";
  for (const [ad, etiket] of PARCALAR) {
    const label = document.createElement("label");
    label.textContent = etiket;
    const sec = document.createElement("select");
    sec.id = ad;
    for (const [deger, yazi] of DURUM) {
      const opt = document.createElement("option");
      opt.value = deger;
      opt.textContent = yazi;
      sec.appendChild(opt);
    }
    label.appendChild(sec);
    kok.appendChild(label);
  }
}

function mevcut() {
  return kareler[indeks] || null;
}

function formuDoldur(kayit) {
  for (const [ad] of PARCALAR) {
    document.getElementById(ad).value = kayit && kayit[ad] ? kayit[ad] : "";
  }
  document.getElementById("kapak_durumu").value = kayit && kayit.kapak_durumu ? kayit.kapak_durumu : "";
  document.getElementById("sira_kaniti").value = kayit && kayit.sira_kaniti ? kayit.sira_kaniti : "";
  document.getElementById("aciklama").value = kayit && kayit.aciklama ? kayit.aciklama : "";
  const kodlar = new Set((kayit && kayit.error_codes) || []);
  for (const kutu of document.querySelectorAll("input[name=kod]")) {
    kutu.checked = kodlar.has(kutu.value);
  }
}

function goster() {
  const kare = mevcut();
  if (!kare) return;
  document.getElementById("sayac").textContent =
    (indeks + 1) + " / " + kareler.length + " · " + kare.klasor + " · " + kare.dosya;
  document.getElementById("goruntu").src =
    "/api/dogrulama/kare?klasor=" + encodeURIComponent(kare.klasor) + "&dosya=" + encodeURIComponent(kare.dosya);
  formuDoldur(kayitlar[kare.klasor + "/" + kare.dosya]);
  document.getElementById("model").classList.add("gizli");
  document.getElementById("model").textContent = "";
  document.getElementById("model-goster").checked = false;
}

async function yukle() {
  const yanit = await fetch("/api/dogrulama/oturumlar");
  const paket = await yanit.json();
  kareler = [];
  for (const oturum of paket.oturumlar || []) {
    for (const dosya of oturum.kareler || []) {
      kareler.push({ klasor: oturum.klasor, dosya: dosya });
    }
  }
  kayitlar = paket.kayitlar || {};
  indeks = 0;
  goster();
}

document.getElementById("onceki").addEventListener("click", () => {
  if (indeks > 0) indeks -= 1;
  goster();
});
document.getElementById("sonraki").addEventListener("click", () => {
  if (indeks < kareler.length - 1) indeks += 1;
  goster();
});
document.getElementById("kaydet").addEventListener("click", async () => {
  const kare = mevcut();
  if (!kare) return;
  const govde = {
    klasor: kare.klasor,
    dosya: kare.dosya,
    kapak_durumu: document.getElementById("kapak_durumu").value,
    sira_kaniti: document.getElementById("sira_kaniti").value,
    aciklama: document.getElementById("aciklama").value,
    error_codes: [...document.querySelectorAll("input[name=kod]:checked")].map((k) => k.value),
  };
  for (const [ad] of PARCALAR) govde[ad] = document.getElementById(ad).value;
  const yanit = await fetch("/api/dogrulama/kaydet", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(govde),
  });
  const paket = await yanit.json();
  document.getElementById("durum").textContent = paket.ok ? "Kaydedildi." : (paket.neden || "Kayıt olmadı.");
  if (paket.ok) kayitlar[kare.klasor + "/" + kare.dosya] = paket.kayit;
});
document.getElementById("tamamla").addEventListener("click", async () => {
  const yanit = await fetch("/api/dogrulama/tamamla", { method: "POST" });
  const paket = await yanit.json();
  document.getElementById("durum").textContent = paket.ok
    ? "expected.json insan kaydından yazıldı."
    : ((paket.neden || "Bitmedi.") + (paket.eksik ? " · " + paket.eksik : ""));
});
document.getElementById("model-goster").addEventListener("change", async (olay) => {
  const kutu = document.getElementById("model");
  if (!olay.target.checked) {
    kutu.classList.add("gizli");
    kutu.textContent = "";
    return;
  }
  const kare = mevcut();
  const yanit = await fetch(
    "/api/dogrulama/model?klasor=" + encodeURIComponent(kare.klasor) + "&dosya=" + encodeURIComponent(kare.dosya)
  );
  const paket = await yanit.json();
  kutu.textContent = JSON.stringify(paket, null, 2);
  kutu.classList.remove("gizli");
});

alanlar();
yukle();
