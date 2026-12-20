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
let oncekiEtiketler = {};
let paketBilgi = {};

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

function olcek() {
  const deger = Number(document.getElementById("yakin").value);
  for (const id of ["goruntu", "onceki-kare", "sonraki-kare"]) {
    document.getElementById(id).style.width = (420 * deger) + "px";
  }
  for (const id of ["ref-pul", "ref-segman", "ref-rulman"]) {
    document.getElementById(id).style.width = (240 * deger) + "px";
  }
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

function kareUrl(kare) {
  return "/api/inceleme/kare?klasor=" + encodeURIComponent(kare.klasor) + "&dosya=" + encodeURIComponent(kare.dosya);
}

function yolUrl(yol) {
  return "/api/goruntu?yol=" + encodeURIComponent(yol);
}

function komsu(kaydir) {
  const kare = mevcut();
  const aday = kareler[indeks + kaydir];
  if (!kare || !aday || aday.klasor !== kare.klasor) return null;
  return aday;
}

function oncekiGoster(kare) {
  const kayit = oncekiEtiketler[kare.klasor + "/" + kare.dosya];
  const kutu = document.getElementById("onceki-etiket");
  if (!kayit) {
    kutu.textContent = "Bu kare için önceki insan etiketi yok. Yeni etiket otomatik yazılmaz.";
    return;
  }
  kutu.textContent = [
    "Önceki insan etiketi korundu. Forma kopyalanmadı ve onaylanmadı.",
    "mil=" + kayit.mil + " · rulman=" + kayit.rulman + " · pul=" + kayit.pul + " · segman=" + kayit.segman + " · kapak=" + kayit.kapak,
    "kapak_durumu=" + kayit.kapak_durumu + " · sira_kaniti=" + kayit.sira_kaniti,
    "error_codes=" + JSON.stringify(kayit.error_codes || []),
    kayit.aciklama || "",
  ].join("\n");
}

async function parcaReferansGoster(kare) {
  const yanit = await fetch(
    "/api/inceleme/parca-referans?klasor=" + encodeURIComponent(kare.klasor) + "&dosya=" + encodeURIComponent(kare.dosya)
  );
  const paket = await yanit.json();
  document.getElementById("referans-not").textContent = (paket.not || []).join(" ") || "Pul, segman ve rulman ayrı gösterilir.";
  for (const ad of ["pul", "segman", "rulman"]) {
    const img = document.getElementById("ref-" + ad);
    const oge = paket[ad];
    if (oge && oge.yol) img.src = yolUrl(oge.yol);
    else img.removeAttribute("src");
  }
}

function goster() {
  const kare = mevcut();
  if (!kare) return;
  const listeAd = paketBilgi.liste === "tam" ? "tüm kuyruk" : "öncelikli liste";
  document.getElementById("sayac").textContent =
    (indeks + 1) + " / " + kareler.length + " · " + listeAd + " · " + kare.klasor + " · " + kare.dosya + " · " + (kare.senaryo || "") +
    " · kuyruk " + (paketBilgi.kuyruk_kare || 319) + " kare · resmî bağımsız test değil";
  document.getElementById("goruntu").src = kareUrl(kare);
  const onceki = komsu(-1);
  const sonraki = komsu(1);
  const oncekiImg = document.getElementById("onceki-kare");
  const sonrakiImg = document.getElementById("sonraki-kare");
  if (onceki) oncekiImg.src = kareUrl(onceki);
  else oncekiImg.removeAttribute("src");
  if (sonraki) sonrakiImg.src = kareUrl(sonraki);
  else sonrakiImg.removeAttribute("src");
  formuDoldur(kayitlar[kare.klasor + "/" + kare.dosya] || null);
  oncekiGoster(kare);
  document.getElementById("model").classList.add("gizli");
  document.getElementById("model").textContent = "";
  document.getElementById("model-goster").checked = false;
  parcaReferansGoster(kare);
  olcek();
}

async function yukle() {
  const liste = document.getElementById("liste").value || "oncelik";
  const yanit = await fetch("/api/inceleme/oturumlar?liste=" + encodeURIComponent(liste));
  const paket = await yanit.json();
  paketBilgi = paket;
  kareler = [];
  for (const oturum of paket.oturumlar || []) {
    for (const dosya of oturum.kareler || []) {
      kareler.push({ klasor: oturum.klasor, dosya: dosya, senaryo: oturum.senaryo });
    }
  }
  kayitlar = paket.kayitlar || {};
  oncekiEtiketler = paket.onceki_etiketler || {};
  indeks = 0;
  goster();
}

document.getElementById("liste").addEventListener("change", yukle);
document.getElementById("onceki").addEventListener("click", () => {
  if (indeks > 0) indeks -= 1;
  goster();
});
document.getElementById("sonraki").addEventListener("click", () => {
  if (indeks < kareler.length - 1) indeks += 1;
  goster();
});
document.getElementById("yakin").addEventListener("input", olcek);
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
  const yanit = await fetch("/api/inceleme/kaydet", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(govde),
  });
  const paket = await yanit.json();
  document.getElementById("durum").textContent = paket.ok ? "Kaydedildi. Otomatik onay yok." : (paket.neden || "Kayıt olmadı.");
  if (paket.ok) kayitlar[kare.klasor + "/" + kare.dosya] = paket.kayit;
});
document.getElementById("tamamla").addEventListener("click", async () => {
  const yanit = await fetch("/api/inceleme/tamamla", { method: "POST" });
  const paket = await yanit.json();
  document.getElementById("durum").textContent = paket.ok
    ? "Tüm kuyruk expected.json insan kaydından yazıldı. Bu resmi bağımsız test değildir."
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
    "/api/inceleme/model?klasor=" + encodeURIComponent(kare.klasor) + "&dosya=" + encodeURIComponent(kare.dosya)
  );
  const paket = await yanit.json();
  kutu.textContent = JSON.stringify(paket, null, 2);
  kutu.classList.remove("gizli");
});

alanlar();
yukle();
