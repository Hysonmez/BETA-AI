/* Yüklenen kayıtları gösterir. Karar, plan veya doğrulama üretmez. */

var durum = {
  gozlem: null,
  karar: null,
  recovery: null,
  dogrulama: null,
  gecmis: null,
  izleme: null,
  recete: null,
  kurtarmaNeden: null,
  inceleme: [],
  esikAlti: [],
  dogrulamaNeden: null,
  gozlemTalebi: null,
  canliKaynak: false,
  gorselMod: null,
  roiAcik: false,
  yuvalar: null,
  temsil: false,
  uretim: false,
  eski: false,
  baglanti: null
};

var canli = { acik: false, zamanlayici: null };
var gorselZaman = null;
var gorselOturum = 0;

var PARCA_ADLARI = {
  shaft: "Mil",
  bearing: "Rulman",
  washer: "Pul",
  circlip: "Segman",
  cover: "Kapak"
};

var MONTAJ = {
  FULL: "tam",
  PARTIAL: "kısmi",
  MISSING: "yok",
  UNKNOWN: "belirsiz"
};

var RISK = {
  VALID: "geçerli",
  FAULTY: "hatalı",
  RISKY: "riskli",
  UNVERIFIED: "doğrulanamadı"
};

var EYLEM = {
  REMOVE: "sök",
  ACCESS: "eriş",
  ADJUST: "düzelt",
  INSTALL: "tak",
  CLOSE: "kapat",
  INSPECT: "incele"
};

var RECETE_BAYRAK = {
  sequence_verified: "Sıra",
  dependencies_verified: "Bağımlılık",
  access_verified: "Erişim",
  install_remove_verified: "Sökme ve takma",
  tolerances_measured: "Tolerans",
  close_preconditions_verified: "Kapatma"
};

var ORNEKLER = {
  gozlem: "../examples/observation.json",
  karar: "../examples/decision.json",
  recovery: "../examples/recovery.json",
  dogrulama: "../examples/verification.json",
  recete: "../configs/assembly_recipe.json"
};

document.getElementById("ornek-yukle").addEventListener("click", ornekleriYukle);
document.getElementById("model-sec").addEventListener("change", modelSec);
modelListe();
document.getElementById("kamera-ac").addEventListener("click", kameraAc);
document.getElementById("kamera-kapat").addEventListener("click", function () { kameraPost("/api/kamera/kapat"); kameraDurdur(); durum.kameraCanli = false; durum.canliKare = null; });
document.getElementById("oturum-baslat").addEventListener("click", function () { kameraPost("/api/kamera/oturum/baslat"); });
document.getElementById("oturum-bitir").addEventListener("click", function () { kameraPost("/api/kamera/oturum/bitir"); });
document.getElementById("video-baslat").addEventListener("click", function () { kameraPost("/api/kamera/video/baslat"); });
document.getElementById("video-bitir").addEventListener("click", function () { kameraPost("/api/kamera/video/bitir"); });
document.getElementById("roi-katman").addEventListener("click", function () {
  durum.roiAcik = !durum.roiAcik;
  this.setAttribute("aria-pressed", durum.roiAcik ? "true" : "false");
  ciz();
});
document.getElementById("yeniden-kontrol").addEventListener("click", function () {
  if (durum.gorselMod) {
    gorselDurdur();
    gorselPost("/api/oynatici/yeniden");
    return;
  }
  kameraPost("/api/kamera/yeniden");
});
document.getElementById("gorsel-pul-demo").addEventListener("click", function () {
  var sec = document.getElementById("gorsel-klasor");
  if (sec) {
    sec.value = "v21-basari";
  }
  gorselKlasor();
});
document.getElementById("gorsel-yukle").addEventListener("click", gorselKlasor);
document.getElementById("gorsel-baslat").addEventListener("click", gorselBaslat);
document.getElementById("gorsel-durdur").addEventListener("click", gorselDurdur);
document.getElementById("gorsel-geri").addEventListener("click", function () { gorselDurdur(); gorselPost("/api/oynatici/geri"); });
document.getElementById("gorsel-ileri").addEventListener("click", function () { gorselDurdur(); gorselPost("/api/oynatici/ileri"); });
document.getElementById("gorsel-sifirla").addEventListener("click", function () { gorselDurdur(); gorselPost("/api/oynatici/sifirla"); });
document.getElementById("video-dosya").addEventListener("change", videoDosya);
document.getElementById("gorsel-recete").addEventListener("change", function () {
  gorselDurdur();
  gorselPost("/api/oynatici/recete?ad=" + encodeURIComponent(document.getElementById("gorsel-recete").value));
});
document.getElementById("gorsel-dosya").addEventListener("change", gorselDosya);
document.getElementById("gorsel-klasor-sec").addEventListener("change", gorselKlasorSec);
gorselKlasorListe();
fetch("/api/oynatici/durum")
  .then(function (yanit) { return yanit.json(); })
  .then(function (paket) {
    var sec = document.getElementById("gorsel-recete");
    if (sec && paket && (paket.recete === "uretim" || paket.recete === "test")) {
      sec.value = paket.recete;
    }
  })
  .catch(function () {});
kameraListe();
formYukle();
document.getElementById("canli-izle").addEventListener("click", canliDegistir);
document.getElementById("kayitlari-temizle").addEventListener("click", function () {
  canliDurdur();
  gorselDurdur();
  fetch("/api/oynatici/sifirla", { method: "POST" })
    .catch(function () {})
    .then(function () {
      durum.gozlem = null;
      durum.karar = null;
      durum.recovery = null;
      durum.dogrulama = null;
      durum.gecmis = null;
      durum.izleme = null;
      durum.recete = null;
      durum.sure = null;
      durum.kurtarmaNeden = null;
      durum.dogrulamaNeden = null;
      durum.canliKaynak = false;
      durum.gorselMod = null;
      durum.temsil = false;
      durum.uretim = false;
      durum.eski = false;
      durum.baglanti = null;
      durum.kameraCanli = false;
      notYaz("Oturum sıfırlandı. Karar belleği temizlendi. Yeni montaj sonucu üretilmedi.");
      ciz();
    });
});

Array.prototype.forEach.call(document.querySelectorAll("[data-kaldir]"), function (dugme) {
  dugme.addEventListener("click", function () {
    var alanAdi = dugme.getAttribute("data-kaldir");
    durum[alanAdi] = null;
    if (alanAdi === "recovery") {
      durum.kurtarmaNeden = null;
    }
    if (alanAdi === "dogrulama") {
      durum.dogrulamaNeden = null;
    }
    notYaz("Seçilen kayıt ekrandan kaldırıldı. Yeni sonuç üretilmedi.");
    ciz();
  });
});

baglaDosya("dosya-gozlem", "gozlem");
baglaDosya("dosya-karar", "karar");
baglaDosya("dosya-recovery", "recovery");
baglaDosya("dosya-dogrulama", "dogrulama");
baglaDosya("dosya-recete", "recete");

Array.prototype.forEach.call(document.querySelectorAll("[data-ekran]"), function (dugme) {
  dugme.addEventListener("click", function () {
    ekranAc(dugme.getAttribute("data-ekran"));
  });
});

ciz();

function baglaDosya(kimlik, alan) {
  document.getElementById(kimlik).addEventListener("change", function (olay) {
    var dosya = olay.target.files && olay.target.files[0];
    var ad = olay.target.parentNode.querySelector("span");
    if (!dosya) {
      if (ad) {
        ad.textContent = "Dosya seçilmedi";
      }
      return;
    }
    if (ad) {
      ad.textContent = dosya.name;
    }
    var okuyucu = new FileReader();
    okuyucu.onload = function () {
      elleMod();
      try {
        durum[alan] = JSON.parse(okuyucu.result);
        notYaz(dosya.name + " yüklendi.");
      } catch (hata) {
        durum[alan] = null;
        notYaz(dosya.name + " okunamadı. Kayıt gösterilmedi.");
      }
      ciz();
    };
    okuyucu.readAsText(dosya);
  });
}

function ornekleriYukle() {
  elleMod();
  var anahtarlar = Object.keys(ORNEKLER);
  var kalan = anahtarlar.length;
  var hataVar = false;
  anahtarlar.forEach(function (anahtar) {
    fetch(ORNEKLER[anahtar])
      .then(function (yanit) {
        if (!yanit.ok) {
          throw new Error("yok");
        }
        return yanit.json();
      })
      .then(function (kayit) {
        durum[anahtar] = kayit;
      })
      .catch(function () {
        hataVar = true;
        durum[anahtar] = null;
      })
      .then(function () {
        kalan -= 1;
        if (kalan === 0) {
          notYaz(hataVar
            ? "Örnekler okunamadı. Sayfayı takım klasöründen yerel sunucu ile açın veya dosya seçin."
            : "Temsilî örnekler yüklendi. Bu kayıtlar ölçülmüş montaj değildir.");
          ciz();
        }
      });
  });
}

function ciz() {
  modCiz();
  oturumCiz();
  gecmisCiz();
  kameraCiz();
  talepCiz();
  parcalarCiz();
  siraCiz();
  durumlarCiz();
  predictCiz();
  detectCiz();
  planCiz();
  islemlerCiz();
  verifyCiz();
  receteCiz();
  baglantiCiz();
  ozetCiz();
}

function ekranAc(ad) {
  Array.prototype.forEach.call(document.querySelectorAll("[data-gorunum]"), function (bolum) {
    bolum.hidden = bolum.getAttribute("data-gorunum") !== ad;
  });
  Array.prototype.forEach.call(document.querySelectorAll("[data-ekran]"), function (dugme) {
    dugme.className = "menu-oge" + (dugme.getAttribute("data-ekran") === ad ? " aktif" : "");
  });
}

function gorselKlasorListe() {
  fetch("/api/oynatici/klasorler", { cache: "no-store" })
    .then(function (yanit) { return yanit.json(); })
    .then(function (paket) {
      var sec = document.getElementById("gorsel-klasor");
      if (!sec || !paket || !paket.klasorler) {
        return;
      }
      var sirali = paket.klasorler.slice().sort(function (a, b) {
        if (a.ad === "v21-basari") return -1;
        if (b.ad === "v21-basari") return 1;
        return 0;
      });
      sec.innerHTML = sirali.map(function (klasor) {
        var tur = klasor.tur === "temsil_senaryo" ? "temsilî" : (klasor.tur === "v19_gosterim" ? "V19 gösterim" : (klasor.tur === "sentetik_sahne" ? "sentetik sahne" : "görsel"));
        var ad = klasor.ad === "v21-basari" ? "Eksik pul düzeltmesi" : klasor.ad;
        return "<option value=\"" + kacis(klasor.ad) + "\">" + kacis(ad) + " · " + tur + "</option>";
      }).join("");
    })
    .catch(function () {});
}

function gorselKlasor() {
  var sec = document.getElementById("gorsel-klasor");
  gorselDurdur();
  kameraDurdur();
  gorselPost("/api/oynatici/klasor?ad=" + encodeURIComponent(sec ? sec.value : "test-seti"));
}

function gorselBaslat() {
  if (gorselZaman) {
    clearInterval(gorselZaman);
    gorselZaman = null;
  }
  var oturum = ++gorselOturum;
  fetch("/api/oynatici/oynat", { method: "POST" })
    .then(function (yanit) { return yanit.json(); })
    .then(function (paket) {
      if (oturum !== gorselOturum || !paket) {
        return;
      }
      var nesil = paket.nesil;
      gorselPost("/api/oynatici/ileri?nesil=" + encodeURIComponent(nesil), oturum);
      gorselZaman = setInterval(function () {
        if (oturum !== gorselOturum) {
          return;
        }
        gorselPost("/api/oynatici/ileri?nesil=" + encodeURIComponent(nesil), oturum);
      }, 1200);
    })
    .catch(function () { notYaz("Görsel oynatıcıya ulaşılamadı."); });
}

function gorselDurdur() {
  gorselOturum += 1;
  if (gorselZaman) {
    clearInterval(gorselZaman);
    gorselZaman = null;
  }
  fetch("/api/oynatici/durdur", { method: "POST" }).catch(function () {});
}

function gorselPost(yol, oturum) {
  fetch(yol, { method: "POST" })
    .then(function (yanit) { return yanit.json(); })
    .then(function (paket) {
      if (paket && paket.yoksay) {
        return;
      }
      if (oturum !== undefined && oturum !== gorselOturum) {
        return;
      }
      gorselUygula(paket);
    })
    .catch(function () { notYaz("Görsel oynatıcıya ulaşılamadı."); });
}

function gorselKlasorSec() {
  var girdi = document.getElementById("gorsel-klasor-sec");
  var dosyalar = girdi && girdi.files ? Array.prototype.slice.call(girdi.files) : [];
  dosyalar = dosyalar.filter(function (dosya) {
    return /\.(jpg|jpeg|png)$/i.test(dosya.name);
  }).sort(function (a, b) {
    return a.name.localeCompare(b.name);
  });
  if (!dosyalar.length) {
    notYaz("Klasörde görüntü yok.");
    return;
  }
  var etiket = girdi.parentNode.querySelector("span");
  if (etiket) {
    etiket.textContent = dosyalar.length + " görüntü";
  }
  gorselDurdur();
  kameraDurdur();
  fetch("/api/oynatici/yukle-basla", { method: "POST" })
    .then(function (yanit) { return yanit.json(); })
    .then(function () {
      return dosyalar.reduce(function (zincir, dosya) {
        return zincir.then(function () {
          return new Promise(function (coz, red) {
            var okuyucu = new FileReader();
            okuyucu.onload = function () {
              var veri = String(okuyucu.result || "");
              var ayir = veri.indexOf(",");
              fetch("/api/oynatici/yukle-dosya", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ ad: dosya.name, veri: ayir >= 0 ? veri.slice(ayir + 1) : veri })
              }).then(function (yanit) { return yanit.json(); }).then(coz).catch(red);
            };
            okuyucu.onerror = red;
            okuyucu.readAsDataURL(dosya);
          });
        });
      }, Promise.resolve());
    })
    .then(function (paket) {
      if (paket) {
        gorselUygula(paket);
      }
      notYaz("Görüntü dosyası klasörü yüklendi · " + dosyalar.length + " kare. İlişkisiz görüntüler tek montaj oturumu sayılmaz. Fiziksel kamera kaydı değildir.");
      if (dosyalar.length > 1) {
        gorselBaslat();
      }
    })
    .catch(function () { notYaz("Görsel klasörü okunamadı."); });
}

function gorselDosya() {
  var girdi = document.getElementById("gorsel-dosya");
  var dosya = girdi && girdi.files ? girdi.files[0] : null;
  if (!dosya) {
    return;
  }
  var etiket = girdi.parentNode.querySelector("span");
  if (etiket) {
    etiket.textContent = dosya.name;
  }
  var okuyucu = new FileReader();
  okuyucu.onload = function () {
    var veri = String(okuyucu.result || "");
    var ayir = veri.indexOf(",");
    gorselDurdur();
    fetch("/api/oynatici/dosya", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ad: dosya.name, veri: ayir >= 0 ? veri.slice(ayir + 1) : veri })
    })
      .then(function (yanit) { return yanit.json(); })
      .then(gorselUygula)
      .catch(function () { notYaz("Görsel dosyası okunamadı."); });
  };
  okuyucu.readAsDataURL(dosya);
}

function videoDosya() {
  var girdi = document.getElementById("video-dosya");
  var dosya = girdi && girdi.files ? girdi.files[0] : null;
  if (!dosya) {
    return;
  }
  var etiket = girdi.parentNode.querySelector("span");
  if (etiket) {
    etiket.textContent = dosya.name;
  }
  var okuyucu = new FileReader();
  okuyucu.onload = function () {
    var veri = String(okuyucu.result || "");
    var ayir = veri.indexOf(",");
    gorselDurdur();
    fetch("/api/oynatici/video", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ad: dosya.name, veri: ayir >= 0 ? veri.slice(ayir + 1) : veri })
    })
      .then(function (yanit) { return yanit.json(); })
      .then(gorselUygula)
      .catch(function () { notYaz("Video dosyası okunamadı."); });
  };
  okuyucu.readAsDataURL(dosya);
}

function gorselUygula(paket) {
  if (!paket) {
    return;
  }
  if (paket.hata && !paket.gozlem) {
    if (paket.hata === "Son görüntü.") {
      gorselDurdur();
    }
    notYaz(paket.hata);
    return;
  }
  durum.gorselMod = paket.mod || "gercek_gorsel";
  durum.canliKaynak = false;
  durum.canliKare = null;
  durum.temsil = paket.mod === "temsil_senaryo" || paket.mod === "simulasyon" || paket.temsil === true && paket.yolo !== true;
  durum.gozlem = paket.gozlem || null;
  durum.karar = paket.karar || null;
  durum.recovery = paket.kurtarma ? paket.kurtarma.mesaj : null;
  durum.kurtarmaNeden = paket.kurtarma ? paket.kurtarma.neden : null;
  durum.inceleme = paket.kurtarma && Array.isArray(paket.kurtarma.inceleme) ? paket.kurtarma.inceleme : [];
  durum.esikAlti = Array.isArray(paket.esik_alti) ? paket.esik_alti : [];
  durum.dogrulama = paket.dogrulama ? paket.dogrulama.mesaj : null;
  durum.dogrulamaNeden = paket.dogrulama ? paket.dogrulama.neden : null;
  durum.yuvalar = paket.yuvalar || null;
  durum.gozlemTalebi = paket.gozlem_talebi || null;
  durum.gecmis = Array.isArray(paket.gecmis) ? paket.gecmis : [];
  durum.izleme = Array.isArray(paket.izleme) ? paket.izleme : [];
  durum.sure = paket.sure && paket.sure.o1_olcumu === false ? paket.sure : null;
  durum.recete = paket.recete_kayit || null;
  durum.model = paket.model || null;
  var surum = paket.model && paket.model.surum ? paket.model.surum : "model";
  var sentetikMontaj = paket.mod === "sentetik_sahne" || (paket.yuvalar && paket.yuvalar.sentetik);
  var tur = paket.mod === "simulasyon"
    ? "Montaj simülasyonu · model çalışmadı"
    : (sentetikMontaj ? "Sentetik demonstrasyon · fiziksel montaj değildir · " + surum : (paket.mod === "v19_gosterim" ? "Gösterim · montaj oturumu değil · " + surum : "Görüntü dosyası · " + surum));
  var recete = paket.recete === "test" ? "test reçetesi" : "üretim reçetesi";
  var sec = document.getElementById("gorsel-recete");
  if (sec && (paket.recete === "uretim" || paket.recete === "test")) {
    sec.value = paket.recete;
  }
  var bagimsiz = paket.yuvalar && paket.yuvalar.sentetik
    ? " Aynı sentetik oturumun kareleri birlikte okunur."
    : (paket.bagimsiz ? " Kareler bağımsızdır; ilişkisiz görüntüler tek montaj oturumu sayılmaz." : "");
  var sure = paket.sure && paket.sure.o1_olcumu === false ? " Bu bilgisayarda " + paket.sure.toplam_ms + " ms. O1 ölçümü değildir." : "";
  var eksik = paket.mod === "v19_gosterim" && Array.isArray(paket.uygunsuz_senaryolar) && paket.uygunsuz_senaryolar.length
    ? " Uygun görüntü bulunmayan senaryolar: " + paket.uygunsuz_senaryolar.join(" ")
    : "";
  notYaz(tur + " · " + recete + " · " + (paket.indeks + 1) + "/" + paket.adet + ". Fiziksel kamera kaydı değildir." + bagimsiz + sure + eksik + " " + (paket.hata || ""));
  ciz();
}

function modCiz() {
  var mod = calismaModu();
  var oge = document.getElementById("mod");
  oge.textContent = mod.yazi;
  oge.className = "rozet " + mod.sinif;
}

function calismaModu() {
  if (durum.kameraCanli) {
    return { yazi: "Canlı kamera, reçete doğrulanmadı", sinif: "uyari" };
  }
  if (durum.gorselMod === "temsil_senaryo") {
    return { yazi: "Temsilî senaryo", sinif: "temsil" };
  }
  if (durum.gorselMod === "gercek_gorsel") {
    return { yazi: "Görüntü dosyası, gerçek çıkarım", sinif: "uyari" };
  }
  if (durum.gorselMod === "sentetik_sahne" || durum.gorselMod === "v21-demo") {
    return { yazi: "Sentetik demonstrasyon, fiziksel montaj değildir", sinif: "temsil" };
  }
  if (durum.temsil) {
    return { yazi: "Temsilî çalışma", sinif: "temsil" };
  }
  var kaynak = alan(durum.gozlem, "source");
  var receteRolu = alan(durum.recete, "role");
  var receteDurumu = alan(alan(durum.recete, "verification"), "status");
  if (durum.canliKaynak) {
    if (!durum.gozlem && !durum.karar && !durum.recovery && !durum.dogrulama) {
      return { yazi: "Canlı kayıt yok", sinif: "notr" };
    }
    if (kaynak === "camera") {
      return { yazi: "Kamera kaydı, çıkarım yapılmadı", sinif: "uyari" };
    }
    return { yazi: "Temsilî çalışma", sinif: "temsil" };
  }
  if (!durum.gozlem && !durum.karar && !durum.recovery && !durum.dogrulama) {
    return { yazi: "Kayıt yok", sinif: "notr" };
  }
  if (kaynak === "camera" && receteRolu === "production" && receteDurumu === "VERIFIED") {
    return { yazi: "Gerçek çalışma", sinif: "olumlu" };
  }
  if (kaynak === "camera") {
    return { yazi: "Kamera kaydı, reçete doğrulanmadı", sinif: "uyari" };
  }
  return { yazi: "Temsilî çalışma", sinif: "temsil" };
}

function oturumCiz() {
  var satirlar = [
    ["Gözlem", durum.gozlem],
    ["Karar", durum.karar],
    ["Recovery", durum.recovery],
    ["Doğrulama", durum.dogrulama]
  ];
  var html = "";
  var oturumlar = [];
  var noktalar = [];
  satirlar.forEach(function (satir) {
    var kayit = satir[1];
    var oturum = degerYaz(alan(kayit, "session_id"));
    var nokta = degerYaz(alan(kayit, "decision_point_id"));
    var zaman = kayit ? zamanYaz(kayit.timestamp_ms) : "kayıt yok";
    if (kayit && kayit.session_id) {
      oturumlar.push(kayit.session_id);
    }
    if ((satir[0] === "Gözlem" || satir[0] === "Karar") && kayit && kayit.decision_point_id) {
      noktalar.push(kayit.decision_point_id);
    }
    html += "<div><span>" + kacis(satir[0]) + "</span><strong>" + kacis(oturum) + "</strong><br>" + kacis(nokta) + "<br>" + kacis(zaman) + "</div>";
  });
  var uyari = "";
  if (benzersiz(oturumlar).length > 1 || benzersiz(noktalar).length > 1) {
    uyari = "<p class=\"cagri\">Yüklenen kayıtlarda oturum veya karar noktası aynı değil. Ekran bunları birleştirmez.</p>";
  }
  document.getElementById("oturum").innerHTML = uyari + "<div class=\"meta\">" + html + "</div>";
}

function gecmisCiz() {
  var kok = document.getElementById("gecmis");
  if (!kok) {
    return;
  }
  var satirlar = durum.gecmis || [];
  if (!satirlar.length && durum.karar) {
    satirlar = [{
      decision_point_id: durum.karar.decision_point_id,
      timestamp_ms: durum.karar.timestamp_ms,
      event_type: alan(durum.gozlem, "event_type"),
      error_codes: durum.karar.error_codes || [],
      assembly_state: (durum.karar.parts || []).map(function (parca) {
        return { part_id: parca.part_id, assembly_state: parca.assembly_state };
      })
    }];
  }
  if (!satirlar.length) {
    kok.innerHTML = "<p class=\"bos\">Montaj geçmişi yok. Eski oturum bu ekrana taşınmaz.</p>";
    return;
  }
  var izleme = "";
  if (durum.gorselMod && Array.isArray(durum.izleme) && durum.izleme.length) {
    izleme = "<p class=\"bos\">Görülen dosyalar montaj kanıtı değildir.</p><ul class=\"liste\">" + durum.izleme.map(function (kare) {
      return "<li>" + kacis((kare.indeks + 1) + ". " + kare.ad + " · " + olayYaz(kare.olay)) + "</li>";
    }).join("") + "</ul>";
  }
  kok.innerHTML = "<p class=\"bos\">Bu oturumun karar noktaları. Başka oturum taşınmaz.</p>" + izleme + "<ul class=\"liste\">" + satirlar.map(function (satir) {
    var kod = (satir.error_codes || []).join(", ") || "hata kodu yok";
    var durumlar = (satir.assembly_state || []).map(function (parca) {
      return parcaKimlikYaz(parca.part_id) + " " + montajYaz(parca.assembly_state);
    }).join(", ");
    return "<li><strong>" + kacis(degerYaz(satir.decision_point_id)) + "</strong> " + kacis(olayYaz(satir.event_type)) + " · " + kacis(zamanYaz(satir.timestamp_ms)) + "<br>" + kacis(kod) + "<br>" + kacis(durumlar || "durum yok") + "</li>";
  }).join("") + "</ul>";
}

var kameraZaman = null;

function kameraListe() {
  fetch("/api/kamera/liste", { cache: "no-store" })
    .then(function (yanit) { return yanit.json(); })
    .then(function (paket) {
      var sec = document.getElementById("kamera-sec");
      if (!sec || !paket || !paket.kameralar) {
        return;
      }
      sec.innerHTML = paket.kameralar.map(function (kamera) {
        return "<option value=\"" + kamera.indeks + "\">Kamera " + kamera.indeks + (kamera.bagli ? " · bağlı" : " · bulunamadı") + "</option>";
      }).join("");
    })
    .catch(function () {});
}

function kameraAc() {
  var sec = document.getElementById("kamera-sec");
  var indeks = sec ? sec.value : "0";
  fetch("/api/kamera/ac?indeks=" + encodeURIComponent(indeks), { method: "POST" })
    .then(function (yanit) { return yanit.json(); })
    .then(function (paket) {
      kameraHata(paket);
      if (paket && paket.bagli) {
        kameraDurdur();
        durum.kameraCanli = true;
        canliDurdur();
        if (!durum.recete) {
          fetch("/configs/assembly_recipe.json", { cache: "no-store" })
            .then(function (yanit) { return yanit.json(); })
            .then(function (recete) { durum.recete = recete; ciz(); })
            .catch(function () {});
        }
        kameraZaman = setInterval(kameraCek, 800);
        kameraCek();
      }
    })
    .catch(function () { kameraHata({ hata: "Kamera açılamadı. Sunucuya ulaşılamadı." }); });
}

function kameraPost(yol) {
  fetch(yol, { method: "POST" })
    .then(function (yanit) { return yanit.json(); })
    .then(kameraHata)
    .catch(function () { kameraHata({ hata: "Kamera isteği tamamlanamadı." }); });
}

function kameraCek() {
  fetch("/api/kamera/kare", { cache: "no-store" })
    .then(function (yanit) { return yanit.json(); })
    .then(function (paket) {
      kameraHata(paket);
      if (!paket || !paket.gozlem) {
        return;
      }
      durum.gorselMod = null;
      durum.gozlem = paket.gozlem;
      durum.karar = paket.karar || null;
      durum.recovery = paket.kurtarma ? paket.kurtarma.mesaj : null;
      durum.kurtarmaNeden = paket.kurtarma ? paket.kurtarma.neden : null;
  durum.inceleme = paket.kurtarma && Array.isArray(paket.kurtarma.inceleme) ? paket.kurtarma.inceleme : [];
  durum.esikAlti = Array.isArray(paket.esik_alti) ? paket.esik_alti : [];
      durum.dogrulama = paket.dogrulama ? paket.dogrulama.mesaj : null;
      durum.dogrulamaNeden = paket.dogrulama ? paket.dogrulama.neden : null;
      durum.canliKare = paket.kare ? "data:image/jpeg;base64," + paket.kare : null;
      durum.yuvalar = paket.yuvalar || null;
      durum.gozlemTalebi = paket.gozlem_talebi || null;
      durum.canliKaynak = true;
      durum.temsil = false;
      durum.kameraCanli = true;
      ciz();
    })
    .catch(function () { kameraHata({ hata: "Kameradan kare alınamadı." }); });
}

function kameraDurdur() {
  if (kameraZaman) {
    clearInterval(kameraZaman);
    kameraZaman = null;
  }
}

function kameraHata(paket) {
  var yer = document.getElementById("kamera-hata");
  if (!yer) {
    return;
  }
  yer.textContent = paket && paket.hata ? paket.hata : "";
}

function roiSinif(durumAdi) {
  if (durumAdi === "dolu") {
    return "parca";
  }
  if (durumAdi === "bos") {
    return "bos";
  }
  return "belirsiz";
}

function roiHtml(genislik, yukseklik) {
  if (!durum.roiAcik || !durum.yuvalar || !genislik || !yukseklik) {
    return "";
  }
  var html = "";
  var referans = durum.yuvalar.referans;
  if (referans && referans.kutu) {
    var kutu = referans.kutu;
    html += "<div class=\"yuva referans\" style=\"left:" + yuzde(kutu[0], genislik) + ";top:" + yuzde(kutu[1], yukseklik) + ";width:" + yuzde(kutu[2] - kutu[0], genislik) + ";height:" + yuzde(kutu[3] - kutu[1], yukseklik) + "\"><span>referans</span></div>";
  }
  var yuvalar = durum.yuvalar.yuvalar || {};
  Object.keys(yuvalar).forEach(function (ad) {
    var bilgi = yuvalar[ad];
    if (!bilgi || !bilgi.roi) {
      return;
    }
    var roi = bilgi.roi;
    var pulSegman = ad === "washer" ? " pul" : ad === "circlip" ? " segman" : "";
    html += "<div class=\"yuva " + roiSinif(bilgi.durum) + pulSegman + "\" style=\"left:" + yuzde(roi[0], genislik) + ";top:" + yuzde(roi[1], yukseklik) + ";width:" + yuzde(roi[2], genislik) + ";height:" + yuzde(roi[3], yukseklik) + "\"><span>" + kacis((ad === "washer" ? "Pul ROI " : ad === "circlip" ? "Segman ROI " : ad + " ") + bilgi.durum) + "</span></div>";
  });
  return html;
}

function modelListe() {
  fetch("/api/model", { cache: "no-store" })
    .then(function (yanit) {
      if (!yanit.ok) {
        throw new Error("yok");
      }
      return yanit.json();
    })
    .then(modelListeUygula)
    .catch(function () {
      var sec = document.getElementById("model-sec");
      if (sec) {
        sec.value = "v21";
      }
      var hedef = document.getElementById("model-ozet");
      if (hedef && hedef.textContent === "Model bekleniyor") {
        hedef.textContent = "V21 ağırlığı yok. Tespit üretilmedi. Seçim bu çalışan sunucuda uygulanmıyor.";
      }
    });
}

function modelListeUygula(paket) {
  var sec = document.getElementById("model-sec");
  if (!sec || !paket || !paket.modeller) {
    return;
  }
  sec.innerHTML = paket.modeller.map(function (model) {
    var not = model.hazir ? "" : " · dosya yok";
    return "<option value=\"" + model.surum + "\">" + model.surum.toUpperCase() + not + "</option>";
  }).join("");
  if (paket.aktif) {
    sec.value = paket.aktif;
  }
  var v21 = paket.modeller.filter(function (model) { return model.surum === "v21"; })[0];
  var hedef = document.getElementById("model-ozet");
  if (hedef && !durum.model) {
    hedef.textContent = v21 && !v21.hazir
      ? "Aktif " + paket.aktif + ". V21 ağırlığı yok. Sonuç üretilmedi."
      : "Aktif model " + String(paket.aktif || "").toUpperCase() + ". Ağırlık doğrulandı.";
  }
}

function modelSec() {
  var sec = document.getElementById("model-sec");
  if (!sec) {
    return;
  }
  fetch("/api/model?surum=" + encodeURIComponent(sec.value), { method: "POST" })
    .then(function (yanit) { return yanit.json().then(function (paket) { return { ok: yanit.ok, paket: paket }; }); })
    .then(function (cevap) {
      if (!cevap.ok) {
        notYaz("Model seçilmedi. " + (cevap.paket && cevap.paket.neden === "dosya_yok" ? "V21 ağırlığı yok. Sonuç üretilmedi." : "Dosya doğrulanmadı."));
        modelListe();
        return;
      }
      notYaz(sec.value.toUpperCase() + " seçildi. Önceki oturumun kararı taşınmaz. Çıkarım seçilen ağırlıkla yapılır.");
      modelListe();
    })
    .catch(function () {
      notYaz("Model seçimi bu geliştirme sunucusunda uygulanmadı. Sunucu yanıt vermedi.");
      modelListe();
    });
}

function modelSatiri() {
  var hedef = document.getElementById("model-ozet");
  var kayit = durum.model || {};
  var surum = kayit.surum || "seçilmedi";
  var yukleme = kayit.hazir === false ? " Ağırlık yok (" + (kayit.neden || "dosya_yok") + "). Tespit üretilmedi." : "";
  var sentetik = veriTuru() === "sentetik" ? " Sentetik demonstrasyon. Fiziksel montaj değildir." : "";
  var metin = "Model " + surum + "." + yukleme + sentetik;
  if (hedef) {
    hedef.textContent = metin;
  }
  return "<p class=\"bos\">" + kacis(metin) + "</p>";
}

function eksikParcaYazi() {
  var karar = durum.karar;
  if (!karar) {
    return "karar yok";
  }
  var eksik = (karar.findings || []).filter(function (bulgu) {
    return bulgu.error_code === "E01";
  }).map(function (bulgu) {
    return parcaKimlikYaz(bulgu.part_id);
  });
  return eksik.length ? eksik.join(", ") : "yok";
}

function yuvaYazi() {
  if (!durum.yuvalar || !durum.yuvalar.yuvalar) {
    return "";
  }
  var satirlar = Object.keys(durum.yuvalar.yuvalar).map(function (ad) {
    var bilgi = durum.yuvalar.yuvalar[ad];
    return ad + ": görünürlük " + (bilgi.gorunurluk || bilgi.durum) + ", doluluk " + (bilgi.doluluk || "bilinmiyor") + " — " + bilgi.gerekce;
  });
  var kaynak = durum.yuvalar.sentetik ? "Sentetik profil. Fiziksel ölçüm değildir." : "Fiziksel kalibrasyon doğrulanmadı.";
  return "<p class=\"bos\">Yuva: " + kacis(satirlar.join(" ")) + " " + kacis(kaynak) + "</p>";
}

function kameraCiz() {
  var kok = document.getElementById("kamera");
  var gozlem = durum.gozlem;
  if (!gozlem) {
    var kaynakBos = document.getElementById("kamera-kaynak");
    if (kaynakBos) {
      kaynakBos.textContent = "";
    }
    kok.innerHTML = "<p class=\"bos\">Gözlem kaydı yok. Görüntü ve kutu uydurulmadı.</p>";
    return;
  }
  var goruntu = gozlem.image || {};
  var genislik = sayi(goruntu.width) ? goruntu.width : null;
  var yukseklik = sayi(goruntu.height) ? goruntu.height : null;
  var olcu = genislik && yukseklik ? genislik + " × " + yukseklik : "görüntü ölçüsü yok";
  var yol = goruntu.path ? "Dosya yolu kayıtta var." : "Görüntü dosyası kayıtta yok.";
  var sure = "";
  if (durum.gorselMod && durum.sure) {
    sure = " Bu bilgisayar: okuma " + durum.sure.okuma_ms + " ms, model " + (durum.sure.model_ms || 0) + " ms, ön işleme " + durum.sure.on_islem_ms + " ms, YOLO " + durum.sure.yolo_ms + " ms, son işleme " + durum.sure.son_islem_ms + " ms, karar " + durum.sure.karar_ms + " ms, toplam " + durum.sure.toplam_ms + " ms, P95 " + durum.sure.p95_ms + " ms. Çıkarım FPS " + durum.sure.cikarim_fps + ", ortalama " + durum.sure.ortalama_fps + ". Oynatma aralığı çıkarım hızı değildir. O1 ölçümü değildir.";
  }
  var kutuHtml = roiHtml(genislik, yukseklik);
  (gozlem.parts || []).forEach(function (parca) {
    if (!kutuGecerli(parca.bbox) || !genislik || !yukseklik) {
      return;
    }
    var kutu = parca.bbox;
    var sinif = kutuSinifi(parca.part_id);
    kutuHtml += "<div class=\"kutu " + sinif + "\" style=\"left:" + yuzde(kutu[0], genislik) + ";top:" + yuzde(kutu[1], yukseklik) + ";width:" + yuzde(kutu[2], genislik) + ";height:" + yuzde(kutu[3], yukseklik) + "\"><span>" + kacis(parcaAdi(parca)) + " " + kacis(guvenYaz(parca.confidence)) + "</span></div>";
  });
  var kaynak = document.getElementById("kamera-kaynak");
  if (kaynak) {
    var kaynakYazi = kaynakYaz(gozlem.source);
    if (durum.gorselMod === "gercek_gorsel") {
      kaynakYazi = "görüntü dosyası";
    } else if (durum.gorselMod === "temsil_senaryo") {
      kaynakYazi = "temsilî senaryo";
    } else if (durum.gorselMod === "sentetik_sahne") {
      kaynakYazi = "sentetik sahne, gerçek çıkarım";
    } else if (durum.kameraCanli) {
      kaynakYazi = "fiziksel kamera";
    }
    kaynak.textContent = kaynakYazi + " · " + degerYaz(gozlem.frame_id) + " · " + olayYaz(gozlem.event_type) + sure;
  }
  var img = durum.canliKare
    ? "<img alt=\"Canlı kamera\" src=\"" + durum.canliKare + "\">"
    : (goruntu.path ? "<img alt=\"\" src=\"/api/goruntu?yol=" + encodeURIComponent(goruntu.path) + "\" onerror=\"this.remove()\">" : "");
  kok.innerHTML = "<div class=\"kare\" style=\"aspect-ratio:" + (genislik && yukseklik ? genislik + " / " + yukseklik : "16 / 9") + "\">" + img + "<p class=\"kare-not\">" + kacis(olcu) + "</p>" + kutuHtml + "</div>";
}

function parcalarCiz() {
  var gozlem = durum.gozlem;
  if (!gozlem) {
    document.getElementById("parcalar").innerHTML = "<p class=\"bos\">Algı kaydı yok.</p>";
    return;
  }
  var tespit = [];
  var kutusuz = [];
  (gozlem.parts || []).forEach(function (parca) {
    if (kutuGecerli(parca.bbox) && parca.visibility === "VISIBLE") {
      tespit.push(parcaAdi(parca));
    } else {
      kutusuz.push(parcaAdi(parca));
    }
  });
  var modelSatir = modelSatiri();
  var basariDegil = !tespit.length && durum.karar && durum.karar.risk === "UNVERIFIED"
    ? " Kutu bulunmayan görüntü başarılı montaj sayılmaz."
    : "";
  var esik = (durum.esikAlti || []).map(function (kayit) {
    return kayit.sinif + " " + kayit.guven;
  }).join(", ");
  var esikYazi = esik ? " Eşik altı skor karar girdisi değildir: " + esik + "." : "";
  var ozet = modelSatir + "<p class=\"bos\">Tespit edilen: " + kacis(tespit.join(", ") || "yok") + ". Kutusu olmayan: " + kacis(kutusuz.join(", ") || "yok") + ". Eksik karar: " + kacis(eksikParcaYazi()) + ". Kutu yokluğu eksik parça kararı değildir." + kacis(basariDegil + esikYazi) + "</p>" + yuvaYazi();
  var satirlar = (gozlem.parts || []).map(function (parca) {
    return "<tr><td>" + kacis(parcaAdi(parca)) + "</td><td>" + kacis(degerYaz(parca.part_id)) + "</td><td>" + kacis(gorunurlukYaz(parca.visibility)) + "</td><td>" + kacis(kutuYaz(parca.bbox)) + "</td><td>" + kacis(guvenYaz(parca.confidence)) + "</td><td>" + kacis(olcuYaz(parca.gap_mm)) + "</td></tr>";
  }).join("");
  document.getElementById("parcalar").innerHTML = ozet + (satirlar
    ? "<table class=\"tablo\"><thead><tr><th>Parça</th><th>Kimlik</th><th>Görünürlük</th><th>Kutu</th><th>Güven</th><th>Boşluk</th></tr></thead><tbody>" + satirlar + "</tbody></table>"
    : "<p class=\"bos\">Parça listesi boş.</p>");
}

function siraCiz() {
  var kok = document.getElementById("sira");
  if (!kok) {
    return;
  }
  var recete = durum.recete;
  if (!recete) {
    kok.innerHTML = "<p class=\"bos\">Reçete yok. Montaj sırası uydurulmadı.</p>";
    return;
  }
  var sira = recete.sequence || {};
  var dogru = sira.status === "VERIFIED" && (sira.part_ids || []).length;
  var kimlikler = dogru ? sira.part_ids : (recete.parts || []).map(function (parca) {
    return parca.part_id;
  });
  var yazi = dogru
    ? kimlikler.map(function (kimlik, indeks) { return (indeks + 1) + ". " + parcaKimlikYaz(kimlik); }).join(" · ")
    : kimlikler.map(parcaKimlikYaz).join(" · ");
  kok.innerHTML = "<p class=\"bos\">" + (dogru ? "Doğrulanmış sıra" : "Doğrulanmamış parça listesi. Sıra ihlali kararı yazılmaz.") + "</p><p>" + kacis(yazi || "sıra yok") + "</p>";
}

function talepCiz() {
  var kutu = document.getElementById("gozlem-talebi");
  if (!kutu) {
    return;
  }
  var istek = durum.gozlemTalebi;
  if (!istek || !istek.mesaj || istek.goster === false) {
    kutu.hidden = true;
    kutu.textContent = "";
    return;
  }
  kutu.hidden = false;
  kutu.textContent = istek.tekrar
    ? "Gözlem talebi sürüyor: " + istek.mesaj + " Bu bir hata kodu veya düzeltme planı değildir."
    : "Gözlem talebi: " + istek.mesaj + " Bu bir hata kodu veya düzeltme planı değildir.";
}

function durumlarCiz() {
  var karar = durum.karar;
  if (!karar) {
    document.getElementById("durumlar").innerHTML = "<p class=\"bos\">Karar kaydı yok. Montaj durumu üretilmedi.</p>";
    return;
  }
  var parcalar = karar.parts || [];
  if (!parcalar.length) {
    document.getElementById("durumlar").innerHTML = "<p class=\"bos\">Kararda parça durumu yok.</p>";
    return;
  }
  var html = parcalar.map(function (parca) {
    var belirsiz = parca.assembly_state === "UNKNOWN" || parca.visibility === "UNKNOWN" || parca.visibility === "OCCLUDED";
    var sinif = belirsiz ? "uyari" : parca.assembly_state === "FULL" ? "olumlu" : parca.assembly_state === "PARTIAL" ? "uyari" : parca.assembly_state === "MISSING" ? "hata" : "notr";
    return "<li class=\"" + sinif + "\"><strong>" + kacis(parcaAdi(parca)) + "</strong> " + cip(montajYaz(parca.assembly_state), sinif) + " <span>" + kacis(gorunurlukYaz(parca.visibility)) + (belirsiz ? " · doğrulanmış sayılmaz" : "") + "</span></li>";
  }).join("");
  var belirsizVar = parcalar.some(function (parca) {
    return parca.assembly_state === "UNKNOWN" || parca.visibility === "UNKNOWN" || parca.visibility === "OCCLUDED";
  });
  var not = belirsizVar ? "<p class=\"bos\">Montaj durumu UNKNOWN veya örtülü. Bu parça eksik sayılmaz ve hata kodu yazılmaz.</p>" : "";
  document.getElementById("durumlar").innerHTML = not + "<ul class=\"liste\">" + html + "</ul>";
}

function predictCiz() {
  var karar = durum.karar;
  if (!karar) {
    document.getElementById("predict").innerHTML = "<p class=\"bos\">Risk kaydı yok.</p>";
    return;
  }
  var risk = karar.risk;
  var sinif = risk === "FAULTY" || risk === "RISKY" ? "hata" : risk === "UNVERIFIED" ? "uyari" : risk === "VALID" ? "olumlu" : "notr";
  var engeller = (karar.blocked_actions || []).map(function (eylem) {
    return "<li>" + kacis(adimCumlesi(eylem)) + "</li>";
  }).join("");
  document.getElementById("predict").innerHTML = "<p>" + cip(riskYaz(risk), sinif) + "</p>" + (engeller ? "<ul class=\"liste\">" + engeller + "</ul>" : "<p class=\"bos\">Engellenen işlem yok.</p>");
}

function detectCiz() {
  var karar = durum.karar;
  if (!karar) {
    document.getElementById("detect").innerHTML = "<p class=\"bos\">Hata kaydı yok. Bulgu uydurulmadı.</p>" + hataSozlugu();
    return;
  }
  var kodlar = karar.error_codes || [];
  var bulgular = karar.findings || [];
  var cumle = kullaniciCumleleri();
  if (!kodlar.length && !bulgular.length) {
    var belirsiz = (karar.parts || []).some(function (parca) {
      return parca.assembly_state === "UNKNOWN" || parca.visibility === "UNKNOWN" || parca.visibility === "OCCLUDED";
    });
    var ek = "";
    if (karar.risk === "UNVERIFIED" && belirsiz) {
      ek = " Kanıt yetersiz veya reçete doğrulanmadı. UNKNOWN parça eksik sayılmaz.";
    } else if (karar.risk === "UNVERIFIED") {
      ek = " Reçete doğrulanmadı. Temsilî kayıt gerçek montaj başarısı değildir.";
    }
    document.getElementById("detect").innerHTML = (cumle ? "<p>" + kacis(cumle) + "</p>" : "") + "<p class=\"bos\">Bu kararda hata kodu yok." + kacis(ek) + "</p>" + hataSozlugu();
    return;
  }
  var liste = bulgular.map(function (bulgu) {
    return "<li><strong>" + kacis(degerYaz(bulgu.error_code)) + "</strong> " + kacis(parcaKimlikYaz(bulgu.part_id)) + "<br>" + kacis(bulguCumlesi(bulgu)) + "</li>";
  }).join("");
  var kodYazi = kodlar.length ? kodlar.map(kacis).join(", ") : "kod listesi boş";
  document.getElementById("detect").innerHTML = (cumle ? "<p>" + kacis(cumle) + "</p>" : "") + "<p>Hata kodu: " + kodYazi + ". Eksik parça: " + kacis(eksikParcaYazi()) + ".</p><ul class=\"liste\">" + (liste || "<li>Açıklama yok.</li>") + "</ul>" + hataSozlugu();
}

function hataSozlugu() {
  return "<ul class=\"liste\"><li><strong>E01</strong> Pul veya segman, doğrulanmış sırada beklenir ve görünür bölgede kutusu yoktur.</li><li><strong>E02</strong> Rulman boşluğu ölçülmüş toleransla uyuşmaz. Ölçü yoksa kod yazılmaz.</li><li><strong>E03</strong> Doğrulanmış bağımlılıkta sonraki parça varken önceki parça görünür biçimde yoktur.</li><li><strong>E04</strong> CLOSE olayında doğrulanmış kapatma koşulu tutmaz.</li></ul>";
}

function veriTuru() {
  if (durum.yuvalar && durum.yuvalar.sentetik) {
    return "sentetik";
  }
  if (durum.gorselMod === "sentetik_sahne" || durum.gorselMod === "simulasyon") {
    return "sentetik";
  }
  if (durum.kameraCanli) {
    return "fiziksel_kamera";
  }
  if (durum.gorselMod === "gercek_gorsel") {
    return "goruntu_dosyasi";
  }
  return "ayrim_yok";
}

function veriYazi() {
  var tur = veriTuru();
  if (tur === "sentetik") {
    return "Sentetik";
  }
  if (tur === "fiziksel_kamera") {
    return "Fiziksel kamera";
  }
  if (tur === "goruntu_dosyasi") {
    return "Görüntü dosyası";
  }
  return "Ayrım yok";
}

function planCiz() {
  var plan = durum.recovery;
  var kok = document.getElementById("plan");
  if (!plan) {
    kok.innerHTML = "<p class=\"cagri\">" + kacis(kurtarmaBosMetin()) + "</p>";
    return;
  }
  var durumYazi = planDurumYaz(plan.status);
  var cagri = "";
  if (plan.status === "PLAN_FOUND") {
    cagri = "<p class=\"cagri\">Plan bulundu. Bu, düzeltmenin uygulandığı anlamına gelmez. Uygulanmadı.</p>";
  } else if (plan.status === "NO_VALID_PLAN") {
    cagri = "<p class=\"cagri hata\">Geçerli plan yok. Bu etiket arama sınırı değildir.</p>";
    if (durum.kurtarmaNeden) {
      cagri += "<p class=\"cagri\">" + kacis(nedenYaz(durum.kurtarmaNeden)) + "</p>";
    }
  } else if (plan.status === "NOT_REQUIRED") {
    cagri = "<p class=\"cagri\">Kayıt, plan gerekmediğini söylüyor. Montajın tamamlandığı anlamına gelmez.</p>";
  } else {
    cagri = "<p class=\"cagri\">Plan durumu tanınmadı veya boş. Uygulanmış düzeltme gösterilmedi.</p>";
  }
  var hedefler = Object.keys(plan.target_state || {}).map(function (kimlik) {
    var hedef = plan.target_state[kimlik];
    return "<li>" + kacis(parcaKimlikYaz(kimlik)) + " · " + kacis(montajYaz(hedef)) + (hedef === "UNKNOWN" ? " · doğrulanmış sayılmaz" : "") + "</li>";
  }).join("");
  var kodlar = (plan.addressed_error_codes || []).map(kacis).join(", ") || "yok";
  kok.innerHTML = "<p class=\"bos\">MCRA düzeltme planı. Uygulanmış düzeltme değildir.</p>" + cagri + "<div class=\"meta\"><div><span>Durum</span><strong>" + kacis(durumYazi) + "</strong></div><div><span>Plan</span><strong>" + kacis(degerYaz(plan.plan_id)) + "</strong></div><div><span>Maliyet</span><strong>" + kacis(degerYaz(plan.cost_model)) + "</strong></div><div><span>Adreslenen kodlar</span><strong>" + kodlar + "</strong></div></div>" + (hedefler ? "<ul class=\"liste\">" + hedefler + "</ul>" : "<p class=\"bos\">Hedef durum yok.</p>");
}

function islemlerCiz() {
  var plan = durum.recovery;
  if (!plan) {
    document.getElementById("islemler").innerHTML = "<p class=\"bos\">İşlem listesi yok. Recovery mesajı bulunmuyor.</p>";
    return;
  }
  var adimlar = plan.ordered_actions || [];
  var sayiKaydi = plan.operation_count;
  var tutarsiz = typeof sayiKaydi === "number" && sayiKaydi !== adimlar.length;
  var liste = adimlar.map(function (adim) {
    return "<li><strong>" + kacis(degerYaz(adim.step)) + "</strong> " + kacis(adimCumlesi(adim)) + (adim.description ? "<br>" + kacis(adim.description) : "") + "</li>";
  }).join("");
  var not = tutarsiz ? "<p class=\"cagri\">İşlem sayısı ile adım listesi aynı değil. Ekran sayıyı düzeltmedi.</p>" : "";
  document.getElementById("islemler").innerHTML = "<p class=\"bos\">MCRA düzeltme adımları</p>" + not + "<p>İşlem sayısı: " + kacis(sayiKaydi === 0 || sayiKaydi ? String(sayiKaydi) : "yok") + "</p>" + (liste ? "<ul class=\"liste\">" + liste + "</ul>" : "<p class=\"bos\">Sıralı işlem yok.</p>");
}

function verifyCiz() {
  var kayit = durum.dogrulama;
  if (!kayit) {
    var neden = durum.dogrulamaNeden ? nedenYaz(durum.dogrulamaNeden) : "Doğrulama kaydı yok. Sonuç üretilmedi.";
    document.getElementById("verify").innerHTML = "<p class=\"bos\">" + kacis(neden) + " Yeniden kontrol yeni bir RECHECK ister. Doğrulama kaydı yoksa sonuç yazılmaz.</p>";
    return;
  }
  var sonuc = kayit.result;
  var metin = "Doğrulama sonucu kayıtta yok.";
  var sinif = "uyari";
  if (sonuc === "SUCCESS") {
    var parcalar = (durum.karar && durum.karar.parts) || [];
    var pul = parcalar.filter(function (parca) { return parca.part_id === "washer_1"; })[0];
    var segman = parcalar.filter(function (parca) { return parca.part_id === "circlip_1"; })[0];
    var yalnizPul = pul && pul.assembly_state === "FULL" && segman && segman.assembly_state !== "FULL";
    metin = gercekBasariMi()
      ? "Şema sonucu SUCCESS."
      : (yalnizPul
        ? "Yalnız pul düzeltmesi doğrulandı. Segman belirsiz. Tüm montaj başarılı sayılmaz. Sentetik demonstrasyon. Fiziksel montaj değildir."
        : "Şema sonucu SUCCESS. Temsilî kayıt veya doğrulanmamış reçete gerçek montaj başarısı değildir. Yarışma skoru değildir.");
    sinif = gercekBasariMi() ? "olumlu" : "uyari";
  } else if (sonuc === "FAILED") {
    metin = "Şema sonucu FAILED. Çözülmemiş hata kodu kayıtta duruyor.";
    sinif = "hata";
  } else if (sonuc === "UNVERIFIED") {
    metin = "Şema sonucu UNVERIFIED. Doğrulanamadı. Kanıt yetersizliği, başarısız düzeltme demek değildir.";
    sinif = "uyari";
  }
  var acik = (kayit.unresolved_errors || []).map(kacis).join(", ") || "yok";
  var kareler = (kayit.new_observation_ids || []).map(kacis).join(", ") || "yok";
  var yeniden = alan(durum.gozlem, "event_type") === "RECHECK" ? "<p class=\"bos\">Yeniden kontrol sonucu: " + kacis(degerYaz(sonuc)) + ". Bu kayıt yeni bir montaj başarısı uydurmaz.</p>" : "";
  document.getElementById("verify").innerHTML = yeniden + "<p class=\"cagri " + sinif + "\">" + kacis(metin) + "</p><div class=\"meta\"><div><span>Sonuç</span><strong>" + kacis(degerYaz(sonuc)) + "</strong></div><div><span>Çözülmemiş kodlar</span><strong>" + acik + "</strong></div><div><span>Yeni gözlemler</span><strong>" + kareler + "</strong></div><div><span>Zaman</span><strong>" + kacis(zamanYaz(kayit.timestamp_ms)) + "</strong></div></div>";
}

function formYukle() {
  fetch("/docs/FIZIKSEL_DOGRULAMA_FORMU.json", { cache: "no-store" })
    .then(function (yanit) {
      if (!yanit.ok) {
        throw new Error("yok");
      }
      return yanit.json();
    })
    .then(formCiz)
    .catch(function () {
      var yer = document.getElementById("fiziksel-form");
      if (yer) {
        yer.innerHTML = "<p class=\"bos\">Doğrulama formu okunamadı. Üretim reçetesi değiştirilmedi.</p>";
      }
    });
}

function formCiz(form) {
  var yer = document.getElementById("fiziksel-form");
  if (!yer) {
    return;
  }
  if (!form || form.production_write_allowed !== false || form.approved !== false) {
    yer.innerHTML = "<p class=\"bos\">Form üretim yazısına izin vermiyor. Reçete dosyası değiştirilmedi.</p>";
    return;
  }
  var satirlar = [];
  satirlar.push(["Montaj sırası", form.montaj_sirasi && form.montaj_sirasi.onay === true ? "onaylı" : "onay yok"]);
  (form.bagimliliklar || []).forEach(function (satir) {
    satirlar.push([String(satir.parca || "bağımlılık") + " ← " + String(satir.bagimli || ""), satir.onay === true ? "onaylı" : "onay yok"]);
  });
  (form.sokme_takma || []).forEach(function (satir) {
    satirlar.push([String(satir.islem || "işlem") + " " + String(satir.parca || ""), satir.onay === true ? "onaylı" : "onay yok"]);
  });
  satirlar.push(["Kapak erişimi", form.kapak_erisimi && form.kapak_erisimi.onay === true ? "onaylı" : "onay yok"]);
  satirlar.push(["Kapatma", form.kapatma && form.kapatma.onay === true ? "onaylı" : "onay yok"]);
  satirlar.push(["Rulman boşluğu", form.rulman_bosluk && form.rulman_bosluk.onay === true ? "onaylı" : "ölçü yok"]);
  satirlar.push(["Kalibrasyon", form.kalibrasyon && form.kalibrasyon.validated === true ? "onaylı" : "ölçü yok"]);
  var acik = satirlar.filter(function (satir) { return satir[1] !== "onaylı"; }).length;
  yer.innerHTML = "<p class=\"bos\">" + acik + " madde onaysız. Bu liste üretim reçetesine yazılmaz.</p><ul class=\"liste\">" + satirlar.map(function (satir) {
    return "<li>" + kacis(satir[0]) + " · " + kacis(satir[1]) + "</li>";
  }).join("") + "</ul>";
}

function receteCiz() {
  var recete = durum.recete;
  if (!recete) {
    document.getElementById("recete").innerHTML = "<p class=\"bos\">Reçete yüklenmedi. Doğrulama durumu uydurulmadı.</p>";
    return;
  }
  var dogrulama = recete.verification || {};
  var durumYazi = dogrulama.status === "VERIFIED" ? "doğrulandı" : dogrulama.status === "UNVERIFIED" ? "doğrulanmadı" : "durum yok";
  var bayraklar = Object.keys(RECETE_BAYRAK).map(function (anahtar) {
    var deger = dogrulama[anahtar];
    var yazi = deger === true ? "doğrulandı" : deger === false ? "doğrulanmadı" : "kayıt yok";
    return "<li>" + kacis(RECETE_BAYRAK[anahtar]) + " · " + kacis(yazi) + "</li>";
  }).join("");
  var plan = recete.production_plan_allowed === true ? "açık" : recete.production_plan_allowed === false ? "kapalı" : "kayıt yok";
  document.getElementById("recete").innerHTML = "<div class=\"meta\"><div><span>Kimlik</span><strong>" + kacis(degerYaz(recete.recipe_id)) + "</strong></div><div><span>Rol</span><strong>" + kacis(recete.role === "production" ? "üretim adayı" : recete.role === "representative" ? "temsilî" : "rol yok") + "</strong></div><div><span>Doğrulama</span><strong>" + kacis(durumYazi) + "</strong></div><div><span>Üretim planı</span><strong>" + kacis(plan) + "</strong></div></div><ul class=\"liste\">" + bayraklar + "</ul>";
}

function baglantiCiz() {
  var goruntuYolu = alan(alan(durum.gozlem, "image"), "path");
  var satirlar = [
    ["Gözlem kaydı", durum.gozlem ? "yüklü" : "yok"],
    ["Karar kaydı", durum.karar ? "yüklü" : "yok"],
    ["Recovery kaydı", durum.recovery ? "yüklü" : "yok"],
    ["Doğrulama kaydı", durum.dogrulama ? "yüklü" : "yok"],
    ["Reçete", durum.recete ? "yüklü" : "yok"],
    ["Kamera dosyası", goruntuYolu ? "yol kayıtta var" : "yok"],
    ["O1 bağlantısı", "kayıt yok"]
  ];
  if (durum.baglanti === false) {
    satirlar.push(["Canlı bağlantı", "kesildi"]);
  } else if (durum.eski) {
    satirlar.push(["Canlı kayıt", "eski"]);
  } else   if (durum.canliKaynak) {
    satirlar.push(["Canlı kayıt", tespitVar(durum.gozlem) ? "yerel dosya, kayıttaki tespit" : "yerel dosya, çıkarım yok"]);
  }
  document.getElementById("baglanti").innerHTML = "<ul class=\"liste\">" + satirlar.map(function (satir) {
    return "<li>" + kacis(satir[0]) + " · " + kacis(satir[1]) + "</li>";
  }).join("") + "</ul>";
  var ozet = document.getElementById("baglanti-ozet");
  if (durum.baglanti === false) {
    ozet.textContent = "Bağlantı kesildi";
    ozet.className = "rozet hata";
    return;
  }
  if (durum.eski) {
    ozet.textContent = "Eski kayıt";
    ozet.className = "rozet uyari";
    return;
  }
  var yuklu = [durum.gozlem, durum.karar, durum.recovery, durum.dogrulama].filter(Boolean).length;
  ozet.className = "rozet notr";
  if (durum.kameraCanli) {
    ozet.textContent = "Canlı kamera · model çalıştı";
    return;
  }
  if (durum.gorselMod === "temsil_senaryo") {
    ozet.textContent = "Temsilî senaryo · model çalıştı";
    return;
  }
  if (durum.gorselMod === "gercek_gorsel") {
    ozet.textContent = "Görüntü dosyası · model çalıştı";
    return;
  }
  if (durum.gorselMod === "sentetik_sahne") {
    ozet.textContent = "Sentetik sahne · model çalıştı";
    return;
  }
  ozet.textContent = yuklu
    ? yuklu + "/4 mesaj yüklü · " + (tespitVar(durum.gozlem) ? "kayıttaki tespit" : "çıkarım yok")
    : "Bağlantı kaydı yok";
}

function ozetCiz() {
  var kodlar = (durum.karar && durum.karar.error_codes) || [];
  var rozet = document.getElementById("hata-sayisi");
  if (rozet) {
    rozet.hidden = !kodlar.length;
    rozet.textContent = kodlar.length ? String(kodlar.length) : "";
  }
  var fps = durum.sure && durum.sure.cikarim_fps ? String(durum.sure.cikarim_fps) : "ölçüm yok";
  var gecikme = durum.sure && durum.sure.p95_ms ? durum.sure.p95_ms + " ms" : "ölçüm yok";
  document.getElementById("kpi").innerHTML = [
    kpi("Veri", veriYazi()),
    kpi("Çalışma", calismaModu().yazi),
    kpi("Hata kodu", durum.karar ? String(kodlar.length) : "kayıt yok"),
    kpi("FPS", fps),
    kpi("P95", gecikme),
    kpi("Recovery işlemi", durum.recovery && (durum.recovery.operation_count === 0 || durum.recovery.operation_count) ? String(durum.recovery.operation_count) : "kayıt yok")
  ].join("");
  uyarilarCiz();
  oneriCiz();
  dagilimCiz(kodlar);
  ilerlemeCiz();
}

function kpi(etiket, deger) {
  return "<article class=\"kpi-kart\"><span>" + kacis(etiket) + "</span><strong>" + kacis(deger) + "</strong></article>";
}

function uyarilarCiz() {
  var kok = document.getElementById("uyarilar");
  var bulgular = (durum.karar && durum.karar.findings) || [];
  if (!durum.karar) {
    kok.innerHTML = "<p class=\"bos\">Karar kaydı yok. Uyarı uydurulmadı.</p>";
    return;
  }
  if (!bulgular.length) {
    kok.innerHTML = "<p class=\"bos\">Bu kararda bulgu yok.</p>";
    return;
  }
  kok.innerHTML = "<ul class=\"liste\">" + bulgular.map(function (bulgu) {
    return "<li><strong>" + kacis(degerYaz(bulgu.error_code)) + "</strong> " + kacis(parcaKimlikYaz(bulgu.part_id)) + "<br>" + kacis(bulguCumlesi(bulgu)) + "</li>";
  }).join("") + "</ul>";
}

function oneriCiz() {
  var kok = document.getElementById("oneri");
  var plan = durum.recovery;
  if (!plan) {
    kok.innerHTML = "";
    return;
  }
  var ilk = (plan.ordered_actions || [])[0];
  kok.innerHTML = ilk
    ? "<p class=\"bos\">İlk adım</p><p>" + kacis(adimCumlesi(ilk)) + (ilk.description ? "<br>" + kacis(ilk.description) : "") + "</p>"
    : "<p class=\"bos\">Sıralı işlem yok.</p>";
}

function dagilimCiz(kodlar) {
  var kok = document.getElementById("dagilim");
  if (!durum.karar) {
    kok.innerHTML = "<p class=\"bos\">Hata dağılımı için karar kaydı yok.</p>";
    return;
  }
  if (!kodlar.length) {
    kok.innerHTML = "<p class=\"bos\">Bu kararda hata kodu yok.</p>";
    return;
  }
  var sayilar = {};
  ((durum.karar && durum.karar.findings) || []).forEach(function (bulgu) {
    if (!bulgu.error_code) {
      return;
    }
    sayilar[bulgu.error_code] = (sayilar[bulgu.error_code] || 0) + 1;
  });
  var enCok = 0;
  kodlar.forEach(function (kod) {
    enCok = Math.max(enCok, sayilar[kod] || 0);
  });
  kok.innerHTML = "<p class=\"bos\">Çubuk, bu karardaki bulgu sayısıdır. Ayrı kayıt sayısı yazılmaz.</p>" + kodlar.map(function (kod, sira) {
    var adet = sayilar[kod] || 0;
    var genislik = enCok ? (adet / enCok * 100) : 0;
    var sinif = sira === 1 ? " ikinci" : sira > 1 ? " ucuncu" : "";
    return "<div class=\"cubuk" + sinif + "\"><span>" + kacis(kod) + "</span><i><b style=\"width:" + genislik + "%\"></b></i><strong>" + adet + "</strong></div>";
  }).join("");
}

function ilerlemeCiz() {
  var kok = document.getElementById("ilerleme");
  var parcalar = (durum.karar && durum.karar.parts) || [];
  if (!parcalar.length) {
    kok.innerHTML = "";
    return;
  }
  var tam = parcalar.filter(function (parca) {
    return parca.assembly_state === "FULL" && parca.visibility === "VISIBLE";
  }).length;
  var cubuklar = parcalar.map(function (parca) {
    var sinif = parca.assembly_state === "FULL" && parca.visibility === "VISIBLE"
      ? "dolu"
      : parca.assembly_state === "PARTIAL"
        ? "kismi"
        : "eksik";
    return "<span class=\"" + sinif + "\" title=\"" + kacis(parcaAdi(parca)) + "\"></span>";
  }).join("");
  kok.innerHTML = "<p class=\"bos\">Tam ve görünür parça: " + tam + " / " + parcalar.length + ". UNKNOWN ve örtülü parça tamam sayılmaz.</p><div class=\"adimlar\">" + cubuklar + "</div>";
}

function kutuSinifi(partId) {
  var parcalar = (durum.karar && durum.karar.parts) || [];
  var bulunan = null;
  parcalar.forEach(function (parca) {
    if (parca.part_id === partId) {
      bulunan = parca;
    }
  });
  if (!bulunan) {
    return "";
  }
  if (bulunan.assembly_state === "UNKNOWN" || bulunan.visibility === "OCCLUDED" || bulunan.visibility === "UNKNOWN") {
    return "belirsiz";
  }
  if (bulunan.assembly_state === "FULL") {
    return "tam";
  }
  if (bulunan.assembly_state === "PARTIAL") {
    return "kismi";
  }
  if (bulunan.assembly_state === "MISSING") {
    return "yok";
  }
  return "";
}

function gercekBasariMi() {
  if (durum.canliKaynak) {
    return false;
  }
  var kaynak = alan(durum.gozlem, "source");
  var recete = durum.recete || {};
  var dogrulama = recete.verification || {};
  return kaynak === "camera" && recete.role === "production" && dogrulama.status === "VERIFIED" && recete.production_plan_allowed === true;
}

function planDurumYaz(durumKodu) {
  if (durumKodu === "PLAN_FOUND") {
    return "plan bulundu";
  }
  if (durumKodu === "NO_VALID_PLAN") {
    return "geçerli plan yok";
  }
  if (durumKodu === "NOT_REQUIRED") {
    return "plan gerekmedi";
  }
  return "durum yok";
}

function parcaKimlikYaz(kimlik) {
  var ad = {
    shaft_1: "Mil",
    bearing_1: "Rulman",
    washer_1: "Pul",
    circlip_1: "Segman",
    cover_1: "Kapak",
    shaft_seat: "Mil yuvası",
    bearing_seat: "Rulman yuvası",
    washer_seat: "Pul yuvası",
    circlip_seat: "Segman yuvası",
    cover_seat: "Kapak"
  };
  return ad[kimlik] || degerYaz(kimlik);
}

function bulguCumlesi(bulgu) {
  var ad = parcaKimlikYaz(bulgu.part_id);
  if (bulgu.error_code === "E01" && bulgu.part_id === "washer_1") {
    return "Pul eksik. Pulu uygun konuma takınız.";
  }
  if (bulgu.error_code === "E01" && bulgu.part_id === "circlip_1") {
    return "Segman eksik. Segman yuvasını kontrol ediniz.";
  }
  if (bulgu.error_code === "E01") {
    return ad + " eksik.";
  }
  if (bulgu.error_code === "E03") {
    return "Montaj sırası hatalı. Düzeltme adımlarını izleyiniz.";
  }
  if (bulgu.error_code === "E04") {
    return "Kapak erken kapatılmış. Kapatma koşullarını kontrol ediniz.";
  }
  if (bulgu.error_code === "E02") {
    return "Rulman konumu ölçülmeden hata kodu yazılmaz.";
  }
  return degerYaz(bulgu.explanation);
}

function kullaniciCumleleri() {
  var karar = durum.karar;
  if (!karar) {
    return "";
  }
  var cumleler = [];
  (karar.findings || []).forEach(function (bulgu) {
    var cumle = bulguCumlesi(bulgu);
    if (cumle && cumleler.indexOf(cumle) < 0) {
      cumleler.push(cumle);
    }
  });
  if (durum.kurtarmaNeden === "erisim_belirsiz") {
    cumleler.push("Erişim belirsiz. Engelleyen parçanın durumu görülmeden plan yazılmaz.");
  }
  var parcalar = karar.parts || [];
  if (!(karar.error_codes || []).length && parcalar.length && parcalar.every(function (parca) { return parca.assembly_state === "UNKNOWN"; })) {
    cumleler.push("Yeterli görüntü alınamadı. Yeniden kontrol ediniz.");
  }
  if (durum.dogrulama && durum.dogrulama.result === "SUCCESS") {
    var segmanDurum = parcalar.filter(function (parca) { return parca.part_id === "circlip_1"; })[0];
    var pulDurum = parcalar.filter(function (parca) { return parca.part_id === "washer_1"; })[0];
    if (pulDurum && pulDurum.assembly_state === "FULL" && segmanDurum && segmanDurum.assembly_state !== "FULL") {
      cumleler.push("Yalnız pul düzeltmesi doğrulandı. Segman belirsiz. Tüm montaj başarılı sayılmaz.");
    } else {
      cumleler.push("Düzeltme doğrulandı.");
    }
  }
  if (durum.dogrulama && durum.dogrulama.result === "FAILED") {
    cumleler.push("Düzeltme doğrulanamadı.");
  }
  return cumleler.join(" ");
}

function adimCumlesi(adim) {
  var ad = parcaKimlikYaz(adim.part_id || adim.region_id);
  if (adim.action === "REMOVE") {
    return ad + " sökülür";
  }
  if (adim.action === "INSTALL") {
    return ad + " takılır";
  }
  if (adim.action === "CLOSE") {
    return ad + " kapatılır";
  }
  if (adim.action === "ADJUST") {
    return ad + " ayarlanır";
  }
  if (adim.action === "ACCESS") {
    return ad + " kontrol edilir";
  }
  return eylemYaz(adim.action) + " · " + ad;
}

function parcaAdi(parca) {
  var ad = PARCA_ADLARI[parca.class_name] || parca.class_name || "parça";
  return ad;
}

function montajYaz(kod) {
  return MONTAJ[kod] || "durum yok";
}

function riskYaz(kod) {
  return RISK[kod] || "risk kaydı yok";
}

function eylemYaz(kod) {
  return EYLEM[kod] || degerYaz(kod);
}

function olayYaz(kod) {
  if (kod === "RECHECK") {
    return "yeniden kontrol";
  }
  if (kod === "CLOSE") {
    return "kapatma";
  }
  if (kod === "INSTALL") {
    return "takma";
  }
  if (kod === "REMOVE") {
    return "sökme";
  }
  if (kod === "CHANGE") {
    return "değişim";
  }
  if (kod === "OBSERVE") {
    return "gözlem";
  }
  return "olay yok";
}

function gorunurlukYaz(kod) {
  if (kod === "VISIBLE") {
    return "görünür";
  }
  if (kod === "OCCLUDED") {
    return "örtülü";
  }
  if (kod === "UNKNOWN") {
    return "bilinmiyor";
  }
  return "görünürlük yok";
}

function kaynakYaz(kod) {
  if (kod === "camera") {
    return "kamera";
  }
  if (kod === "representative") {
    return "temsilî";
  }
  if (kod === "file" || kod === "image") {
    return "görüntü dosyası";
  }
  return "kaynak yok";
}

function kutuYaz(kutu) {
  if (!kutuGecerli(kutu)) {
    return "kutu yok";
  }
  return kutu.join(", ");
}

function kutuGecerli(kutu) {
  return Array.isArray(kutu) && kutu.length === 4 && kutu.every(sayi);
}

function guvenYaz(deger) {
  return sayi(deger) ? String(deger) : "güven yok";
}

function olcuYaz(deger) {
  return sayi(deger) ? deger + " mm" : "ölçü yok";
}

function zamanYaz(deger) {
  return sayi(deger) || deger === 0 ? deger + " ms" : "zaman yok";
}

function degerYaz(deger) {
  return deger === 0 || deger ? String(deger) : "yok";
}

function sayi(deger) {
  return typeof deger === "number" && isFinite(deger);
}

function yuzde(parca, tum) {
  return (parca / tum * 100) + "%";
}

function cip(yazi, sinif) {
  return "<span class=\"cip " + sinif + "\">" + kacis(yazi) + "</span>";
}

function alan(kayit, ad) {
  return kayit && kayit[ad] !== undefined ? kayit[ad] : null;
}

function benzersiz(liste) {
  return liste.filter(function (deger, sira) {
    return liste.indexOf(deger) === sira;
  });
}

function elleMod() {
  canliDurdur();
  gorselDurdur();
  durum.canliKaynak = false;
  durum.gorselMod = null;
  durum.temsil = false;
  durum.uretim = false;
  durum.eski = false;
  durum.baglanti = null;
  durum.kurtarmaNeden = null;
  durum.dogrulamaNeden = null;
  durum.gecmis = null;
}

function canliDegistir() {
  if (canli.acik) {
    canliDurdur();
    notYaz("Canlı izleme durdu. Elle yükleme duruyor.");
    ciz();
    return;
  }
  canli.acik = true;
  document.getElementById("canli-izle").textContent = "Canlı kaydı durdur";
  canliCek();
  canli.zamanlayici = setInterval(canliCek, 2000);
}

function canliDurdur() {
  canli.acik = false;
  if (canli.zamanlayici) {
    clearInterval(canli.zamanlayici);
    canli.zamanlayici = null;
  }
  var dugme = document.getElementById("canli-izle");
  if (dugme) {
    dugme.textContent = "Canlı kaydı izle";
  }
}

function canliCek() {
  fetch("/api/durum", { cache: "no-store" })
    .then(function (yanit) {
      if (!yanit.ok) {
        throw new Error("yok");
      }
      return yanit.json();
    })
    .then(canliUygula)
    .catch(function () {
      durum.baglanti = false;
      notYaz("Bağlantı kesildi. Son başarılı kayıt ekranda duruyor.");
      ciz();
    });
}

function canliUygula(paket) {
  if (durum.kameraCanli) {
    return;
  }
  if (!paket || paket.hata === "kismi_json" || paket.hata === "gercek_cevap_sizintisi") {
    notYaz("Kısmi veya yasak kayıt okunmadı. Ekrandaki son tutarlı kayıt duruyor.");
    return;
  }
  durum.canliKaynak = true;
  durum.gorselMod = null;
  durum.temsil = paket.temsil === true;
  durum.uretim = false;
  durum.baglanti = true;
  durum.eski = paket.eski === true;
  durum.gozlem = paket.gozlem || null;
  durum.karar = paket.karar || null;
  durum.recovery = paket.kurtarma ? paket.kurtarma.mesaj : null;
  durum.kurtarmaNeden = paket.kurtarma ? paket.kurtarma.neden : null;
  durum.inceleme = paket.kurtarma && Array.isArray(paket.kurtarma.inceleme) ? paket.kurtarma.inceleme : [];
  durum.esikAlti = Array.isArray(paket.esik_alti) ? paket.esik_alti : [];
  durum.dogrulama = paket.dogrulama ? paket.dogrulama.mesaj : null;
  durum.gecmis = Array.isArray(paket.gecmis) ? paket.gecmis : [];
  durum.dogrulamaNeden = paket.dogrulama ? paket.dogrulama.neden : null;
  if (paket.uyari === "oturum_farkli" || paket.uyari === "karar_noktasi_farkli") {
    notYaz("Oturum veya karar noktası aynı değil. Ekran bunları birleştirmez.");
  } else if (paket.uyari === "kronoloji") {
    notYaz("Zaman sırası tutmuyor. Kayıt birleştirilmiş sonuç sayılmaz.");
  } else if (paket.uyari === "kayit_yok") {
    notYaz("Canlı kayıt klasöründe mesaj yok.");
  } else if (paket.eski) {
    notYaz("Eski kayıt. Yeni kayıt gelmedi.");
  } else if (tespitVar(paket.gozlem)) {
    notYaz("Kayıttaki tespit ve güven skorları gösteriliyor. Sunucu bu istekte yeni model çalıştırmadı.");
  } else if (paket.temsil) {
    notYaz("Temsilî çalışma kaydı. Canlı çıkarım yapılmadı.");
  } else {
    notYaz("Yerel kayıt güncellendi. Çıkarım yapılmadı.");
  }
  if (!durum.recete) {
    fetch("/configs/assembly_recipe.json", { cache: "no-store" })
      .then(function (yanit) {
        if (!yanit.ok) {
          throw new Error("yok");
        }
        return yanit.json();
      })
      .then(function (recete) {
        if (durum.canliKaynak && !durum.recete) {
          durum.recete = recete;
          ciz();
        }
      })
      .catch(function () {});
  }
  ciz();
}

function tespitVar(gozlem) {
  return !!gozlem && (gozlem.parts || []).some(function (parca) {
    return sayi(parca.confidence);
  });
}

function incelemeYazi() {
  var kayitlar = durum.inceleme || [];
  if (!kayitlar.length) {
    return "";
  }
  return " Ek gözlem gerekir: " + kayitlar.map(function (kayit) {
    return parcaKimlikYaz(kayit.part_id) + " için INSPECT. " + (kayit.gerekce || "");
  }).join(" ");
}

function kurtarmaBosMetin() {
  if (durum.kurtarmaNeden) {
    return "Recovery mesajı yok. Neden: " + nedenYaz(durum.kurtarmaNeden) + incelemeYazi();
  }
    return "MCRA düzeltme adımı yok. Bu, fiziksel yolun bulunamadığı anlamına gelmez. Arama sınırı Recovery şemasına yazılmaz.";
}

function nedenYaz(kod) {
  if (kod === "arama_siniri") {
    return "arama sınırı. Bu, fiziksel yolun bulunamadığı anlamına gelmez.";
  }
  if (kod === "kanit_bekleniyor") {
    return "yeni kanıt bekleniyor. Plan uygulanmış düzeltme değildir.";
  }
  if (kod === "uretim_kapisi") {
    return "üretim kapısı kapalı.";
  }
  if (kod === "ulasilamaz") {
    return "ulaşılamaz. Belirsiz veya kapalı parça varken plan kurulmadı.";
  }
  if (kod === "unknown_hedef") {
    return "hedef belirsiz. UNKNOWN parça için plan yazılmaz.";
  }
  if (kod === "e03_kanit_yok") {
    return "sıra kanıtı yok.";
  }
  if (kod === "e04_kanit_yok") {
    return "kapatma kanıtı yok.";
  }
  if (kod === "belirsiz") {
    return "montaj durumu belirsiz.";
  }
  if (kod === "plan_yok") {
    return "Yeniden kontrol yapıldı. Doğrulanacak plan yok. Aynı görüntü ikinci kanıt sayılmaz.";
  }
  if (kod === "kronoloji_yok") {
    return "doğrulama için sonraki karar noktası yok.";
  }
  if (kod === "zaman_sirasi") {
    return "yeni gözlem, düzeltmeden önceki kayıttan sonra değil.";
  }
  if (kod === "eski_gozlem") {
    return "yeni gözlem yok. Aynı görüntü ikinci kanıt sayılmaz.";
  }
  if (kod === "hedef_zaten") {
    return "hedef durum zaten sağlanmış. Bu, fiziksel montajın doğrulandığı anlamına gelmez.";
  }
  if (kod === "plan") {
    return "plan bulundu. Uygulanmış düzeltme değildir.";
  }
  if (kod === "erisim_belirsiz") {
    return "erişim belirsiz. Engelleyen parçanın durumu görülmeden plan yazılmaz.";
  }
  return String(kod);
}

function notYaz(yazi) {
  document.getElementById("yukleme-notu").textContent = yazi;
}

function kacis(yazi) {
  return String(yazi)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}
