(function () {
  var oturum = null;
  var secilen = 0;
  var NEDEN = {
    basari: "Yeni görüntüler düzeltme hedefiyle uyumlu.",
    hata_suruyor: "Hata yeni görüntüde de duruyor. Düzeltme tamamlanmadı.",
    unknown: "Parça durumu belirsiz. Eksik kanıt başarı sayılmaz.",
    eski_karar_noktasi: "Bu kare planın kendi anı. Doğrulama sonraki görüntüde yapılır.",
    bu_kare_plan_noktasi: "Plan bu karede oluştu. Doğrulama sonucu henüz yok.",
    plan_yok: "Bu karede uygulanacak plan yok.",
    sira_kaniti_yok: "Sökme ve takma adımlarının ayrı görüntüleri eksik.",
    oturum_kapandi: "Kapak kapatma olayı oturumu bitirdi. Bu kare yeniden kontrol değildir.",
    belirsiz: "Bu karede kurtarma planı oluşmadı."
  };
  var DURUM = {
    bos: "boş",
    dolu: "dolu",
    yetersiz: "belirsiz",
    ortulu: "örtülü",
    bulanik: "bulanık"
  };
  var OLAY = {
    OBSERVE: "gözlem",
    INSTALL: "takma",
    REMOVE: "sökme",
    CHANGE: "değiştirme",
    CLOSE: "yazılım oturumunu kapatma",
    RECHECK: "yeniden kontrol"
  };
  var PLAN = {
    PLAN_FOUND: "plan bulundu",
    NO_VALID_PLAN: "geçerli plan yok",
    NOT_REQUIRED: "plan gerekmedi"
  };
  var GORUNUR = {
    VISIBLE: "görünür",
    OCCLUDED: "örtülü",
    UNKNOWN: "belirsiz"
  };
  var MONTAJ = {
    FULL: "tam",
    PARTIAL: "kısmi",
    MISSING: "eksik",
    UNKNOWN: "belirsiz"
  };

  function acikla(kod) {
    var ek = {
      plan: "Düzeltme adımları hazır.",
      belirsiz: "Bu karede kurtarma planı oluşmadı.",
      uretim_kapisi: "Üretim reçetesi doğrulanmadığı için plan kurulamaz.",
      unknown_hedef: "Hedef parça durumu belirsiz. Plan kurulmadı.",
      erisim_belirsiz: "Erişim belirsiz. Plan kurulmadı.",
      e03_kanit_yok: "Sıra kanıtı yok.",
      e04_kanit_yok: "Kapatma kanıtı yok.",
      ulasilamaz: "Bu durumdan geçerli düzeltme bulunamadı.",
      hedef_zaten: "Hedef durum zaten sağlanmış.",
      sira_kaniti_yok: "Sökme ve takma adımlarının ayrı görüntüleri eksik.",
      kapatma_kaniti_yok: "Kapak kapatma kanıtı yok.",
      yolo_kutu_roi_bos: "Kutu ile yuva ölçümü çelişiyor. Durum belirsiz bırakıldı."
    };
    return NEDEN[kod] || ek[kod] || kod || "yok";
  }

  function olayYazi(kod) {
    return OLAY[kod] || kod || "yok";
  }

  function islemYazi(kod) {
    if (kod === "CLOSE") {
      return "kapatma";
    }
    return OLAY[kod] || kod || "yok";
  }

  function planYazi(kod) {
    return PLAN[kod] || kod || "yok";
  }

  function gorunurYazi(kod) {
    return GORUNUR[kod] || kod || "yok";
  }

  function montajYazi(kod) {
    return MONTAJ[kod] || kod || "yok";
  }

  function yazi(metin) {
    return document.createTextNode(metin);
  }

  function satir(hedef, metin) {
    var p = document.createElement("p");
    p.className = "demo-meta";
    p.appendChild(yazi(metin));
    hedef.appendChild(p);
  }

  function kutular(kare) {
    var katman = document.getElementById("demo-kutular");
    var goruntu = document.getElementById("demo-goruntu");
    katman.replaceChildren();
    function ciz() {
      var en = goruntu.naturalWidth || 1;
      var boy = goruntu.naturalHeight || 1;
      (kare.yolo || []).forEach(function (aday) {
        var kutu = document.createElement("span");
        kutu.className = "demo-kutu";
        kutu.style.left = (aday.kutu[0] / en * 100) + "%";
        kutu.style.top = (aday.kutu[1] / boy * 100) + "%";
        kutu.style.width = ((aday.kutu[2] - aday.kutu[0]) / en * 100) + "%";
        kutu.style.height = ((aday.kutu[3] - aday.kutu[1]) / boy * 100) + "%";
        kutu.appendChild(yazi(aday.sinif + " " + aday.guven));
        katman.appendChild(kutu);
      });
      if (kare.roi && kare.roi.length === 4) {
        var roi = document.createElement("span");
        roi.className = "demo-kutu demo-roi";
        roi.style.left = (kare.roi[0] / en * 100) + "%";
        roi.style.top = (kare.roi[1] / boy * 100) + "%";
        roi.style.width = (kare.roi[2] / en * 100) + "%";
        roi.style.height = (kare.roi[3] / boy * 100) + "%";
        roi.appendChild(yazi("ROI " + (kare.yuva && kare.yuva.durum ? (DURUM[kare.yuva.durum] || kare.yuva.durum) : "")));
        katman.appendChild(roi);
      }
    }
    if (goruntu.complete && goruntu.naturalWidth) {
      ciz();
    } else {
      goruntu.onload = ciz;
    }
  }

  function goster(kare) {
    var goruntu = document.getElementById("demo-goruntu");
    goruntu.alt = kare.dosya;
    goruntu.src = "/api/goruntu?yol=" + encodeURIComponent(kare.yol);
    kutular(kare);
    var yolo = document.getElementById("demo-yolo");
    var roi = document.getElementById("demo-roi");
    var karar = document.getElementById("demo-karar");
    var plan = document.getElementById("demo-plan");
    yolo.replaceChildren();
    roi.replaceChildren();
    karar.replaceChildren();
    plan.replaceChildren();
    if (!kare.yolo.length) {
      satir(yolo, "Bu karede 0.5 eşiğinde kutu yok.");
    }
    kare.yolo.forEach(function (aday) {
      satir(yolo, aday.sinif + " · güven " + aday.guven);
    });
    (kare.gozlem || []).forEach(function (parca) {
      var guven = parca.confidence === null || parca.confidence === undefined ? "güven yok" : parca.confidence;
      satir(yolo, parca.part_id + " · " + gorunurYazi(parca.visibility) + " · " + guven + " · " + montajYazi(parca.assembly_state));
    });
    satir(roi, "Durum: " + (DURUM[kare.yuva.durum] || kare.yuva.durum || "yok"));
    satir(roi, "Gerekçe: " + (kare.yuva.gerekce || "yok"));
    satir(roi, "Yöntem: " + (kare.yuva.yontem || "yok") + " · skor " + kare.yuva.skor + " · eşik " + kare.yuva.esik);
    if (kare.yuva.celiski) {
      satir(roi, "Çelişki: " + acikla(kare.yuva.celiski));
    }
    var talepKutu = document.getElementById("demo-talep");
    var istek = kare.gozlem_talebi;
    if (talepKutu) {
      talepKutu.textContent = istek && istek.mesaj
        ? ((istek.tekrar ? "Gözlem talebi sürüyor: " : "Gözlem talebi: ") + istek.mesaj + " Hata kodu ve plan değildir.")
        : "Gözlem talebi: yok";
    }
    satir(karar, "Karar noktası " + kare.karar_noktasi);
    satir(karar, "E01: " + (kare.e01.length ? kare.e01.join(", ") : "yok"));
    satir(karar, "Hata kodu: " + (kare.hata.length ? kare.hata.join(", ") : "yok"));
    (kare.aciklama || []).forEach(function (metin) {
      satir(karar, metin);
    });
    (kare.parca || []).forEach(function (parca) {
      satir(karar, parca.part_id + " · " + montajYazi(parca.assembly_state) + " · " + gorunurYazi(parca.visibility));
    });
    satir(plan, "Olay: " + olayYazi(kare.olay));
    satir(plan, "Plan: " + planYazi(kare.plan) + " · " + acikla(kare.plan_neden));
    (kare.adimlar || []).forEach(function (adim) {
      satir(plan, adim.step + ". " + islemYazi(adim.action) + " " + (adim.part_id || adim.region_id || ""));
    });
    satir(plan, "Bu karenin olayı: " + olayYazi(kare.olay));
    satir(plan, "Bu ana kadar doğrulama: " + (kare.verify || "yok") + " · " + acikla(kare.verify_neden));
    satir(plan, "Gerçek başarı: " + (kare.gercek_basari ? "evet" : "hayır"));
    document.getElementById("demo-uyari").textContent = oturum.uyari + " Bu kareye kadar doğrulama: " + (kare.verify || "yok") + " / " + acikla(kare.verify_neden);
    ozetYaz(kare);
  }

  function ramYazi(bayt) {
    if (bayt === null || bayt === undefined) {
      return "yok";
    }
    return (bayt / (1024 * 1024)).toFixed(1) + " MiB";
  }

  function ozetYaz(kare) {
    var donanim = (oturum && oturum.donanim) || {};
    var olcum = (oturum && oturum.olcum) || {};
    document.getElementById("demo-model").textContent = "Aktif model: " + (donanim.model || oturum.cikarim || "V20 CPU ONNX");
    document.getElementById("demo-donanim").textContent = "O1 donanım bilgisi: " + (donanim.ekran || "yok");
    document.getElementById("demo-fps").textContent = "FPS: " + (olcum.fps == null ? "yok" : olcum.fps);
    document.getElementById("demo-p95").textContent = "P95: " + (olcum.p95_ms == null ? "yok" : olcum.p95_ms + " ms");
    document.getElementById("demo-ram").textContent = "RAM: " + ramYazi(olcum.ram_bayt);
    document.getElementById("demo-cpu").textContent = "CPU: " + (olcum.cpu_yuzde == null ? "yok" : olcum.cpu_yuzde + " %");
    if (!kare) {
      return;
    }
    document.getElementById("demo-hata").textContent = "Montaj hatası: " + (kare.hata && kare.hata.length ? kare.hata.join(", ") : "yok");
    var adim = (kare.adimlar || []).map(function (satirAdim) {
      return satirAdim.step + ". " + islemYazi(satirAdim.action) + " " + (satirAdim.part_id || satirAdim.region_id || "");
    }).join("; ");
    document.getElementById("demo-duzeltme").textContent = "Düzeltme planı: " + planYazi(kare.plan) + (adim ? " · " + adim : "");
    document.getElementById("demo-verify").textContent = "Verify sonucu: " + (kare.verify || "yok") + " · " + acikla(kare.verify_neden);
  }

  function gecmisYaz() {
    var liste = document.getElementById("demo-gecmis");
    liste.replaceChildren();
    oturum.kareler.slice(0, secilen + 1).forEach(function (kare) {
      satir(liste, kare.dosya + " · " + olayYazi(kare.olay) + " · yuva " + (DURUM[kare.yuva.durum] || kare.yuva.durum) + " · hata " + (kare.hata.length ? kare.hata.join(",") : "yok") + " · doğrulama " + (kare.verify || "yok"));
    });
  }

  function oturumAc(ad) {
    document.getElementById("demo-uyari").textContent = "V20 CPU çıkarımı çalışıyor. Sabit sonuç yazılmaz.";
    fetch("/api/pul-demo?ad=" + encodeURIComponent(ad) + "&yenile=1", { cache: "no-store" })
      .then(function (yanit) {
        if (!yanit.ok) {
          throw new Error("yok");
        }
        return yanit.json();
      })
      .then(function (kayit) {
        if (kayit.hata) {
          throw new Error(kayit.hata);
        }
        oturum = kayit;
        var secim = document.getElementById("demo-secim");
        secim.replaceChildren();
        kayit.kareler.forEach(function (kare, indeks) {
          var dugme = document.createElement("button");
          dugme.type = "button";
          dugme.appendChild(yazi(kare.dosya + " · " + olayYazi(kare.olay)));
          dugme.addEventListener("click", function () {
            secilen = indeks;
            goster(kare);
            gecmisYaz();
          });
          secim.appendChild(dugme);
        });
        secilen = 0;
        if (kayit.kareler.length) {
          goster(kayit.kareler[0]);
          gecmisYaz();
        }
      })
      .catch(function () {
        document.getElementById("demo-uyari").textContent = "Çıkarım yapılamadı. Sabit sonuç yazılmaz.";
      });
  }

  fetch("/api/pul-demo", { cache: "no-store" })
    .then(function (yanit) {
      if (!yanit.ok) {
        throw new Error("yok");
      }
      return yanit.json();
    })
    .then(function (kayit) {
      document.getElementById("demo-uyari").textContent = kayit.uyari;
      if (kayit.donanim && kayit.donanim.ekran) {
        document.getElementById("demo-kimlik").textContent = kayit.donanim.ekran;
      }
      oturum = kayit;
      ozetYaz(null);
      var yer = document.getElementById("demo-senaryo");
      kayit.senaryolar.forEach(function (senaryo) {
        var dugme = document.createElement("button");
        dugme.type = "button";
        dugme.appendChild(yazi(senaryo.baslik));
        dugme.addEventListener("click", function () {
          oturumAc(senaryo.ad);
        });
        yer.appendChild(dugme);
      });
    })
    .catch(function () {
      document.getElementById("demo-uyari").textContent = "Demonstrasyon bağlantısı yok. Sabit sonuç yazılmaz.";
    });
}());
