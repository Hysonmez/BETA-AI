(function () {
  var kartlar = [];
  var suzgec = "tumu";

  function yazi(metin) {
    return document.createTextNode(metin);
  }

  function meta(hedef, etiket, deger) {
    var p = document.createElement("p");
    p.className = "demo-meta";
    var kalin = document.createElement("strong");
    kalin.appendChild(yazi(etiket + ": "));
    p.appendChild(kalin);
    p.appendChild(yazi(deger));
    hedef.appendChild(p);
  }

  function ciz(kart, katman, goruntu) {
    function yerlestir() {
      var en = goruntu.naturalWidth || kart.genislik || 1;
      var boy = goruntu.naturalHeight || kart.yukseklik || 1;
      katman.replaceChildren();
      kart.yolo.forEach(function (aday) {
        var kutu = document.createElement("span");
        kutu.className = aday.guven < 0.5 ? "demo-kutu dusuk" : "demo-kutu";
        kutu.style.left = (aday.kutu[0] / en * 100) + "%";
        kutu.style.top = (aday.kutu[1] / boy * 100) + "%";
        kutu.style.width = ((aday.kutu[2] - aday.kutu[0]) / en * 100) + "%";
        kutu.style.height = ((aday.kutu[3] - aday.kutu[1]) / boy * 100) + "%";
        katman.appendChild(kutu);
      });
    }
    if (goruntu.complete && goruntu.naturalWidth) {
      yerlestir();
    } else {
      goruntu.onload = yerlestir;
    }
  }

  function goster() {
    var izgara = document.getElementById("galeri-izgara");
    izgara.replaceChildren();
    kartlar.filter(function (kart) {
      if (suzgec === "tumu") {
        return true;
      }
      if (suzgec === "egitim") {
        return kart.bolum === "egitim";
      }
      if (suzgec === "test") {
        return kart.bolum === "test";
      }
      return kart.uygunluk.kod === suzgec;
    }).forEach(function (kart) {
      var kartEleman = document.createElement("article");
      kartEleman.className = "demo-kart";
      var onizleme = document.createElement("div");
      onizleme.className = "demo-onizleme";
      var goruntu = document.createElement("img");
      goruntu.alt = kart.dosya;
      goruntu.src = "/api/goruntu?yol=" + encodeURIComponent(kart.yol);
      var katman = document.createElement("div");
      onizleme.appendChild(goruntu);
      onizleme.appendChild(katman);
      kartEleman.appendChild(onizleme);
      ciz(kart, katman, goruntu);
      meta(kartEleman, "Dosya", kart.dosya);
      meta(kartEleman, "Kaynak ailesi", kart.aile);
      meta(kartEleman, "YOLO", kart.yolo.length ? kart.yolo.map(function (aday) {
        return aday.sinif + " " + aday.guven;
      }).join(", ") : "kutu yok");
      meta(kartEleman, "Güven", kart.yolo.length ? kart.yolo.map(function (aday) {
        return String(aday.guven);
      }).join(", ") : "yok");
      meta(kartEleman, "Görünmeyen", kart.gorunmeyen.length ? kart.gorunmeyen.join(", ") + " · " + kart.gorunmeyen_anlam : "beş sınıf da kutulandı");
      meta(kartEleman, "Senaryo uygunluğu", kart.uygunluk.metin);
      meta(kartEleman, "Bağımsızlık", kart.bagimsizlik.neden.join(" "));
      izgara.appendChild(kartEleman);
    });
  }

  function filtre() {
    var cubuk = document.getElementById("galeri-filtre");
    [
      ["tumu", "Tümü"],
      ["test", "Test"],
      ["egitim", "Eğitim kaynağı"],
      ["kolaj", "Kolaj"],
      ["tek_parca", "Tek parça"],
      ["video_kare", "Video"],
      ["ayri_parca", "Ayrı parçalar"]
    ].forEach(function (secenek) {
      var dugme = document.createElement("button");
      dugme.type = "button";
      dugme.appendChild(yazi(secenek[1]));
      dugme.addEventListener("click", function () {
        suzgec = secenek[0];
        goster();
      });
      cubuk.appendChild(dugme);
    });
  }

  fetch("/ui/galeri.json", { cache: "no-store" })
    .then(function (yanit) {
      if (!yanit.ok) {
        throw new Error("yok");
      }
      return yanit.json();
    })
    .then(function (galeri) {
      kartlar = galeri.kart;
      document.getElementById("galeri-ozet").textContent = galeri.kare + " test görseli ve eğitim sahne örnekleri. Uygun montaj senaryosu: " + galeri.uygun_senaryo + ". Görünmeyen parça eksik kabul edilmez. min_conf 0.5.";
      filtre();
      goster();
    })
    .catch(function () {
      document.getElementById("galeri-ozet").textContent = "Galeri kaydı yok.";
    });
}());
