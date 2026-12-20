"""Gelidonya Sera — T3 Gemstone O1 çevrimdışı ana program.

    python3 ana.py                    # ayarlar.yaml ile
    python3 ana.py --simulasyon       # sensör olmadan deneme

Döngü: sensörleri oku → kaydet → ısıtıcı kararı (her ölçümde) → don tahmini (5 dakikada bir) → OLED + panel.
İnternet hiçbir adımda kullanılmaz.
"""
from __future__ import annotations

import argparse
import signal
import threading
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import yaml

import karar
import sensorler
from ekran import Oled
from kayit import Kayit
from panel import baslat

KOK = Path(__file__).resolve().parent


def ayar_yukle(yol: Path) -> dict:
    return yaml.safe_load(yol.read_text(encoding="utf-8"))


def main(argv=None):
    a = argparse.ArgumentParser()
    a.add_argument("--ayar", default=str(KOK / "ayarlar.yaml"))
    a.add_argument("--simulasyon", action="store_true")
    a.add_argument("--port", type=int)
    a.add_argument("--demo", action="store_true", help="gerçek bir don gecesini hızlandırılmış oynat (sunum)")
    arg = a.parse_args(argv)
    ayar = ayar_yukle(Path(arg.ayar))
    if arg.simulasyon:
        ayar["simulasyon"] = True
    if arg.demo:
        ayar["demo"] = True
    urun = ayar["urunler"][ayar["urun"]]
    isitma, tah = ayar["isitma"], ayar["tahmin"]
    acilis = isitma["maket_esik_c"] if isitma.get("maket_esik_c") is not None \
        else urun["don_esik_c"] + isitma["acilis_payi_c"]

    cihaz = sensorler.olustur(ayar)
    kayit = Kayit()
    tahminci = karar.Tahminci(ek=ayar.get("model_ek", ""))
    oled = Oled(cihaz.i2c_bus(), ayar["i2c"]["oled"])
    kilit = threading.Lock()
    demo = None
    if ayar.get("demo"):
        from demo import Demo
        demo_urun = ayar["urunler"][ayar.get("demo_urun", "biber")]
        demo = Demo(demo_urun["don_esik_c"], tah["temkin_payi_c"], tah["takip_payi_c"], ayar.get("demo_adim_sn", 5))
    durum = {"olcum": sensorler.Olcum(None, None, None, None), "tahmin": karar.Tahmin(),
             "isitici": karar.IsiticiDurumu(), "zaman": None}

    def panel_durumu():
        with kilit:
            o, t, i = durum["olcum"], durum["tahmin"], durum["isitici"]
            z = durum["zaman"]
        return {"sera_adi": ayar["sera_adi"], "urun": ayar["urun"], "zaman": z.strftime("%d.%m.%Y %H:%M:%S") if z else "",
                "olcum": asdict(o), "tahmin": asdict(t), "isitici": asdict(i), "acilis_c": acilis,
                "sulama": o.toprak_yuzde is not None and o.toprak_yuzde < ayar["toprak_nemi_esik_yuzde"],
                "gecmis": kayit.son_saatler(30), "olaylar": kayit.son_olaylar(15),
                "demo": demo.oku() if demo else None,
                "esik_c": demo.esik if demo else urun["don_esik_c"]}

    baslat(arg.port or ayar["panel"]["port"], panel_durumu)
    kayit.olay_ekle("sistem", f"Başladı ({'simülasyon' if ayar.get('simulasyon') else 'donanım'}); "
                              f"ısıtıcı açılış eşiği {acilis:.1f} °C")
    print(f"Panel: http://0.0.0.0:{arg.port or ayar['panel']['port']}  ·  ısıtıcı açılış {acilis:.1f} °C")

    calisiyor = {"evet": True}

    def dur(*_):
        calisiyor["evet"] = False
    signal.signal(signal.SIGTERM, dur)
    signal.signal(signal.SIGINT, dur)

    son_tahmin, son_seviye, son_sulama = 0.0, None, False
    isitici = karar.IsiticiDurumu()
    sayac = 0
    try:
        while calisiyor["evet"]:
            simdi = datetime.now()
            o = cihaz.olc()
            acil = sensorler.acil_dugme_basili(ayar.get("acil_dugme_gpio"))
            yeni = karar.isitici_karari(isitici, o.sicaklik_c, acilis, isitma["kapanis_farki_c"],
                                        isitma["guvenlik_ust_c"], acil, cihaz.role_var)
            cihaz.role(yeni.acik)                       # her ölçümde tekrar gönder (röle reset atarsa toparlar)
            if yeni.acik != isitici.acik:
                kayit.olay_ekle("isitici", ("Isıtıcı AÇILDI: " if yeni.acik else "Isıtıcı kapandı: ") + yeni.neden)
            isitici = yeni

            if time.time() - son_tahmin > 300 or son_seviye is None:
                gecmis = kayit.son_saatler(30)
                zt = [r[0] for r in gecmis if r[1] is not None]
                tt = [r[1] for r in gecmis if r[1] is not None]
                t = tahminci.tahmin(zt, tt, urun["don_esik_c"], tah["temkin_payi_c"], tah["takip_payi_c"])
                if t.seviye != son_seviye and t.seviye in ("onlem", "takip"):
                    kayit.olay_ekle("uyari", t.mesaj)
                son_seviye, son_tahmin = t.seviye, time.time()
                with kilit:
                    durum["tahmin"] = t

            sulama = o.toprak_yuzde is not None and o.toprak_yuzde < ayar["toprak_nemi_esik_yuzde"]
            if sulama and not son_sulama:
                kayit.olay_ekle("sulama", f"Toprak nemi %{o.toprak_yuzde:.0f}, eşiğin "
                                          f"(%{ayar['toprak_nemi_esik_yuzde']}) altında. Sulama gerekiyor.")
            son_sulama = sulama

            kayit.olcum_ekle(simdi, o, isitici.acik, durum["tahmin"].seviye)
            with kilit:
                durum.update(olcum=o, isitici=isitici, zaman=simdi)
            seviye_yazi = {"onlem": "DON: ONLEM AL", "takip": "Don: takip", "yok": "Don riski yok"}.get(
                durum["tahmin"].seviye, "Veri birikiyor")
            oled.goster([f"GELIDONYA  {simdi:%H:%M}",
                         f"Ic {o.sicaklik_c if o.sicaklik_c is not None else '--'}C  %{o.nem_yuzde or '--'}",
                         f"Toprak %{o.toprak_yuzde if o.toprak_yuzde is not None else '--'}",
                         f"Isitici {'ACIK' if isitici.acik else 'kapali'}",
                         seviye_yazi, f"Esik {acilis:.1f}C"])
            sayac += 1
            if sayac % 8640 == 0:
                kayit.temizle()
            time.sleep(ayar["olcum_araligi_sn"])
    finally:
        cihaz.role(False)                               # program kapanırken ısıtıcıyı güvenli konuma al
        kayit.olay_ekle("sistem", "Durduruldu; ısıtıcı kapatıldı.")


if __name__ == "__main__":
    main()
