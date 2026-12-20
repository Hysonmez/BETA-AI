"""Masa demosu icin basilacak harita: SWISSIMAGE 2024 (kartta sakli harita 2021 -> baska yil, avantaj yok).

Cikti (demo/): bir A3 yatay sayfa ve ayni haritanin iki A4 dikey yarisi (yan yana yapistirilir = A3 ile ayni).
Olcek 1:2500 (1 cm kagit = 25 m arazi). Harita alani 392 x 265 mm = 980 x 662,5 m.
Bolge secimi (16.12, veriyle): 600 sinav/dogrulama karesinin basari haritasinda ucus alaninin (kenarlardan yarim yer izi iceride)
tamamen basarili oldugu dikdortgen; yerlesim + stadyum + tarla. Sayilar: deney/sonuclar/s5 (G_tidl_son, H_tidl8_*).
Haritanin USTUNE cizgi/yazi konmaz (kamera gorup yaniltici nokta cikarmasin); olcu cizgileri yalniz beyaz kenarda.

Kullanim: .venv/bin/python deney/demo_harita_bas.py
"""
import json, pathlib
from PIL import Image, ImageDraw, ImageFont

Image.MAX_IMAGE_PIXELS = None
KOK = pathlib.Path(__file__).resolve().parent.parent
YIL = "2024"
OLCEK = 2500                     # 1:2500
X0, Y0 = 210.0, 450.0            # harita metresi (sol-ust koseden, y asagi) — kartin harita koordinatlariyla ayni
GEN_MM, YUK_MM = 392.0, 265.0    # basilan harita alani
DPI = 300
MM = DPI / 25.4                  # 1 mm kac piksel
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_K = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def mm(v):
    return int(round(v * MM))


def harita_parcasi():
    yol = KOK / f"veri/harita/swissimage_{YIL}_x2595-2596_y1196-1197_0.25m.jpg"
    bilgi = json.loads(yol.with_suffix(".json").read_text())
    mp = bilgi["m_piksel"]
    gen_m, yuk_m = GEN_MM * OLCEK / 1000, YUK_MM * OLCEK / 1000
    kutu = (round(X0 / mp), round(Y0 / mp), round((X0 + gen_m) / mp), round((Y0 + yuk_m) / mp))
    im = Image.open(yol).convert("RGB").crop(kutu)
    return im.resize((mm(GEN_MM), mm(YUK_MM)), Image.LANCZOS), bilgi, gen_m, yuk_m


def olcu_cizgileri(d, sol, ust, gen_px, x_m0, gen_m, yuk_m, f, x_etiket=True, y_etiket=True):
    """Beyaz kenara 100 m'de bir cizgi + harita metresi (kartin koordinati). Haritanin ustune cizmez."""
    for i in range(int(x_m0 // 100) + 1, int((x_m0 + gen_m) // 100) + 1):
        x = sol + mm((i * 100 - x_m0) * 1000 / OLCEK)
        d.line([(x, ust - mm(3)), (x, ust - mm(0.5))], fill=0, width=3)
        d.line([(x, ust + mm(YUK_MM) + mm(0.5)), (x, ust + mm(YUK_MM) + mm(3))], fill=0, width=3)
        if x_etiket:
            d.text((x, ust - mm(3.5)), f"x {i * 100}", fill=0, font=f, anchor="md")
    for j in range(int(Y0 // 100) + 1, int((Y0 + yuk_m) // 100) + 1):
        y = ust + mm((j * 100 - Y0) * 1000 / OLCEK)
        d.line([(sol - mm(3), y), (sol - mm(0.5), y)], fill=0, width=3)
        d.line([(sol + gen_px + mm(0.5), y), (sol + gen_px + mm(3), y)], fill=0, width=3)
        if y_etiket:
            d.text((sol - mm(3.5), y), f"y {j * 100}", fill=0, font=f, anchor="rm")


def kesim_isaretleri(d, sol, ust, gen, yuk):
    for x in (sol, sol + gen):
        for y in (ust, ust + yuk):
            dy = -1 if y == ust else 1
            dx = -1 if x == sol else 1
            d.line([(x, y + dy * mm(1)), (x, y + dy * mm(6))], fill=0, width=2)
            d.line([(x + dx * mm(1), y), (x + dx * mm(6), y)], fill=0, width=2)


def alt_bilgi(d, sol, y, f, fk, ek=""):
    d.text((sol, y), "Şahin — T3 Gemstone Challenge · GNSS'siz görsel konum · masa demosu haritası", fill=0, font=fk)
    d.text((sol, y + mm(5)), f"Görüntü: SWISSIMAGE {YIL} © swisstopo  ·  Kartta saklı harita: 2021 (başka yıl)  ·  "
                             f"Ölçek 1:{OLCEK} (1 cm = {OLCEK // 100} m)  ·  Kenardaki sayılar: kartın harita metresi{ek}",
           fill=0, font=f)
    # 10 cm denetim cizgisi + olcek cubugu
    y2 = y + mm(12)
    d.text((sol, y2 - mm(1)), "Yazdırırken GERÇEK BOYUT / %100 seçin. Bu çizgi cetvelle 10 cm olmalı:", fill=0, font=f, anchor="lb")
    x1 = sol + mm(118)
    d.line([(x1, y2 - mm(1.5)), (x1 + mm(100), y2 - mm(1.5))], fill=0, width=5)
    for x in (x1, x1 + mm(100)):
        d.line([(x, y2 - mm(3.5)), (x, y2 + mm(0.5))], fill=0, width=5)
    d.text((x1 + mm(102), y2 - mm(1)), f"(= {100 * OLCEK // 1000} m arazi)", fill=0, font=f, anchor="lb")


def sayfa_a3(harita, gen_m, yuk_m):
    W, H = mm(420), mm(297)
    s = Image.new("RGB", (W, H), "white")
    sol, ust = mm((420 - GEN_MM) / 2), mm(14)
    s.paste(harita, (sol, ust))
    d = ImageDraw.Draw(s)
    f, fk = ImageFont.truetype(FONT, mm(2.6)), ImageFont.truetype(FONT_K, mm(3.0))
    olcu_cizgileri(d, sol, ust, harita.width, X0, gen_m, yuk_m, f)
    d.text((sol + harita.width + mm(4), ust + mm(2)), "K", fill=0, font=fk, anchor="mt")
    d.line([(sol + harita.width + mm(4), ust + mm(6)), (sol + harita.width + mm(4), ust + mm(16))], fill=0, width=4)
    d.polygon([(sol + harita.width + mm(4), ust + mm(5)), (sol + harita.width + mm(2.5), ust + mm(8.5)),
               (sol + harita.width + mm(5.5), ust + mm(8.5))], fill=0)
    alt_bilgi(d, sol, ust + harita.height + mm(5), f, fk)
    return s


def sayfa_a4(yarim, sira, x_m0, gen_m, yuk_m):
    W, H = mm(210), mm(297)
    s = Image.new("RGB", (W, H), "white")
    sol, ust = mm((210 - GEN_MM / 2) / 2), mm(14)
    s.paste(yarim, (sol, ust))
    d = ImageDraw.Draw(s)
    f, fk = ImageFont.truetype(FONT, mm(2.4)), ImageFont.truetype(FONT_K, mm(2.8))
    olcu_cizgileri(d, sol, ust, yarim.width, x_m0, gen_m, yuk_m, f, y_etiket=(sira == "SOL"))
    kesim_isaretleri(d, sol, ust, yarim.width, yarim.height)
    y = ust + yarim.height + mm(5)
    d.text((sol, y), f"{sira} YARI ({'1' if sira == 'SOL' else '2'}/2) — Şahin · T3 Gemstone demo haritası · "
                     f"SWISSIMAGE {YIL} © swisstopo · 1:{OLCEK}", fill=0, font=fk)
    kenar = "SAĞ" if sira == "SOL" else "SOL"
    d.text((sol, y + mm(5)), f"Haritanın {kenar} kenarını köşe işaretlerinden tam çizgisinde kesin; iki yarıyı boşluksuz", fill=0, font=f)
    d.text((sol, y + mm(9)), "yan yana koyup arkadan bantlayın (resim kenarları birebir devam eder).", fill=0, font=f)
    y2 = y + mm(18)
    d.text((sol, y2), "Gerçek boyut / %100 basın. Bu çizgi 10 cm olmalı:", fill=0, font=f, anchor="lb")
    x1 = sol + mm(72)
    d.line([(x1, y2 - mm(1)), (x1 + mm(100), y2 - mm(1))], fill=0, width=5)
    for x in (x1, x1 + mm(100)):
        d.line([(x, y2 - mm(3)), (x, y2 + mm(1))], fill=0, width=5)
    return s


def main():
    harita, bilgi, gen_m, yuk_m = harita_parcasi()
    cikti = KOK / "demo"
    cikti.mkdir(exist_ok=True)
    a3 = sayfa_a3(harita, gen_m, yuk_m)
    a3.save(cikti / "demo_harita_A3.pdf", resolution=DPI, quality=92)
    yari = harita.width // 2
    sol_y = harita.crop((0, 0, yari, harita.height))
    sag_y = harita.crop((yari, 0, harita.width, harita.height))
    xm_orta = X0 + gen_m / 2
    p1 = sayfa_a4(sol_y, "SOL", X0, gen_m / 2, yuk_m)
    p2 = sayfa_a4(sag_y, "SAĞ", xm_orta, gen_m / 2, yuk_m)
    p1.save(cikti / "demo_harita_2xA4.pdf", resolution=DPI, quality=92, save_all=True, append_images=[p2])
    # programin okuyacagi bilgi: basili alanin harita metresi
    (cikti / "demo_harita.json").write_text(json.dumps({
        "yil": YIL, "olcek": OLCEK, "x0_m": X0, "y0_m": Y0, "gen_m": gen_m, "yuk_m": yuk_m,
        "gen_mm": GEN_MM, "yuk_mm": YUK_MM, "atif": bilgi["atif"],
        "sol_ust_lv95": [bilgi["sol_ust_lv95"][0] + X0, bilgi["sol_ust_lv95"][1] - Y0]}, indent=1, ensure_ascii=False))
    print("yazildi:", *sorted(p.name for p in cikti.iterdir()))


if __name__ == "__main__":
    main()
