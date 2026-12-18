"""Kart tarafı: 127.0.0.1'de JPEG kare alır, modeli çalıştırır, kutuları JSON olarak aynı bağlantıdan döndürür.

Kullanım (kartta):  python3 alici.py --model-dizini model [--port 19000] [--esik 0.3] [--saglayici otomatik|tidl|cpu]
Çıkarım kodu takim_klasoru/src/degerlendir.py ile aynıdır (--src ile yeri verilir).
Bağlantı biçimi, iki yönde de: 4 bayt uzunluk (big-endian) + içerik. Gidiş = JPEG, dönüş = JSON.
Yalnız bu makineden (SSH -L tüneliyle) ulaşılır; dışarıya port açmaz.
"""
import argparse, json, socket, struct, sys, time
from pathlib import Path

EN_BUYUK = 4 * 1024 * 1024  # bir karenin üst sınırı


def tam_oku(s, n):
    b = bytearray()
    while len(b) < n:
        p = s.recv(n - len(b))
        if not p:
            return None
        b += p
    return bytes(b)


def paket_oku(s):
    u = tam_oku(s, 4)
    if u is None:
        return None
    n = struct.unpack(">I", u)[0]
    if not 0 < n <= EN_BUYUK:
        raise ValueError(f"geçersiz paket boyu: {n}")
    return tam_oku(s, n)


def paket_yaz(s, b):
    s.sendall(struct.pack(">I", len(b)) + b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dizini", type=Path, default=Path("model"))
    ap.add_argument("--src", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--port", type=int, default=19000)
    ap.add_argument("--esik", type=float)
    ap.add_argument("--saglayici", choices=["otomatik", "tidl", "cpu"], default="otomatik")
    a = ap.parse_args()
    sys.path.insert(0, str(a.src))
    import cv2, numpy as np, degerlendir as D

    b = dict(D.VARSAYILAN)
    f = a.model_dizini / "model_bilgisi.json"
    if f.exists():
        b.update(json.loads(f.read_text(encoding="utf-8")))
    esik = b["skor_esigi"] if a.esik is None else a.esik
    o, sag = D.oturum_ac(a.model_dizini, a.saglayici)
    gi = o.get_inputs()[0].name
    x, _ = D.on_isle(np.zeros((*b["giris"], 3), np.uint8), b)
    for _ in range(3):
        o.run(None, {gi: x})

    def isle(jpeg):
        t0 = time.perf_counter()
        bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            return {"hata": "JPEG çözülemedi"}
        x, don = D.on_isle(bgr[..., ::-1], b)
        t1 = time.perf_counter(); c = o.run(None, {gi: x}); t2 = time.perf_counter()
        d = D.ciktiyi_coz(c, b)
        d = D.asil_olcege(d[(d[:, 5] == b["dron_sinifi"]) & (d[:, 4] >= esik)], don)
        return {"kutular": [[round(float(v), 3) for v in r[:5]] for r in d], "boy": [don[4], don[5]],
                "ag_ms": round((t2 - t1) * 1e3, 2), "toplam_ms": round((time.perf_counter() - t0) * 1e3, 2), "saglayici": sag}

    s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("127.0.0.1", a.port)); s.listen(1)
    print(f"hazır: 127.0.0.1:{a.port}, sağlayıcı={sag}, eşik={esik}", flush=True)
    while True:
        c, _ = s.accept(); c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1); n = 0
        try:
            while (p := paket_oku(c)) is not None:
                paket_yaz(c, json.dumps(isle(p)).encode()); n += 1
        except (OSError, ValueError) as e:
            print("bağlantı hatası:", e, flush=True)
        finally:
            c.close(); print(f"bağlantı kapandı, {n} kare", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
