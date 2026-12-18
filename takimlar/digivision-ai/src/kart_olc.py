"""Kart üzerinde hız ölçümü: hızlandırıcının nasıl kullanıldığını sayılarla gösterir.

Ölçülenler (her biri ısınmadan sonra, n tekrar ortalaması ve p95):
  1. Yalnız model (session.run): C7x_1 ve C7x_2 ayrı ayrı.
  2. İki C7x paralel (iki oturum, iki iş parçacığı): saniyedeki çıkarım sayısı.
  3. Canlı kip uçtan uca, aşamalara bölünmüş: ön işleme / hızlandırıcı / kod çözme+NMS.
  4. Hassas kip (tam kare + 2x2): tek C7x ile ve iki C7x ile.
  5. Çok ölçekli hassas kip (tam kare + 2x2 + 3x3), iki C7x.
  6. Varsa uint8 girişli model ile aynı ölçümler (float dönüşümü A53'ten kalkınca kazanç).
Kullanım (kartta, takım klasöründen):
  sudo bash -c 'source /opt/t3-edgeai-env && python3 src/kart_olc.py --model model/m.onnx \
      --artifacts model/artifacts --goruntu test-seti/goruntuler --cikti kart_olcum.json'
"""
import argparse
import json
import os
import sys
import threading
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tespit import Tespitci, sinif_nms  # noqa: E402
import goruntu  # noqa: E402


def istatistik(sureler):
    a = np.array(sureler)
    return {'ort_ms': round(float(a.mean()), 2), 'p95_ms': round(float(np.percentile(a, 95)), 2),
            'min_ms': round(float(a.min()), 2)}


def olc(f, n, isinma=3):
    for _ in range(isinma):
        f()
    s = []
    for _ in range(n):
        t = time.perf_counter(); f(); s.append((time.perf_counter() - t) * 1000)
    return istatistik(s)


def model_olc(etiket, model, artifacts, resimler, n, sonuc):
    print(f'\n=== {etiket} ===', flush=True)
    r = {}
    # 1. Çekirdek başına yalnız model
    tekler = {}
    for c in (1, 2):
        try:
            d = Tespitci(model, artifacts, tidl=True, cekirdekler=[c])
            x, _ = d._on_isle(resimler[0])
            tekler[c] = d
            r[f'model_C7x_{c}'] = olc(lambda: d._calistir(x), n)
            print(f'yalnız model C7x_{c}: {r[f"model_C7x_{c}"]}', flush=True)
        except Exception as e:  # ikinci çekirdek açılamazsa raporla, devam et
            r[f'model_C7x_{c}_hata'] = str(e)[:200]
            print(f'C7x_{c} açılamadı: {e}', flush=True)
    arka = next(iter(tekler.values())).arka if tekler else '?'
    r['arka'] = arka
    # 2. İki C7x paralel çıkarım hızı
    if len(tekler) == 2:
        d1, d2 = tekler[1], tekler[2]
        x, _ = d1._on_isle(resimler[0])
        sayac = [0, 0]
        dur = threading.Event()

        def dongu(d, i):
            while not dur.is_set():
                d._calistir(x); sayac[i] += 1
        th = [threading.Thread(target=dongu, args=(d, i)) for i, d in enumerate((d1, d2))]
        t = time.perf_counter()
        [h.start() for h in th]
        time.sleep(10)
        dur.set(); [h.join() for h in th]
        sure = time.perf_counter() - t
        r['iki_C7x_paralel_cikarim_sn'] = round(sum(sayac) / sure, 2)
        r['tek_C7x_cikarim_sn'] = round(1000 / r['model_C7x_1']['ort_ms'], 2)
        print(f'iki C7x paralel: {r["iki_C7x_paralel_cikarim_sn"]} çıkarım/sn '
              f'(tek C7x {r["tek_C7x_cikarim_sn"]})', flush=True)
    # 3. Canlı kip aşamaları (gerçek görüntüler)
    d = tekler.get(1) or Tespitci(model, artifacts, tidl=True)
    on, hiz, coz = [], [], []
    for i in range(n):
        b = resimler[i % len(resimler)]
        t0 = time.perf_counter(); x, rr = d._on_isle(b)
        t1 = time.perf_counter(); y = d._calistir(x)
        t2 = time.perf_counter(); k, s, c = d._coz(y, rr); sinif_nms(k, s, c, d.nms_esik)
        t3 = time.perf_counter()
        on.append((t1 - t0) * 1000); hiz.append((t2 - t1) * 1000); coz.append((t3 - t2) * 1000)
    r['canli_on_isleme'] = istatistik(on); r['canli_hizlandirici'] = istatistik(hiz)
    r['canli_kod_cozme_nms'] = istatistik(coz)
    toplam = np.array(on) + np.array(hiz) + np.array(coz)
    r['canli_uctan_uca'] = istatistik(toplam)
    print(f'canlı kip: ön işleme {r["canli_on_isleme"]["ort_ms"]} + hızlandırıcı '
          f'{r["canli_hizlandirici"]["ort_ms"]} + kod çözme/NMS {r["canli_kod_cozme_nms"]["ort_ms"]} ms', flush=True)
    # 4-5. Hassas kip
    say = [0]

    def hassas(det, kes):
        def f():
            det.tespit_hassas(resimler[say[0] % len(resimler)], kesitler=kes); say[0] += 1
        return f
    r['hassas_2x2_tek_C7x'] = olc(hassas(d, (2,)), max(n // 3, 5))
    print(f'hassas 2x2, tek C7x: {r["hassas_2x2_tek_C7x"]}', flush=True)
    if len(tekler) == 2:
        dd = Tespitci(model, artifacts, tidl=True, cekirdekler=[1, 2])
        r['hassas_2x2_iki_C7x'] = olc(hassas(dd, (2,)), max(n // 3, 5))
        print(f'hassas 2x2, iki C7x: {r["hassas_2x2_iki_C7x"]}', flush=True)
        r['hassas_2x2_3x3_iki_C7x'] = olc(hassas(dd, (2, 3)), max(n // 4, 5))
        print(f'hassas 2x2+3x3, iki C7x: {r["hassas_2x2_3x3_iki_C7x"]}', flush=True)
    sonuc[etiket] = r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--artifacts', required=True)
    ap.add_argument('--model-u8', default=None)
    ap.add_argument('--artifacts-u8', default=None)
    ap.add_argument('--ek', nargs='*', default=[],
                    help="yalnız model süresi ölçülecek ek varyantlar: ad:model.onnx:artifacts_klasoru "
                         "(ör. high_resolution_optimization açık, inference_mode=2 iki C7x düşük gecikme)")
    ap.add_argument('--goruntu', required=True)
    ap.add_argument('--n', type=int, default=50)
    ap.add_argument('--cikti', default='kart_olcum.json')
    a = ap.parse_args()
    adlar = sorted(f for f in os.listdir(a.goruntu) if f.lower().endswith(('.jpg', '.png')))[:20]
    resimler = [goruntu.oku(os.path.join(a.goruntu, f)) for f in adlar]
    sonuc = {'zaman': time.strftime('%Y-%m-%d %H:%M:%S'), 'goruntu_boyutu': list(resimler[0].shape)}
    try:
        sonuc['cpu_sicaklik_C'] = int(open('/sys/class/thermal/thermal_zone0/temp').read()) / 1000
    except OSError:
        pass
    model_olc('float_giris', a.model, a.artifacts, resimler, a.n, sonuc)
    if a.model_u8 and a.artifacts_u8:
        model_olc('uint8_giris', a.model_u8, a.artifacts_u8, resimler, a.n, sonuc)
    for v in a.ek:
        ad, model, art = v.split(':')
        try:
            d = Tespitci(model, art, tidl=True)
            x, _ = d._on_isle(resimler[0])
            sonuc[f'ek_{ad}'] = olc(lambda: d._calistir(x), a.n)
            print(f'ek varyant {ad}: {sonuc[f"ek_{ad}"]}', flush=True)
            del d
        except Exception as e:
            sonuc[f'ek_{ad}_hata'] = str(e)[:200]
            print(f'ek varyant {ad} açılamadı: {e}', flush=True)
    json.dump(sonuc, open(a.cikti, 'w'), ensure_ascii=False, indent=2)
    print('\nyazıldı:', a.cikti)
    # os._exit kullanılmaz: TIDL oturumu düzgün kapanmazsa hızlandırıcı IPC'si kilitlenebilir.


if __name__ == '__main__':
    main()
