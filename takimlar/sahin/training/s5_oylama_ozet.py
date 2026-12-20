"""s5_oylama_deney.py ciktisini ozetle: yontem basina <10 m, yanlis-ama-emin, medyan hata, sure."""
import csv, statistics as st, sys
satirlar = [r for p in sys.argv[1:] for r in csv.DictReader(open(p))]
yontemler = [k[:-7] for k in satirlar[0] if k.endswith("_yontem")]
print(f"{len(satirlar)} kare | kabul: oy >= 60 ve 0,6 < olcek < 1,6")
for y in yontemler:
    kab = [r for r in satirlar if r[f"{y}_hata_m"] != "" and int(r[f"{y}_oy"]) >= 60 and 0.6 < float(r[f"{y}_olcek"]) < 1.6]
    dogru = [r for r in kab if float(r[f"{y}_hata_m"]) < 10]
    yae = [r for r in kab if float(r[f"{y}_hata_m"]) >= 20]
    ms = sorted(float(r[f"{y}_ms"]) for r in satirlar)
    yedek = sum(r[f"{y}_yontem"] == "genis" for r in satirlar)
    print(f"  {y:6s} <10m %{100*len(dogru)/len(satirlar):5.1f} | yanlis-ama-emin %{100*len(yae)/len(satirlar):4.1f} ({len(yae)}) "
          f"| medyan hata {st.median(float(r[f'{y}_hata_m']) for r in kab):.2f} m | oylama ms medyan {st.median(ms):.0f} "
          f"p95 {ms[int(.95*len(ms))]:.0f} | yedege donen %{100*yedek/len(satirlar):.0f}"
          + ("  YAE: " + " ".join(f"{r['set'][-4:]}/{r['dosya_adi'][5:9]}({r[f'{y}_oy']},{float(r[f'{y}_hata_m']):.0f}m)" for r in yae) if yae else ""))
