# Öğretmen: Perch v2 (yalnız PC)

Google Perch v2 CPU SavedModel (Apache 2.0, [LICENSE-Perch](LICENSE-Perch), [NOTICE-Perch](NOTICE-Perch)).
Arşivin adresi ve SHA256 özeti: [perch-indir.txt](perch-indir.txt).

```bash
# takim klasöründen
py=~/.cache/gagahertz/venv-egitim/bin/python
$py training/ogretmen/modeli_hazirla.py          # ~/.cache/gagahertz/perch-v2
$py training/ogretmen/perch.py test-seti/girdi/<dosya>
$py training/ogretmen/degerlendir_perch.py --model ~/.cache/gagahertz/perch-v2 \
    --test-seti test-seti --cikti /tmp/perch-sonuc
```
