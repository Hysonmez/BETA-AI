"""Y-1 karşı örnekleri: V3 olay eşleştirmesi. V3'te üç testin üçü de BAŞARISIZ olmalı; düzeltme sonrası geçmeli.
Kullanım: bahriyazilim/tests/ altına kopyalayıp  python3 -B -m unittest tests.test_olay_karsi -v"""
import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from olay import events


def rows(n, state, ref):
    return [dict(t=i, state=state(i), referans_cm=ref(i), eta=None) for i in range(n)]


class OlayKarsiOrnek(unittest.TestCase):
    def test_sahte_erken_uyari_basari_sayilmaz(self):
        # Durgun suda 2 sn'lik sahte near; ardından uyarı yok; gerçek geçiş t=150.
        r = events(rows(160, lambda i: 'near' if i < 2 else 'steady',
                        lambda i: 11 if i < 150 else 12.2), 12)
        self.assertEqual((r['erken_uyari'], r['uyarisiz'], r['yanlis']), (0, 1, 1))

    def test_kesintili_uyari_tek_basari(self):
        # Aynı geçişten önce iki uyarı parçası: t=0-4 ve t=20-29; geçiş t=30.
        r = events(rows(40, lambda i: 'near' if i < 5 or 20 <= i < 30 else ('limit' if i >= 30 else 'rising'),
                        lambda i: 11 if i < 30 else 12.2), 12)
        self.assertEqual((r['erken_uyari'], r['yanlis'], r['on_sure_sn']), (1, 0, [30]))

    def test_susuz_klip_sonundaki_uyari_yanlis(self):
        # Referansı olmayan (susuz) 30 sn'lik klibin son 10 sn'sinde sahte near.
        r = events(rows(30, lambda i: 'near' if i >= 20 else 'steady', lambda i: None), 12)
        self.assertEqual((r['yanlis'], r['acik']), (1, 0))


if __name__ == '__main__':
    unittest.main()
