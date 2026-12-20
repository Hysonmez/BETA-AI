import pytest

from plakaoku.metrics import averagePrecision, bucketOf, charAccuracy, evaluate, iou, matchBoxes, precisionRecallF1
from plakaoku.pipeline import PlateRead


def read(box, plate, score=0.9):
    return PlateRead(box, score, plate, plate, 0.9, True)


def testIouOfIdenticalDisjointAndHalfOverlappingBoxes():
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == pytest.approx(1.0)
    assert iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0
    assert iou([0, 0, 10, 10], [5, 0, 15, 10]) == pytest.approx(1 / 3)


def testEachTruthIsMatchedOnceAndHighestScoreWins():
    preds = [[0, 0, 10, 10, 0.6], [1, 0, 11, 10, 0.9]]
    assert matchBoxes(preds, [[0, 0, 10, 10]]) == {1: 0}


def testPrecisionRecallF1HandlesEmptyDenominators():
    assert precisionRecallF1(0, 0, 0) == (0.0, 0.0, 0.0)
    assert precisionRecallF1(8, 2, 2) == (pytest.approx(0.8), pytest.approx(0.8), pytest.approx(0.8))


def testAveragePrecisionOfPerfectAndHalfRightRankings():
    assert averagePrecision([(0.9, 1.0), (0.8, 1.0)], 2) == pytest.approx(1.0)
    assert averagePrecision([(0.9, 0.0), (0.8, 1.0)], 1) == pytest.approx(0.5)
    assert averagePrecision([], 3) == 0.0


def testCharAccuracyCountsEditsOverTruthLength():
    assert charAccuracy([("34ABC123", "34ABC123")]) == 1.0
    assert charAccuracy([("34ABC123", "34ABC128")]) == pytest.approx(7 / 8)
    assert charAccuracy([("34ABC123", "")]) == 0.0


def testWidthBucketsCoverEveryWidth():
    assert [bucketOf(w) for w in (10, 60, 99.9, 100, 180, 4000)] == ["60_alti", "60_100", "60_100", "100_180", "180_ustu", "180_ustu"]


def testEndToEndCountsOnlyExactTextOnMatchedBoxes():
    samples = [{"name": "a.jpg", "boxes": [[0, 0, 100, 20], [200, 0, 320, 25]], "texts": ["34ABC123", "06AB1234"]},
               {"name": "b.jpg", "boxes": [], "texts": []}]
    predictions = [[read([1, 0, 101, 20], "34ABC123"), read([200, 0, 320, 25], "06AB1284")], [read([50, 50, 150, 70], "35A12345")]]
    report, records = evaluate(samples, predictions)
    assert report["dogru_okunan_plaka"] == 1 and report["yanlis_bildirilen_plaka"] == 2 and report["plaka_sayisi"] == 2
    assert report["uctan_uca_kesinlik"] == pytest.approx(1 / 3) and report["uctan_uca_geri_cagirma"] == pytest.approx(0.5)
    assert report["tespit_geri_cagirma"] == 1.0 and report["tespit_kesinlik"] == pytest.approx(2 / 3)
    assert sorted(r["tur"] for r in records) == ["yanlis_alarm", "yanlis_okuma"]


def testUnreadAndRejectedPlatesAreMissesButNotFalseReports():
    samples = [{"name": "a.jpg", "boxes": [[0, 0, 50, 12], [100, 0, 200, 22], [300, 0, 400, 22]], "texts": ["34ABC123", "06AB1234", "35A12345"]}]
    predictions = [[PlateRead([0, 0, 50, 12], 0.8), PlateRead([100, 0, 200, 22], 0.8, "0TOPARK", "", 0.0, True)]]
    report, records = evaluate(samples, predictions)
    assert report["dogru_okunan_plaka"] == 0 and report["yanlis_bildirilen_plaka"] == 0 and report["uctan_uca_f1"] == 0.0
    assert sorted(r["tur"] for r in records) == ["kacan", "okunmadi", "reddedildi"]
    assert report["plaka_sayisi_genislik_60_alti"] == 1 and report["plaka_sayisi_genislik_100_180"] == 2


def testBootstrapIntervalCoversPointF1AndIsRepeatable():
    import numpy as np
    from guven_araligi import bootstrapF1, perImage
    samples = [{"name": f"g{i}", "boxes": [[0, 0, 100, 30]], "texts": ["34ABC123"]} for i in range(20)]
    predictions = [[read([0, 0, 100, 30], "34ABC123" if i % 4 else "34ABC124")] for i in range(20)]
    rows = perImage(samples, predictions)
    assert rows.sum(0).tolist() == [15, 5, 20]
    first, second = bootstrapF1(rows, 2000, 1), bootstrapF1(rows, 2000, 1)
    assert np.array_equal(first, second)
    low, high = np.percentile(first, [2.5, 97.5])
    assert low < 0.75 < high
