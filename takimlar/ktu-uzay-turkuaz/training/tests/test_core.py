"""Unit tests for src/gosterogret. Run: python3 training/tests/test_core.py (pytest also works).

Uses brute-force references so it runs on the board too; sklearn is compared when available.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from gosterogret import Config, MemoryBank, auroc, min_sq_dists  # noqa: E402
from gosterogret.inspector import Inspector  # noqa: E402


def brute_auroc(scores, labels):
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    wins = sum(1.0 if p > n else 0.5 if p == n else 0.0 for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def test_auroc_matches_bruteforce():
    rng = np.random.default_rng(1)
    for _ in range(50):
        n = int(rng.integers(4, 60))
        labels = rng.integers(0, 2, n)
        labels[0], labels[1] = 0, 1
        scores = np.round(rng.normal(size=n) + labels * 0.5, 1)   # rounding creates ties
        assert abs(auroc(scores, labels) - brute_auroc(scores, labels)) < 1e-12
    try:
        from sklearn.metrics import roc_auc_score
    except ImportError:
        return
    assert abs(auroc(scores, labels) - roc_auc_score(labels, scores)) < 1e-12


def test_auroc_edges():
    assert auroc([0, 1], [0, 1]) == 1.0
    assert auroc([1, 0], [0, 1]) == 0.0
    assert auroc([1, 1], [0, 1]) == 0.5


def test_min_sq_dists_matches_bruteforce():
    rng = np.random.default_rng(2)
    q = rng.normal(size=(700, 16)).astype(np.float32)
    b = rng.normal(size=(300, 16)).astype(np.float32)
    ref = ((q[:, None, :] - b[None, :, :]) ** 2).sum(-1).min(1)
    got = min_sq_dists(q, b, (b * b).sum(1))
    assert np.allclose(got, ref, rtol=1e-4, atol=1e-4)


def test_memory_policies_and_determinism():
    rng = np.random.default_rng(3)
    imgs = [rng.normal(size=(1024, 32)).astype(np.float32) for _ in range(8)]
    for policy in ("all", "random", "novelty"):
        sizes = []
        for _ in range(2):
            m = MemoryBank(32, max_size=4096, policy=policy, seed=7)
            for f in imgs:
                m.add_image(f)
            sizes.append((len(m), m.vectors.sum()))
        assert sizes[0] == sizes[1], policy
        assert 0 < sizes[0][0] <= 4096
    m = MemoryBank(32, policy="novelty")
    assert m.add_image(imgs[0]) == 1024
    assert m.add_image(imgs[0]) == 0           # identical image adds nothing


def test_memory_save_load(tmp_path=None):
    import tempfile
    rng = np.random.default_rng(4)
    m = MemoryBank(8, policy="novelty")
    for _ in range(3):
        m.add_image(rng.normal(size=(64, 8)).astype(np.float32))
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "bank.npz"
        m.save(p)
        m2 = MemoryBank(8, policy="novelty")
        m2.load(p)
    assert np.array_equal(m.vectors, m2.vectors) and m.add_threshold == m2.add_threshold


def test_inspector_flags_outlier():
    rng = np.random.default_rng(5)
    cfg = Config(emb_dim=16, map_size=8, blur_sigma=0.0, topk=3, calib_images=3)
    base = rng.normal(size=(64, 16)).astype(np.float32)

    def good():
        return base + 0.05 * rng.normal(size=base.shape).astype(np.float32)

    insp = Inspector(None, cfg)
    for _ in range(8):
        insp.teach_features(good())
    thr = insp.finish()
    assert thr is not None and insp.state == "READY"
    bad = good()
    bad[10:14] += 3.0
    assert insp.inspect_features(bad).is_defect is True
    assert insp.inspect_features(good()).score < insp.inspect_features(bad).score


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok  ", t.__name__)
    print(f"{len(tests)} tests passed")
