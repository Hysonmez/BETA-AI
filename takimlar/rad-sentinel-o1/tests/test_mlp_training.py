"""Küçük, bağımsız eğitim ve doğrulama oturumlarıyla MLP eğitimini sınar."""

from dataclasses import asdict, replace
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from training.dataset import build_dataset
from training.integrity import verified_development_windows
from training.preprocessing import CONFIG, fit_training
from training.sessions import SPLITS
from training.storage import ROOT, save_text, split_path


HAS_PACKAGES = find_spec("torch") is not None and find_spec("sklearn") is not None
if HAS_PACKAGES:
    import torch

    from training.evaluate_mlp import (
        CHECKPOINT, evaluate_checkpoint, load_checkpoint, make_loader,
    )
    from training.train_mlp import RESULTS, TrainingConfig, train, train_epoch


@unittest.skipUnless(HAS_PACKAGES, "MLP geliştirme bağımlılıkları gerekli.")
class TrainingTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(dir=ROOT / "tests")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        only_development = patch.dict(SPLITS, {"train": 1, "validation": 1}, clear=True)
        only_development.start()
        self.addCleanup(only_development.stop)
        build_dataset(self.root, seed=730)
        self.processor = fit_training(self.root)
        save_text(self.root / CONFIG, json.dumps(self.processor.to_dict()) + "\n")
        self.config = TrainingConfig(
            seed=42, batch_size=16, learning_rate=0.003,
            max_epochs=5, patience=2, min_delta=10.0,
        )

    def test_input_order_and_partial_batch(self):
        loader = make_loader(self.root, "validation", self.processor, 16, 42)
        self.assertEqual([len(x) for x, _ in loader], [16, 16, 16, 2])
        x, y = loader.dataset.tensors
        self.assertEqual(tuple(x.shape), (50, 66))
        self.assertEqual(x.dtype, torch.float32)
        self.assertEqual(y.dtype, torch.long)
        records, target = next(verified_development_windows(self.root, 730, "validation"))
        expected = [v for row in self.processor.prepare(records) for v in row]
        self.assertTrue(torch.equal(x[0], torch.tensor(expected, dtype=torch.float32)))
        self.assertEqual(y[0].item(), target)
        self.assertTrue(torch.equal(torch.cat([b for b, _ in loader]), x))

    def test_test_split_rejected_before_disk_access(self):
        with patch("training.integrity.split_path") as locate:
            with self.assertRaises(ValueError):
                make_loader(self.root, "test", self.processor, 16, 42)
            locate.assert_not_called()

    def test_loader_seed_controls_training_shuffle(self):
        def order(seed):
            loader = make_loader(self.root, "train", self.processor, 16, seed)
            return torch.cat([x for x, _ in loader])

        self.assertTrue(torch.equal(order(42), order(42)))
        self.assertFalse(torch.equal(order(42), order(43)))

    def test_repeated_training_and_checkpoint_replay(self):
        rng = torch.get_rng_state()
        mode = torch.get_deterministic_debug_mode()
        threads = torch.get_num_threads()
        with patch("training.integrity.split_path", wraps=split_path) as locate:
            first = train(self.root, self.config)
        self.assertEqual({c.args[1] for c in locate.call_args_list}, {"train", "validation"})
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(torch.get_deterministic_debug_mode(), mode)
        self.assertEqual(torch.get_num_threads(), threads)
        model, state = load_checkpoint(self.root, self.processor)
        self.assertFalse(model.training)
        second = train(self.root, self.config)
        self.assertEqual(first["history"], second["history"])
        self.assertEqual(first["best_epoch"], second["best_epoch"])
        self.assertTrue(second["stopped_early"])
        self.assertEqual(second["epochs_completed"], 3)
        self.assertEqual(second["model"]["parameters"], 2757)
        best = min(second["history"], key=lambda row: row["validation"]["loss"])
        self.assertEqual(best["epoch"], second["best_epoch"])
        self.assertEqual(best["train"]["loss"], second["training"]["metrics"]["loss"])
        self.assertEqual(best["validation"]["loss"], second["evaluation"]["metrics"]["loss"])
        self.assertEqual(second, json.loads((self.root / RESULTS).read_text(encoding="utf-8")))
        path = self.root / CHECKPOINT
        self.assertEqual(second["evaluation"]["checkpoint_size_bytes"], path.stat().st_size)
        saved = json.loads(path.with_name("training_config.json").read_text(encoding="utf-8"))
        self.assertEqual(saved, asdict(self.config))
        self.assertEqual(saved, state["training_config"])
        with patch("training.integrity.split_path", wraps=split_path) as locate:
            checked = evaluate_checkpoint(self.root)
        self.assertEqual({c.args[1] for c in locate.call_args_list}, {"validation"})
        self.assertEqual(checked["metrics"], first["evaluation"]["metrics"])
        self.assertEqual(checked["validation_logits_sha256"], state["validation_logits_sha256"])
        self.assertEqual(checked["inference"]["timed_calls"], 150)
        self.assertEqual(sum(checked["metrics"]["support"].values()), 50)
        self.assertTrue(checked["reload_logits_identical"])

    def test_a_worse_last_epoch_does_not_replace_best_weights(self):
        calls = 0

        def step(model, loader, optimizer, criterion):
            nonlocal calls
            calls += 1
            if calls == 1:
                train_epoch(model, loader, optimizer, criterion)
            else:
                # İkinci epoch'tan sonra tüm sınıfları tek çıktıya zorla.
                with torch.no_grad():
                    for p in model.parameters():
                        p.zero_()
                    model.layers[-1].bias[0] = 20.0

        with patch("training.train_mlp.train_epoch", side_effect=step):
            result = train(self.root, self.config)
        self.assertEqual(result["best_epoch"], 1)
        self.assertEqual(result["epochs_completed"], 3)
        self.assertEqual(evaluate_checkpoint(self.root)["epoch"], 1)
        self.assertLess(result["evaluation"]["metrics"]["loss"],
                        result["history"][-1]["validation"]["loss"])

    def test_modified_contract_or_logits_are_rejected(self):
        train(self.root, self.config)
        path = self.root / CHECKPOINT
        state = torch.load(path, map_location="cpu", weights_only=True)
        state["contract"]["class_order"].reverse()
        torch.save(state, path)
        with self.assertRaisesRegex(ValueError, "sözleşmesi"):
            evaluate_checkpoint(self.root)
        state["contract"]["class_order"].reverse()
        state["validation_logits_sha256"] = "0" * 64
        torch.save(state, path)
        with self.assertRaisesRegex(ValueError, "skorları"):
            evaluate_checkpoint(self.root)

    def test_invalid_configuration_values(self):
        for key, value in (
            ("batch_size", 0), ("seed", True), ("seed", -1), ("max_epochs", 0),
            ("learning_rate", float("nan")), ("learning_rate", 0),
            ("patience", -1), ("min_delta", -0.1),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                replace(self.config, **{key: value})
