"""Sensör MLP'sini dosya okumadan, yapay CPU tensörleriyle denetler."""

from importlib.util import find_spec
import unittest


HAS_TORCH = find_spec("torch") is not None
if HAS_TORCH:
    import torch
    from torch import nn

    from training.models.mlp import SensorMLP


@unittest.skipUnless(HAS_TORCH, "MLP testleri eğitim ortamında PyTorch gerektirir.")
class SensorMLPTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.default_generator.manual_seed(42)
        self.model = SensorMLP()

    def test_architecture_and_trainable_parameter_count(self):
        layers = [layer for layer in self.model.modules() if not any(layer.children())]
        self.assertEqual(
            [type(layer) for layer in layers],
            [nn.Linear, nn.ReLU, nn.Linear, nn.ReLU, nn.Linear],
        )
        self.assertEqual(
            [(layer.in_features, layer.out_features) for layer in layers[::2]],
            [(66, 32), (32, 16), (16, 5)],
        )
        self.assertEqual(sum(p.numel() for p in self.model.parameters()), 2757)
        self.assertTrue(all(p.requires_grad for p in self.model.parameters()))

    def test_forward_preserves_batch_order_and_single_window(self):
        self.model.eval()
        inputs = torch.linspace(-1.0, 1.0, 4 * 66).reshape(4, 66)
        with torch.inference_mode():
            logits = self.model(inputs)
            self.assertEqual(logits.shape, (4, 5))
            self.assertEqual(logits.dtype, torch.float32)
            self.assertTrue(torch.isfinite(logits).all().item())
            for i in range(len(inputs)):
                single = self.model(inputs[i : i + 1])
                self.assertEqual(single.shape, (1, 5))
                torch.testing.assert_close(single, logits[i : i + 1])

    def test_forward_returns_raw_logits_without_softmax(self):
        output = [layer for layer in self.model.modules() if isinstance(layer, nn.Linear)][-1]
        expected = torch.tensor([-2.0, 0.5, 3.0, -1.0, 0.0])
        with torch.no_grad():
            output.weight.zero_()
            output.bias.copy_(expected)
            logits = self.model(torch.zeros(2, 66))
        torch.testing.assert_close(logits, expected.expand(2, 5), rtol=0, atol=0)

    def test_same_seed_reproduces_initial_parameters_and_predictions(self):
        torch.default_generator.manual_seed(42)
        replica = SensorMLP()
        for first, second in zip(self.model.parameters(), replica.parameters(), strict=True):
            self.assertTrue(torch.equal(first, second))
        inputs = torch.ones(3, 66)
        with torch.inference_mode():
            self.assertTrue(torch.equal(self.model(inputs), replica(inputs)))

    def test_cross_entropy_backpropagation_and_one_adam_step(self):
        inputs = torch.randn(5, 66)
        targets = torch.arange(5, dtype=torch.long)
        self.model.train()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)
        before = [p.detach().clone() for p in self.model.parameters()]
        optimizer.zero_grad(set_to_none=True)
        loss = nn.CrossEntropyLoss()(self.model(inputs), targets)
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        for name, parameter in self.model.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all().item())
                self.assertGreater(parameter.grad.abs().sum().item(), 0.0)
        optimizer.step()
        for old, new in zip(before, self.model.parameters(), strict=True):
            self.assertTrue(torch.isfinite(new).all().item())
            self.assertFalse(torch.equal(old, new))

    def test_wrong_shapes_and_empty_batches_are_rejected(self):
        for shape in ((0, 66), (66,), (1, 65), (2, 67), (6, 11), (1, 6, 11)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                self.model(torch.zeros(shape))

    def test_non_tensor_and_non_float32_inputs_are_rejected(self):
        with self.assertRaises(TypeError):
            self.model([[0.0] * 66])
        for dtype in (torch.float16, torch.float64, torch.int64, torch.bool):
            with self.subTest(dtype=dtype), self.assertRaises(TypeError):
                self.model(torch.zeros(2, 66, dtype=dtype))

    def test_nonfinite_values_are_rejected_in_any_row(self):
        for value in (float("nan"), float("inf"), float("-inf")):
            inputs = torch.zeros(2, 66)
            inputs[-1, -1] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.model(inputs)
