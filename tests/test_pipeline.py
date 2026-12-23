import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from Generation import Train_vae_cogcode as stage
from Generation import clip_training as clip
from Generation import reconstruction as metrics


class TinyEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.5))

    def forward(self, eeg, ids):
        return self.weight * eeg[:, 0, :2], self.weight * eeg[:, 0, :21]


class Components:
    @staticmethod
    def symm_reg_loss(structure, targets):
        return (structure[:, None] - targets).abs()

    @staticmethod
    def structure_penalty(structure):
        return structure.square()


class PipelineTests(unittest.TestCase):
    def test_annotation_slots(self):
        keys = ["a"] * 5 + ["b"] * 5
        pairs = clip.training_pairs(keys, {"b"}, Path("images"), "target")
        self.assertEqual(
            [target for _, target in pairs],
            [f"target/{key}.png" for key in ("a_1", "a_2", "a_3", "b_1", "b_2", "b_4")],
        )
        pairs = clip.training_pairs(
            keys, {"b"}, Path("images"), None, range(10), dict(enumerate(range(10)))
        )
        self.assertEqual([target for _, target in pairs], list(range(9)))

    def test_recall_with_tail(self):
        class Identity(torch.nn.Module):
            logit_scale = torch.tensor(0.0)

            def encode_image(self, x):
                return x

        eye = torch.eye(12)
        batches = [(eye[:10], eye[:10]), (eye[10:], eye[10:])]
        values = clip.evaluate(Identity(), batches, "cpu", 7)
        self.assertEqual(values["recall1"], 1)
        self.assertEqual(values["recall2"], 1)
        self.assertEqual(values["loss_mse"], 0)
        self.assertIsNone(clip.evaluate(Identity(), batches[1:], "cpu", 7)["recall1"])
        with self.assertRaises(ValueError):
            clip.evaluate(Identity(), [], "cpu", 7)

    def test_symmetry(self):
        x = torch.arange(42).reshape(2, 21)
        mat = stage.upper2mat(x)
        self.assertTrue(torch.equal(mat, mat.transpose(1, 2)))
        self.assertTrue(torch.equal(stage.mat2upper(mat), x))
        variants = stage.get_symm_gmat(x)
        self.assertEqual(variants.shape, (2, 4, 21))
        for i, swaps in enumerate(((), ((2, 3),), ((5, 6),), ((2, 3), (5, 6)))):
            expected = mat.clone()
            for a, b in swaps:
                expected[:, [a, b]] = expected[:, [b, a]]
                expected[:, :, [a, b]] = expected[:, :, [b, a]]
            self.assertTrue(torch.equal(variants[:, i], stage.mat2upper(expected)))
        self.assertEqual(stage.Bcode2order(torch.arange(6)).tolist(), [0, 5, 4, 3, 2, 1])

    def test_stage_one(self):
        model = TinyEncoder()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        batches = [
            (
                torch.ones(n, 1, 250),
                None,
                None,
                None,
                None,
                None,
                torch.zeros(n, 21, dtype=torch.long),
                torch.zeros(n, 2),
            )
            for n in (2, 1)
        ]
        train = stage.run_epoch(model, batches, "cpu", Components, optimizer)
        self.assertLess(model.weight.item(), 0.5)
        self.assertAlmostEqual(
            train["loss"],
            sum(train[k] for k in ("loss_latent", "loss_reg", "loss_penalty")),
            places=6,
        )
        before = model.weight.item()
        indices = []
        stage.run_epoch(
            model, batches, "cpu", Components, preview=(lambda x, p, i: indices.append(i), None)
        )
        self.assertEqual(model.weight.item(), before)
        self.assertEqual(indices, [0, 2])
        self.assertFalse(model.training)

    def test_image_metrics(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "a.png"
            image = Image.new("RGB", (48, 48), "white")
            ImageDraw.Draw(image).rectangle((15, 15, 32, 32), fill="black")
            image.save(path)
            for mode in ("edge", "shadow", "skeleton"):
                mask = metrics.control_mask(path, mode)
                self.assertEqual(mask.shape, (48, 48))
                self.assertGreater(mask.sum(), 0)
            self.assertEqual(metrics.mask_scores(path, path, max_shift=1), (1, 1))
            images = metrics.read_images([path])
            self.assertEqual(images.max().item(), 1)
            self.assertAlmostEqual(metrics.ssim_scores(images, images)[0], 1.0)

    def test_identification(self):
        eye = np.eye(4)
        np.testing.assert_allclose(metrics.two_way_identification(eye, eye), 1)
        with self.assertRaises(ValueError):
            metrics.two_way_identification(eye, eye[:2])

    def test_clean_notebooks(self):
        for path in Path("Generation").glob("*.ipynb"):
            for cell in json.loads(path.read_text(encoding="utf-8"))["cells"]:
                if cell["cell_type"] == "code":
                    self.assertFalse(cell["outputs"])
                    self.assertIsNone(cell["execution_count"])
                    compile("".join(cell["source"]), str(path), "exec")


if __name__ == "__main__":
    unittest.main()
