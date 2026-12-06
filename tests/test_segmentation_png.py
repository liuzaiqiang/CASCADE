"""CPU tests for the shared Synapse PNG renderer."""
from io import BytesIO
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
from matplotlib.colors import CSS4_COLORS
from utils.segmentation_png import class_colors, save_slice_png, check_png_renderer


class SegmentationPngTests(unittest.TestCase):
    def test_palette(self):
        self.assertEqual(class_colors(9), tuple(CSS4_COLORS[name] for name in
            ('blue', 'cyan', 'darkorange', 'forestgreen', 'magenta', 'purple', 'red', 'yellow')))

    def test_png_with_all_labels_and_empty_mask(self):
        image = np.linspace(-1, 1, 64).reshape(8, 8).astype(np.float32)
        labels = np.zeros((8, 8), dtype=np.uint8)
        labels[1, :] = np.arange(1, 9)
        before = labels.copy()
        with tempfile.TemporaryDirectory() as tmp:
            for name, mask in [('gt', labels), ('pred', np.zeros_like(labels))]:
                path = Path(tmp) / ('case0008_0_' + name + '.png')
                save_slice_png(image, mask, 9, path)
                with Image.open(path) as im:
                    self.assertEqual(im.format, 'PNG')
                    self.assertGreater(im.width, 512)
                    im.load()
        np.testing.assert_array_equal(labels, before)

    def test_invalid_shapes_and_labels(self):
        image = np.zeros((8, 8), dtype=np.float32)
        with BytesIO() as buf:
            with self.assertRaises(ValueError):
                save_slice_png(image, np.zeros((4, 4)), 9, buf)
            with self.assertRaises(ValueError):
                save_slice_png(image, np.full((8, 8), 9), 9, buf)

    def test_preflight(self):
        check_png_renderer()


if __name__ == '__main__':
    unittest.main()
