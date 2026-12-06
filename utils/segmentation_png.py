"""CPU-only PNG visualization for Synapse; no prediction or metric modification."""
from io import BytesIO

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import CSS4_COLORS, to_rgb
from matplotlib.figure import Figure
from matplotlib.patches import Patch

# Preserve the prior CASCADE call site's sorted CSS4 palette and class order.
_COLOR_NAMES = ('red', 'darkorange', 'yellow', 'forestgreen', 'blue', 'purple',
                'magenta', 'cyan', 'deeppink', 'chocolate', 'olive', 'deepskyblue',
                'darkviolet')
_ORGANS = ('aorta', 'gallbladder', 'left kidney', 'right kidney',
           'liver', 'pancreas', 'spleen', 'stomach')


def class_colors(classes):
    if not 2 <= classes <= len(_COLOR_NAMES) + 1:
        raise ValueError('Unsupported PNG class count: {}'.format(classes))
    return tuple(CSS4_COLORS[name] for name in sorted(_COLOR_NAMES[:classes - 1]))


def save_slice_png(image, labels, classes, output, dpi=300):
    """Overlay integer foreground labels on a grayscale slice and write PNG via Agg."""
    image = np.asarray(image)
    labels = np.asarray(labels)
    if image.ndim != 2 or labels.shape != image.shape:
        raise ValueError('PNG requires matching 2D image and label arrays')
    colors = class_colors(classes)
    if not np.isfinite(labels).all() or np.any(labels < 0) or np.any(labels >= classes) or np.any(labels != np.floor(labels)):
        raise ValueError('PNG labels outside the expected integer class range')
    names = _ORGANS if classes == 9 else tuple(str(i) for i in range(1, classes))
    lut = np.zeros((classes, 4), dtype=np.float32)
    for i, color in enumerate(colors, 1):
        lut[i, :3] = to_rgb(color)
        lut[i, 3] = 0.5
    overlay = lut[labels.astype(np.intp, copy=False)]
    # No pyplot registry: independent figure and explicit cleanup for thousands of slices.
    fig = Figure(figsize=(8, 8))
    FigureCanvasAgg(fig)
    try:
        ax = fig.add_subplot(111)
        ax.imshow(np.ma.masked_invalid(image), cmap='gray', interpolation='nearest')
        ax.imshow(overlay, interpolation='nearest')
        ax.set_axis_off()
        ax.legend(handles=[Patch(facecolor=c, label=n) for c, n in zip(colors, names)],
                  loc='upper left', bbox_to_anchor=(1.01, 1), frameon=False)
        fig.savefig(output, format='png', bbox_inches='tight', dpi=dpi)
    finally:
        fig.clear()


def check_png_renderer():
    """Exercise the actual renderer and PNG encoder before loading any model."""
    image = np.arange(64, dtype=np.float32).reshape(8, 8) / 63
    labels = np.zeros((8, 8), dtype=np.uint8)
    labels[1, :] = np.arange(1, 9, dtype=np.uint8)
    with BytesIO() as output:
        save_slice_png(image, labels, 9, output)
        if not output.getvalue().startswith(b'\x89PNG\r\n\x1a\n'):
            raise RuntimeError('PNG encoder did not produce a valid PNG signature')
    print('TEST_PNG_PREFLIGHT PASS: CPU overlay and PNG encoding', flush=True)
