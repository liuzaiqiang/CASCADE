"""离线格式转换工具；默认公共数据目录，仅在显式运行时写入。"""
import os
import argparse
from pathlib import Path
import sys
from PIL import Image
import random
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lib.project_paths import DATA_ROOT

def tif2png(_src_path, _dst_path):
    # Pillow替代已从SciPy移除的misc.imsave；保留原始像素类别，不做归一化。
    with Image.open(_src_path) as tif:
        tif.save(_dst_path)

def data_split(src_list):
    return random.sample(range(len(src_list)), 550)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    root = DATA_ROOT / 'CVC-EndoSceneStill' / 'CVC-612' / 'test_split'
    parser.add_argument('--src_dir', default=str(root / 'masks_tif'))
    parser.add_argument('--dst_dir', default=str(root / 'masks'))
    args = parser.parse_args()
    source = Path(args.src_dir)
    target = Path(args.dst_dir)
    if not source.is_dir():
        raise FileNotFoundError(source)
    target.mkdir(parents=True, exist_ok=True)
    for path in sorted(source.iterdir()):
        if path.suffix.lower() not in ('.tif', '.tiff'):
            continue
        out = target / (path.stem + '.png')
        if out.exists():
            raise FileExistsError(out)
        tif2png(path, out)
