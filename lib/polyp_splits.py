"""只读检查内部划分的文件身份；不能替代患者/视频序列级划分审计。"""
from pathlib import Path
import hashlib

def check_polyp_splits(train, valid):
    def scan(root):
        root = Path(root)
        index = {}
        for subdir in ("images", "masks"):
            paths = sorted(p for p in (root / subdir).iterdir()
                           if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".tif", ".tiff"))
            result = {}
            for path in paths:
                if path.stem in result:
                    raise ValueError("Duplicate sample stem: " + str(path))
                result[path.stem] = path
            index[subdir] = result
        if not index["images"] or index["images"].keys() != index["masks"].keys():
            raise ValueError("Unmatched or empty image/mask set: " + str(root))
        hashes = {hashlib.sha256(p.read_bytes()).hexdigest() for p in index["images"].values()}
        return set(index["images"]), hashes
    a, ah = scan(train)
    b, bh = scan(valid)
    if a & b or ah & bh:
        raise ValueError("Train/validation sample ID or exact image content overlap")
    print("Polyp train/val IDs and exact image hashes disjoint:", len(a), len(b))
