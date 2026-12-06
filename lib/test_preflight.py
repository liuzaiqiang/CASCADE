"""Read-only test command preflight and diagnostic helpers; no model or metric changes."""
import faulthandler
import os
import re
from datetime import datetime
from pathlib import Path


def validate_checkpoint_file(path):
    if not path:
        raise ValueError('Missing CHECKPOINT: specify the absolute .pth path')
    p = Path(path).expanduser()
    if not p.is_file() or p.stat().st_size == 0:
        raise ValueError("CHECKPOINT must be a nonempty existing .pth file, not a directory: " + str(p))
    if p.suffix.lower() != ".pth":
        raise ValueError("Expected a .pth segmentation checkpoint: " + str(p))
    if not (p.resolve().parent / "config.json").is_file():
        raise ValueError("Missing config.json next to checkpoint; use the original experiment directory: " + str(p))
    return p.resolve()


def validate_volume_files(list_dir, volume_path, split, suffix="", expected=None):
    manifest = Path(list_dir).expanduser() / (split + ".txt")
    root = Path(volume_path).expanduser()
    if not manifest.is_file():
        raise ValueError("Missing test list: " + str(manifest) + "; check DATA_ROOT or --list_dir")
    if not root.is_dir():
        raise ValueError("Missing test data directory: " + str(root) + "; check DATA_ROOT or --volume_path")
    names = [line.strip() for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not names or len(names) != len(set(names)):
        raise ValueError("Empty or duplicate test cases: " + str(manifest))
    if expected is not None and len(names) != expected:
        raise ValueError("Expected {} cases in {}, got {}".format(expected, manifest, len(names)))
    missing = [str(root / (name + suffix)) for name in names if not (root / (name + suffix)).is_file()]
    if missing:
        raise ValueError("Missing {} test files; first: {}".format(len(missing), ", ".join(missing[:3])))
    print("TEST_DATA_READY cases={} list={} root={}".format(len(names), manifest, root), flush=True)
    return len(names)


def validate_output(path):
    p = Path(path).expanduser()
    if p.exists():
        raise ValueError("Test output already exists; choose a new directory: " + str(p))
    parent = p.parent
    while not parent.exists() and parent != parent.parent:
        parent = parent.parent
    if not parent.is_dir() or not os.access(str(parent), os.W_OK | os.X_OK):
        raise ValueError("Test output parent is not writable: " + str(parent))


def test_output_dir(checkpoint, family, requested=None, smoke=False):
    """Every evaluation is a new direct child of the resolved checkpoint directory."""
    checkpoint = Path(checkpoint).expanduser().resolve()
    root = checkpoint.parent
    if requested:
        path = Path(requested).expanduser()
        if not path.is_absolute():
            path = root / path
        if path.exists() or path.is_symlink():
            raise ValueError("Test output already exists; choose a new directory: " + str(path))
        path = path.resolve()
        if path.parent != root:
            raise ValueError("Test output must be a direct child of checkpoint directory: " + str(root))
    else:
        stem = re.sub(r"[^A-Za-z0-9_.-]", "_", checkpoint.stem)[:60]
        prefix = "SMOKE_TEST" if smoke else "test"
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        path = root / "{}_{}_{}_{}".format(prefix, family, stem, stamp)
    validate_output(path)
    return path


def create_test_output(path):
    """Atomically create a fresh result directory; keep access to the launcher log."""
    path = Path(path)
    path.mkdir(exist_ok=False)
    log = os.environ.get("CASCADE_LOG_FILE")
    if log and Path(log).is_file():
        source = Path(log).resolve()
        target = path / "launcher.log"
        try:
            os.link(str(source), str(target))
        except OSError:
            try:
                target.symlink_to(source)
            except OSError as error:
                print("TEST_LOG_LINK_WARNING: {}".format(error), flush=True)
    print("TEST_OUTPUT: {}".format(path), flush=True)
    return path


def start_diagnostics():
    # Optional Python stack dump for a long silent stage; never kills a task.
    faulthandler.enable()
    seconds = int(os.environ.get("TEST_TRACEBACK_SECONDS", "0"))
    if seconds < 0:
        raise ValueError("TEST_TRACEBACK_SECONDS must be >= 0")
    if seconds:
        faulthandler.dump_traceback_later(seconds, repeat=True)
