"""Only downloads public inputs for the supplemental run. Run from the repository root."""

import hashlib, tarfile, zipfile, concurrent.futures, urllib.request
from pathlib import Path


def get(url, path, sha=None):
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(3):
            try:
                with urllib.request.urlopen(url, timeout=180) as r:
                    data = r.read()
                if path.suffix == ".png":
                    assert data.startswith(b"\x89PNG")
                if sha:
                    assert hashlib.sha256(data).hexdigest() == sha
                path.write_bytes(data)
                break
            except Exception:
                if attempt == 2:
                    raise
    if sha:
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sha
    return path


def series(base, pattern, folder, count):
    def item(i):
        get(base + pattern.format(i), Path(folder) / f"{i:03}.png")

    with concurrent.futures.ThreadPoolExecutor(6) as t:
        list(t.map(item, range(1, count + 1)))


base = "https://raw.githubusercontent.com/YimianDai/sirst/9ad1a3f900b845853eba25369d9c5e6f661e0479/"
for part in ["images.zip", "masks.zip"]:
    with zipfile.ZipFile(get(base + part, part)) as z:
        z.extractall(members=[name for name in z.namelist() if name.endswith(".png")])
for split in ["train", "val", "test"]:
    f = "idx_427/" + split + ".txt"
    get(base + f, "sirst/" + f)
get(
    "https://raw.githubusercontent.com/pjreddie/darknet/master/cfg/yolov3.cfg",
    "yolov3.cfg",
)
get(
    "https://pjreddie.com/media/files/yolov3.weights",
    "yolov3.weights",
    "523e4e69e1d015393a1b0a441cef1d9c7659e3eb2d7e15f793f060a21b32f297",
)
