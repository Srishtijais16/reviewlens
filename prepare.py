"""Download verified research assets; never extract archive-controlled paths."""
import hashlib
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "runtime"
ASSETS = [
    ("dinov2.onnx", "https://huggingface.co/Xenova/dinov2-small/resolve/c2bb04a51fab207c420665f1946016107bffc701/onnx/model_quantized.onnx", "3afdc8bc63b50558d6e5770f5b799bb82455c2311183a2de43803f343a29d917"),
    ("coil.zip", "https://www.cs.columbia.edu/CAVE/databases/SLAM_coil-20_coil-100/coil-20/coil-20-proc.zip", "517c5594820eb40066ba0ff6842e7f09392bf7fde849bf9cb9c28445b0f29e88"),
]

def prepare():
    DATA.mkdir(exist_ok=True)
    for name, url, checksum in ASSETS:
        path = DATA / name
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == checksum:
            continue
        with urlopen(url, timeout=90) as response:
            raw = response.read()
        if hashlib.sha256(raw).hexdigest() != checksum:
            raise ValueError(f"Unexpected checksum for {name}")
        temp = path.with_suffix(".part")
        temp.write_bytes(raw)
        temp.replace(path)
    print("Model and benchmark assets ready.")

if __name__ == "__main__":
    prepare()
