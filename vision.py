"""CPU-only DINOv2 embeddings and a 64-bit difference-hash baseline."""
from functools import lru_cache
from io import BytesIO
from zipfile import ZipFile
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps
from prepare import DATA

@lru_cache(maxsize=1)
def session():
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    return ort.InferenceSession(str(DATA / "dinov2.onnx"), options, providers=["CPUExecutionProvider"])

@lru_cache(maxsize=140)
def sample(object_id, view):
    if not 1 <= object_id <= 20 or not 0 <= view < 72:
        raise ValueError("Unknown object or viewpoint")
    with ZipFile(DATA / "coil.zip") as archive:
        return archive.read(f"coil-20-proc/obj{object_id}__{view}.png")

def describe(raw):
    with Image.open(BytesIO(raw)) as source:
        if source.format not in {"JPEG","PNG","WEBP"} or source.width * source.height > 12_000_000:
            raise ValueError("Choose a JPEG, PNG or WebP under 12 megapixels.")
        rgb = ImageOps.exif_transpose(source).convert("RGB")
    gray = np.asarray(rgb.convert("L").resize((9,8),Image.Resampling.LANCZOS))
    dhash = gray[:,1:] > gray[:,:-1]
    thumb = ImageOps.pad(rgb, (224,224), method=Image.Resampling.BICUBIC, color=(0,0,0))
    pixels = np.asarray(thumb, dtype=np.float32)/255
    pixels = (pixels - np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
    features = session().run(None,{"pixel_values":pixels.transpose(2,0,1)[None]})[0][0,0]
    return features/np.linalg.norm(features), dhash

def compare(a,b):
    return float(np.clip(a[0]@b[0],-1,1)), float(np.mean(a[1]==b[1]))
