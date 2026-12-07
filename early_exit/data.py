"""Fashion-MNIST loading from the official IDX files, with checksum verification and a frozen split."""

import gzip
import hashlib
import struct
import urllib.request
from pathlib import Path

import numpy as np
import torch

from early_exit import config

BASE_URL = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
FILES = {  # official MD5s from github.com/zalandoresearch/fashion-mnist README
    "train-images-idx3-ubyte.gz": "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
    "train-labels-idx1-ubyte.gz": "25c81989df183df01b3e8a0aad5dffbe",
    "t10k-images-idx3-ubyte.gz": "bef4ecab320f06d8554ea6380940ec79",
    "t10k-labels-idx1-ubyte.gz": "bb300cfdad3c16e7a12a480ee83cd310",
}
CLASSES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]
DEFAULT_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def download(data_dir: Path = DEFAULT_DIR) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    for name, md5 in FILES.items():
        path = data_dir / name
        if not path.exists():
            print(f"downloading {name}")
            urllib.request.urlretrieve(BASE_URL + name, path)
        if _md5(path) != md5:
            raise RuntimeError(f"checksum mismatch for {path}")
    print("all four files present and checksums match")


def _read_idx(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        raw = f.read()
    magic, = struct.unpack(">I", raw[:4])
    ndim = magic & 0xFF
    dims = struct.unpack(">" + "I" * ndim, raw[4 : 4 + 4 * ndim])
    return np.frombuffer(raw, dtype=np.uint8, offset=4 + 4 * ndim).reshape(dims)


def load_split(split: str, data_dir: Path = DEFAULT_DIR) -> tuple[np.ndarray, np.ndarray]:
    prefix = {"train": "train", "test": "t10k"}[split]
    for name, md5 in FILES.items():
        if name.startswith(prefix) and _md5(data_dir / name) != md5:
            raise RuntimeError(f"checksum mismatch for {name}; run `python -m early_exit.data`")
    x = _read_idx(data_dir / f"{prefix}-images-idx3-ubyte.gz")
    y = _read_idx(data_dir / f"{prefix}-labels-idx1-ubyte.gz")
    return x, y.astype(np.int64)


def train_val_indices(labels: np.ndarray, seed: int = config.SEED, val_size: int = config.VAL_SIZE):
    """Stratified split of the official training set. Deterministic in (labels, seed)."""
    rng = np.random.default_rng(seed)
    per_class = val_size // len(CLASSES)
    val = []
    for c in range(len(CLASSES)):
        idx = np.flatnonzero(labels == c)
        val.append(rng.choice(idx, size=per_class, replace=False))
    val = np.sort(np.concatenate(val))
    train = np.setdiff1d(np.arange(len(labels)), val)
    return train, val


def to_tensor(x: np.ndarray) -> torch.Tensor:
    """uint8 (N,28,28) -> normalized float32 (N,1,28,28)."""
    t = torch.from_numpy(x.astype(np.float32) / 255.0).unsqueeze(1)
    return (t - config.NORM_MEAN) / config.NORM_STD


def load_tensors(data_dir: Path = DEFAULT_DIR) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    xtr, ytr = load_split("train", data_dir)
    xte, yte = load_split("test", data_dir)
    tr, va = train_val_indices(ytr)
    return {
        "train": (to_tensor(xtr[tr]), torch.from_numpy(ytr[tr])),
        "val": (to_tensor(xtr[va]), torch.from_numpy(ytr[va])),
        "test": (to_tensor(xte), torch.from_numpy(yte)),
    }


if __name__ == "__main__":
    download()
