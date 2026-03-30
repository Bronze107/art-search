from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

import faiss
import numpy as np
import torch
from PIL import Image, ImageOps
from tqdm import tqdm
from transformers import AutoModel


MODEL_NAME = "jinaai/jina-clip-v2"
DEFAULT_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif")


@dataclass
class ImageRecord:
    path: str
    filename: str
    parent: str


def collect_image_paths(source_dir: Path, extensions: Sequence[str] = DEFAULT_EXTENSIONS) -> list[Path]:
    allowed = {ext.lower() if ext.startswith(".") else f".{ext.lower()}" for ext in extensions}
    return sorted(
        path for path in source_dir.rglob("*") if path.is_file() and path.suffix.lower() in allowed
    )


def resolve_cache_dir(cache_dir: str | None = None) -> Path:
    if cache_dir:
        return Path(cache_dir).expanduser().resolve()

    env_cache = os.getenv("HF_HOME") or os.getenv("TRANSFORMERS_CACHE") or os.getenv("HUGGINGFACE_HUB_CACHE")
    if env_cache:
        return Path(env_cache).expanduser().resolve()

    return Path.home() / ".cache" / "huggingface"


def load_model(model_name: str = MODEL_NAME, model_dir: str | None = None, cache_dir: str | None = None):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cache_path = resolve_cache_dir(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)

    source = Path(model_dir).expanduser().resolve() if model_dir else model_name
    model = AutoModel.from_pretrained(
        str(source),
        trust_remote_code=True,
        cache_dir=str(cache_path),
        low_cpu_mem_usage=False,
        device_map=None,
        torch_dtype=torch.float32,
    )
    model = model.to(device)
    model.eval()
    return model, device, str(source), cache_path


def open_rgb_image(path: Path) -> Image.Image:
    image = Image.open(path)
    image = ImageOps.exif_transpose(image)
    return image.convert("RGB")


def normalize_embeddings(vectors: np.ndarray) -> np.ndarray:
    array = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    norms = np.clip(norms, a_min=1e-12, a_max=None)
    return array / norms


def encode_images(model, image_paths: Sequence[Path], batch_size: int = 8, show_progress: bool = True) -> np.ndarray:
    batches: list[np.ndarray] = []
    total_images = len(image_paths)
    iterator = range(0, total_images, batch_size)
    progress = None
    if show_progress:
        progress = tqdm(
            iterator,
            total=ceil_div(total_images, batch_size),
            desc="Encoding images",
            unit="batch",
        )
        iterator = progress

    for start in iterator:
        batch_paths = image_paths[start : start + batch_size]
        if progress is not None and batch_paths:
            progress.set_postfix_str(
                f"images={start + 1}-{start + len(batch_paths)}/{total_images} "
                f"last={batch_paths[-1].name}"
            )
        images = [open_rgb_image(path) for path in batch_paths]
        with torch.inference_mode():
            embeddings = model.encode_image(images)
        batches.append(np.asarray(embeddings, dtype=np.float32))
    return normalize_embeddings(np.vstack(batches))


def ceil_div(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def encode_text(model, query: str) -> np.ndarray:
    with torch.inference_mode():
        embeddings = model.encode_text([query])
    return normalize_embeddings(np.asarray(embeddings, dtype=np.float32))


def encode_query_image(model, image: Image.Image) -> np.ndarray:
    rgb_image = ImageOps.exif_transpose(image).convert("RGB")
    with torch.inference_mode():
        embeddings = model.encode_image([rgb_image])
    return normalize_embeddings(np.asarray(embeddings, dtype=np.float32))


def build_faiss_index(vectors: np.ndarray) -> faiss.IndexFlatIP:
    dimension = vectors.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(vectors)
    return index


def write_metadata(records: Iterable[ImageRecord], output_path: Path) -> None:
    with output_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")


def read_metadata(input_path: Path) -> list[ImageRecord]:
    records: list[ImageRecord] = []
    with input_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            data = json.loads(line)
            records.append(ImageRecord(**data))
    return records


def save_index(index: faiss.Index, output_path: Path) -> None:
    faiss.write_index(index, str(output_path))


def load_index(index_path: Path) -> faiss.Index:
    return faiss.read_index(str(index_path))


def make_records(image_paths: Sequence[Path]) -> list[ImageRecord]:
    return [
        ImageRecord(
            path=str(path.resolve()),
            filename=path.name,
            parent=str(path.parent.resolve()),
        )
        for path in image_paths
    ]
