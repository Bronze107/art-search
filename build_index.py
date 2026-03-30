from __future__ import annotations

import argparse
from pathlib import Path


DEFAULT_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif")


def log_step(message: str) -> None:
    print(f"[build_index] {message}", flush=True)


def import_core():
    log_step("Importing search core modules")
    from art_search.core import (
        build_faiss_index,
        collect_image_paths,
        encode_images,
        load_model,
        make_records,
        save_index,
        write_metadata,
    )

    return {
        "build_faiss_index": build_faiss_index,
        "collect_image_paths": collect_image_paths,
        "encode_images": encode_images,
        "load_model": load_model,
        "make_records": make_records,
        "save_index": save_index,
        "write_metadata": write_metadata,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a FAISS index for local art assets.")
    parser.add_argument("--source", required=True, help="Source folder containing image assets.")
    parser.add_argument("--data-dir", default="data", help="Directory to store index and metadata.")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size for image encoding.")
    parser.add_argument("--model-dir", help="Optional local model directory. If omitted, load from Hugging Face.")
    parser.add_argument("--cache-dir", help="Optional Hugging Face cache directory.")
    parser.add_argument(
        "--extensions",
        nargs="+",
        default=list(DEFAULT_EXTENSIONS),
        help="Allowed image extensions.",
    )
    return parser.parse_args()


def main() -> None:
    log_step("Parsing arguments")
    args = parse_args()
    source_dir = Path(args.source).expanduser().resolve()
    data_dir = Path(args.data_dir).expanduser().resolve()
    data_dir.mkdir(parents=True, exist_ok=True)

    if not source_dir.exists():
        raise FileNotFoundError(f"Source directory not found: {source_dir}")

    core = import_core()

    log_step(f"Scanning source directory: {source_dir}")
    image_paths = core["collect_image_paths"](source_dir, args.extensions)
    if not image_paths:
        raise RuntimeError(f"No matching image files found under: {source_dir}")

    log_step(f"Found {len(image_paths)} images")
    log_step("Loading jina-clip-v2 model")
    model, device, model_source, cache_path = core["load_model"](
        model_dir=args.model_dir,
        cache_dir=args.cache_dir,
    )
    log_step(f"Loaded model on device: {device}")
    log_step(f"Model source: {model_source}")
    log_step(f"Cache directory: {cache_path}")

    log_step(f"Encoding images with batch size {args.batch_size}")
    embeddings = core["encode_images"](model, image_paths, batch_size=args.batch_size)
    log_step(f"Encoded {len(image_paths)} images into shape {embeddings.shape}")

    log_step("Building FAISS index")
    index = core["build_faiss_index"](embeddings)
    records = core["make_records"](image_paths)

    index_path = data_dir / "index.faiss"
    metadata_path = data_dir / "metadata.jsonl"

    log_step("Writing index and metadata")
    core["save_index"](index, index_path)
    core["write_metadata"](records, metadata_path)

    log_step(f"Saved index to {index_path}")
    log_step(f"Saved metadata to {metadata_path}")


if __name__ == "__main__":
    main()
