from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import gradio as gr
from PIL import Image

from art_search.core import (
    encode_query_image,
    encode_text,
    load_index,
    load_model,
    read_metadata,
)


DATA_DIR = Path(__file__).resolve().parent / "data"
INDEX_PATH = DATA_DIR / "index.faiss"
METADATA_PATH = DATA_DIR / "metadata.jsonl"


class SearchEngine:
    def __init__(
        self,
        index_path: Path,
        metadata_path: Path,
        model_dir: str | None = None,
        cache_dir: str | None = None,
    ):
        if not index_path.exists():
            raise FileNotFoundError(f"Index file not found: {index_path}")
        if not metadata_path.exists():
            raise FileNotFoundError(f"Metadata file not found: {metadata_path}")

        self.index = load_index(index_path)
        self.metadata = read_metadata(metadata_path)
        self.model, self.device, self.model_source, self.cache_path = load_model(
            model_dir=model_dir,
            cache_dir=cache_dir,
        )

    def search_by_text(self, query: str, top_k: int):
        if not query.strip():
            return [], "Please enter a search query."

        query_embedding = encode_text(self.model, query)
        scores, indices = self.index.search(query_embedding, int(top_k))
        return format_results(self.metadata, scores[0], indices[0]), ""

    def search_by_image(self, image: Optional[Image.Image], top_k: int):
        if image is None:
            return [], "Please upload a reference image first."

        query_embedding = encode_query_image(self.model, image)
        scores, indices = self.index.search(query_embedding, int(top_k))
        return format_results(self.metadata, scores[0], indices[0]), ""


def format_results(metadata, scores, indices):
    gallery_items = []
    for score, idx in zip(scores, indices):
        if idx < 0 or idx >= len(metadata):
            continue
        record = metadata[idx]
        caption = f"{record.filename}\nscore={score:.4f}\n{record.parent}"
        gallery_items.append((record.path, caption))
    return gallery_items


ENGINE: Optional[SearchEngine] = None
ARGS: Optional[argparse.Namespace] = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch the local art search UI.")
    parser.add_argument("--data-dir", default=str(DATA_DIR), help="Directory containing index.faiss and metadata.jsonl.")
    parser.add_argument("--model-dir", help="Optional local model directory. If omitted, load from Hugging Face.")
    parser.add_argument("--cache-dir", help="Optional Hugging Face cache directory.")
    parser.add_argument("--host", default="127.0.0.1", help="Host for the Gradio server.")
    parser.add_argument("--port", type=int, default=7860, help="Port for the Gradio server.")
    return parser.parse_args()


def get_engine() -> SearchEngine:
    global ENGINE
    if ENGINE is None:
        data_dir = Path(ARGS.data_dir).expanduser().resolve()
        index_path = data_dir / "index.faiss"
        metadata_path = data_dir / "metadata.jsonl"
        ENGINE = SearchEngine(
            index_path,
            metadata_path,
            model_dir=ARGS.model_dir,
            cache_dir=ARGS.cache_dir,
        )
    return ENGINE


def search_by_text(query: str, top_k: int):
    try:
        return get_engine().search_by_text(query, top_k)
    except FileNotFoundError as exc:
        return [], f"Index is not ready yet: {exc}"


def search_by_image(image: Optional[Image.Image], top_k: int):
    try:
        return get_engine().search_by_image(image, top_k)
    except FileNotFoundError as exc:
        return [], f"Index is not ready yet: {exc}"


with gr.Blocks(title="Art Search") as demo:
    gr.Markdown("# Art Search")
    gr.Markdown(
        "Local image retrieval with `jina-clip-v2 + FAISS`. "
        "Build the index first with `py build_index.py --source PATH`."
    )

    with gr.Tab("Text Search"):
        text_query = gr.Textbox(label="Query", placeholder="Example: red mecha, cyberpunk, side-view concept art")
        text_top_k = gr.Slider(label="Top K", minimum=5, maximum=50, value=12, step=1)
        text_button = gr.Button("Search")
        text_message = gr.Markdown()
        text_gallery = gr.Gallery(label="Results", columns=4, height=640)
        text_button.click(
            fn=search_by_text,
            inputs=[text_query, text_top_k],
            outputs=[text_gallery, text_message],
        )

    with gr.Tab("Image Search"):
        image_query = gr.Image(label="Reference Image", type="pil")
        image_top_k = gr.Slider(label="Top K", minimum=5, maximum=50, value=12, step=1)
        image_button = gr.Button("Find Similar Images")
        image_message = gr.Markdown()
        image_gallery = gr.Gallery(label="Similar Images", columns=4, height=640)
        image_button.click(
            fn=search_by_image,
            inputs=[image_query, image_top_k],
            outputs=[image_gallery, image_message],
        )


if __name__ == "__main__":
    ARGS = parse_args()
    demo.launch(server_name=ARGS.host, server_port=ARGS.port)
