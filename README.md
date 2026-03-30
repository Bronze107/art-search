# Art Search

Local image retrieval with `jina-clip-v2 + FAISS + Gradio`.

Features:
- Text-to-image search
- Image-to-image search
- Batch indexing for a local image folder

## Setup

Create and activate a virtual environment:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If you have an NVIDIA GPU, install a CUDA-enabled PyTorch build first.
Example for CUDA 12.1:

```powershell
py -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

Then install the rest of the dependencies:

```powershell
py -m pip install -r requirements.txt
```

Notes:
- `requirements.txt` intentionally does not pin `torch` or `torchvision`.
- This avoids replacing a working CUDA build with a CPU-only build.
- Keep `torch` and `torchvision` on compatible versions.
- A stable range for this project is `transformers>=4.49,<5`.

## Build The Index

Basic usage:

```powershell
py build_index.py --source "D:\Your\ArtAssets"
```

Use a local model directory:

```powershell
py build_index.py --source "D:\Your\ArtAssets" --model-dir "D:\hf_models\jina-clip-v2"
```

Use a custom cache directory:

```powershell
py build_index.py --source "D:\Your\ArtAssets" --cache-dir "D:\hf_cache"
```

Common options:
- `--source`: source image folder
- `--data-dir`: output folder for index files, default `./data`
- `--batch-size`: encoding batch size, default `8`
- `--extensions`: allowed image extensions
- `--model-dir`: load the model from a local directory
- `--cache-dir`: custom Hugging Face cache directory

Generated files:
- `data/index.faiss`
- `data/metadata.jsonl`

## Run The UI

```powershell
py app.py
```

Specify index and model locations:

```powershell
py app.py --data-dir "C:\Users\adminzdt\Documents\CodexProjs\art-search\data" --model-dir "D:\hf_models\jina-clip-v2" --cache-dir "D:\hf_cache"
```

## Model Download Tips

If downloading the model from Hugging Face is slow or unreliable, you can use one or more of these options.

Use a custom cache directory so partial downloads can be reused:

```powershell
$env:HF_HOME="D:\hf_cache"
$env:TRANSFORMERS_CACHE="D:\hf_cache"
```

Use an HTTP or HTTPS proxy in PowerShell:

```powershell
$env:HTTP_PROXY="http://127.0.0.1:7890"
$env:HTTPS_PROXY="http://127.0.0.1:7890"
```

Use a Hugging Face mirror endpoint:

```powershell
$env:HF_ENDPOINT="https://your-hf-mirror.example.com"
```

Then run the index build command in the same terminal:

```powershell
py build_index.py --source "D:\Your\ArtAssets" --cache-dir "D:\hf_cache"
```

You can also download the model to a local directory first, then load it with `--model-dir`:

```powershell
py build_index.py --source "D:\Your\ArtAssets" --model-dir "D:\hf_models\jina-clip-v2" --cache-dir "D:\hf_cache"
```

## Troubleshooting

- If the script reports a missing package such as `requests`, `timm`, `torchvision`, or `einops`, run `py -m pip install -r requirements.txt`.
- If you see `Tensor.item() cannot be called on meta tensors`, make sure you are using `transformers<5`.
- If the model downloads slowly, use a custom cache directory so interrupted downloads can resume.
- If the model loads on CPU instead of CUDA, verify that your virtual environment contains a CUDA-enabled PyTorch build.
