# ComfyUI Model Downloader

Fast bulk downloader for ComfyUI workflow template models. Downloads all models required by ComfyUI's built-in workflow templates directly from HuggingFace.

## Features

- **Fast downloads** - Uses `hf_transfer` for parallel, accelerated downloads (500+ MB/s possible)
- **Smart verification** - Checks file sizes to detect incomplete/corrupted downloads
- **Resume support** - Interrupted downloads can be resumed by running again
- **Category filtering** - Download only specific model types (checkpoints, loras, etc.)
- **Dry-run mode** - See what would be downloaded before committing
- **Auto-detection** - Finds your ComfyUI installation and model paths automatically
- **Retry logic** - Automatic retries with exponential backoff for failed downloads

## Installation

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/comfyui-model-downloader.git
cd comfyui-model-downloader

# Install dependencies
pip install huggingface_hub hf_transfer

# Optional: Login to HuggingFace for gated models
huggingface-cli login
```

## Usage

### Basic Usage

```bash
# Download all missing models (auto-detects ComfyUI path)
python comfyui_model_downloader.py

# Specify output directory
python comfyui_model_downloader.py --output /path/to/models

# Specify ComfyUI installation path
python comfyui_model_downloader.py --comfyui-path /path/to/ComfyUI
```

### Dry Run (Preview)

```bash
# See what would be downloaded without actually downloading
python comfyui_model_downloader.py --dry-run
```

### Filter by Category

```bash
# List available categories
python comfyui_model_downloader.py --list-categories

# Download only checkpoints
python comfyui_model_downloader.py --category checkpoints

# Download multiple categories
python comfyui_model_downloader.py --category loras vae text_encoders
```

### Verify Existing Files

```bash
# Check if existing files are complete (no downloading)
python comfyui_model_downloader.py --verify
```

### All Options

```
usage: comfyui_model_downloader.py [-h] [-o OUTPUT] [-c CATEGORY [CATEGORY ...]]
                                   [--comfyui-path COMFYUI_PATH] [--dry-run]
                                   [--verify] [--no-verify-sizes] [--retries RETRIES]
                                   [--token TOKEN] [--list-categories]

Options:
  -o, --output PATH        Output directory for models
  -c, --category CAT       Only download specific categories
  --comfyui-path PATH      Path to ComfyUI installation
  --dry-run                Show what would be downloaded
  --verify                 Only verify existing files
  --no-verify-sizes        Skip size verification (faster)
  --retries N              Retry attempts for failed downloads (default: 3)
  --token TOKEN            HuggingFace token (or set HF_TOKEN env var)
  --list-categories        List available categories and exit
```

## Available Categories

| Category | Description |
|----------|-------------|
| `checkpoints` | Full model checkpoints (SD 1.5, SDXL, Flux, etc.) |
| `diffusion_models` | Diffusion/UNET models |
| `text_encoders` | CLIP, T5, LLaMA text encoders |
| `vae` | VAE models |
| `loras` | LoRA adapters |
| `controlnet` | ControlNet models |
| `clip_vision` | CLIP vision models |
| `upscale_models` | Upscaler models |
| `embeddings` | Textual inversion embeddings |

## Environment Variables

| Variable | Description |
|----------|-------------|
| `HF_TOKEN` | HuggingFace API token for gated models |
| `HF_HUB_ENABLE_HF_TRANSFER` | Set to `1` to enable fast transfers (default) |
| `HF_HOME` | HuggingFace cache directory |

## How It Works

1. Scans ComfyUI's installed workflow templates for model references
2. Extracts model URLs from the `properties.models` field in workflow JSON
3. Checks which models are missing or incomplete in your models directory
4. Downloads missing models from HuggingFace with verification

## Disk Space Requirements

The complete set of models is approximately **~1 TB**. You can use category filters to download only what you need:

| Category | Approximate Size |
|----------|-----------------|
| checkpoints | ~200 GB |
| diffusion_models | ~500 GB |
| text_encoders | ~150 GB |
| loras | ~50 GB |
| vae | ~30 GB |
| Others | ~70 GB |

## Troubleshooting

### "No workflow templates found"

Make sure ComfyUI is installed with the workflow templates package:
```bash
pip install comfyui-workflow-templates
```

### Slow downloads

Ensure `hf_transfer` is installed and enabled:
```bash
pip install hf_transfer
export HF_HUB_ENABLE_HF_TRANSFER=1
```

### Authentication errors

Some models require HuggingFace authentication:
```bash
huggingface-cli login
# or
export HF_TOKEN=hf_xxxxx
```

### Incomplete files detected

Run the script again - it will automatically re-download incomplete files.

## Author

**Richard Young** - richard@deepneuro.ai

## License

MIT License - See [LICENSE](LICENSE) for details.

## Contributing

Contributions welcome! Please open an issue or PR.

## Acknowledgments

- [ComfyUI](https://github.com/comfyanonymous/ComfyUI) for the amazing UI
- [HuggingFace](https://huggingface.co) for model hosting
- [hf_transfer](https://github.com/huggingface/hf_transfer) for fast downloads
