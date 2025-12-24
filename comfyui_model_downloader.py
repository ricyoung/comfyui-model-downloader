#!/usr/bin/env python3
"""
ComfyUI Model Downloader

Downloads all models required by ComfyUI's built-in workflow templates.
Uses HuggingFace's hf_transfer for fast parallel downloads.

Author: Richard Young <richard@deepneuro.ai>
Repository: https://github.com/YOUR_USERNAME/comfyui-model-downloader
License: MIT

Usage:
    python comfyui_model_downloader.py                    # Download all missing models
    python comfyui_model_downloader.py --dry-run          # Show what would be downloaded
    python comfyui_model_downloader.py --category loras   # Only download LoRAs
    python comfyui_model_downloader.py --verify           # Verify existing files only

Requirements:
    pip install huggingface_hub hf_transfer

Authentication:
    huggingface-cli login
    # or
    export HF_TOKEN=hf_xxxxx
"""

import os
import sys
import json
import glob
import shutil
import argparse
import time
from pathlib import Path
from typing import Optional, Tuple, List, Dict
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor, as_completed

# Enable hf_transfer for faster downloads
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

try:
    from huggingface_hub import hf_hub_download, get_hf_file_metadata, hf_hub_url
    HF_AVAILABLE = True
except ImportError:
    HF_AVAILABLE = False


@dataclass
class ModelInfo:
    name: str
    directory: str
    url: str
    repo_id: Optional[str] = None
    filename: Optional[str] = None
    revision: Optional[str] = None
    expected_size: Optional[int] = None


def parse_hf_url(url: str) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """Parse HuggingFace URL to extract repo_id, filename, and revision."""
    url = url.split('?')[0]  # Remove query params

    if 'huggingface.co/' not in url:
        return None, None, None

    parts = url.split('huggingface.co/')[1].split('/')

    if 'resolve' in parts:
        resolve_idx = parts.index('resolve')
        repo_id = '/'.join(parts[:resolve_idx])
        revision = parts[resolve_idx + 1]
        filename = '/'.join(parts[resolve_idx + 2:])
        return repo_id, filename, revision

    return None, None, None


def find_comfyui_paths() -> Tuple[Optional[Path], Optional[Path]]:
    """Auto-detect ComfyUI installation paths."""
    # Common locations
    candidates = [
        Path("/data/ComfyUI"),
        Path.home() / "ComfyUI",
        Path("/opt/ComfyUI"),
        Path.cwd() / "ComfyUI",
        Path.cwd(),
    ]

    for path in candidates:
        if (path / "folder_paths.py").exists() or (path / "main.py").exists():
            return path, path / "models"

    return None, None


def find_template_paths(comfyui_path: Optional[Path] = None) -> List[Path]:
    """Find ComfyUI workflow template JSON files."""
    patterns = []

    if comfyui_path:
        # Check venv site-packages
        venv_patterns = [
            comfyui_path / "venv/lib/python*/site-packages/comfyui_workflow_templates*/templates/*.json",
            comfyui_path / ".venv/lib/python*/site-packages/comfyui_workflow_templates*/templates/*.json",
        ]
        for pattern in venv_patterns:
            patterns.extend(glob.glob(str(pattern), recursive=True))

    # System site-packages
    try:
        import site
        for sp in site.getsitepackages():
            patterns.extend(glob.glob(f"{sp}/comfyui_workflow_templates*/templates/*.json"))
    except:
        pass

    return [Path(p) for p in patterns]


def extract_models_from_templates(template_paths: List[Path]) -> List[ModelInfo]:
    """Extract all model information from workflow templates."""
    all_models: Dict[Tuple[str, str], ModelInfo] = {}

    def extract(obj):
        if isinstance(obj, dict):
            if "models" in obj.get("properties", {}):
                for model in obj["properties"]["models"]:
                    if isinstance(model, dict) and "url" in model:
                        key = (model.get("directory", ""), model.get("name", ""))
                        if key not in all_models:
                            repo_id, filename, revision = parse_hf_url(model["url"])
                            all_models[key] = ModelInfo(
                                name=model.get("name", ""),
                                directory=model.get("directory", ""),
                                url=model.get("url", ""),
                                repo_id=repo_id,
                                filename=filename,
                                revision=revision,
                            )
            for v in obj.values():
                extract(v)
        elif isinstance(obj, list):
            for item in obj:
                extract(item)

    for template_file in template_paths:
        try:
            with open(template_file, 'r') as f:
                extract(json.load(f))
        except Exception:
            pass

    return list(all_models.values())


def get_remote_size(model: ModelInfo, token: Optional[str] = None) -> Optional[int]:
    """Get expected file size from HuggingFace."""
    if not model.repo_id or not model.filename:
        return None
    try:
        url = hf_hub_url(repo_id=model.repo_id, filename=model.filename, revision=model.revision or "main")
        metadata = get_hf_file_metadata(url, token=token)
        return metadata.size
    except Exception:
        return None


def check_disk_space(path: Path, required_bytes: int) -> Tuple[bool, int]:
    """Check if enough disk space is available."""
    try:
        stat = shutil.disk_usage(path)
        return stat.free >= required_bytes, stat.free
    except Exception:
        return True, 0  # Assume OK if we can't check


def format_size(size_bytes: int) -> str:
    """Format bytes as human-readable string."""
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if size_bytes < 1024:
            return f"{size_bytes:.2f} {unit}"
        size_bytes /= 1024
    return f"{size_bytes:.2f} PB"


def format_time(seconds: float) -> str:
    """Format seconds as human-readable string."""
    if seconds < 60:
        return f"{seconds:.0f}s"
    elif seconds < 3600:
        return f"{seconds/60:.0f}m {seconds%60:.0f}s"
    else:
        return f"{seconds/3600:.0f}h {(seconds%3600)/60:.0f}m"


class ModelDownloader:
    def __init__(
        self,
        output_dir: Path,
        comfyui_path: Optional[Path] = None,
        token: Optional[str] = None,
        verify_sizes: bool = True,
        dry_run: bool = False,
        categories: Optional[List[str]] = None,
        max_retries: int = 3,
    ):
        self.output_dir = Path(output_dir)
        self.comfyui_path = comfyui_path
        self.token = token or os.environ.get('HF_TOKEN')
        self.verify_sizes = verify_sizes
        self.dry_run = dry_run
        self.categories = [c.lower() for c in categories] if categories else None
        self.max_retries = max_retries

        # Also check local ComfyUI models folder
        self.alt_model_dir = comfyui_path / "models" if comfyui_path else None

    def get_local_path(self, model: ModelInfo) -> Path:
        """Get the local path where model should be saved."""
        return self.output_dir / model.directory / model.name

    def check_model_status(self, model: ModelInfo) -> Tuple[str, Optional[int], Optional[int]]:
        """Check if model exists and is complete. Returns: ('missing'|'incomplete'|'ok', local_size, expected_size)"""
        local_path = self.get_local_path(model)
        alt_path = self.alt_model_dir / model.directory / model.name if self.alt_model_dir else None

        # Check both possible locations
        existing_path = None
        if local_path.exists():
            existing_path = local_path
        elif alt_path and alt_path.exists():
            existing_path = alt_path

        if not existing_path:
            return 'missing', None, None

        local_size = existing_path.stat().st_size

        if self.verify_sizes:
            expected_size = get_remote_size(model, self.token)
            if expected_size and local_size != expected_size:
                return 'incomplete', local_size, expected_size

        return 'ok', local_size, None

    def download_model(self, model: ModelInfo, progress_str: str = "") -> Tuple[bool, str]:
        """Download a single model. Returns (success, message)."""
        if not model.repo_id:
            return False, "Not a HuggingFace URL"

        dest_dir = self.output_dir / model.directory
        dest_path = dest_dir / model.name

        if self.dry_run:
            return True, "Would download (dry-run)"

        dest_dir.mkdir(parents=True, exist_ok=True)

        # Remove incomplete file if exists
        if dest_path.exists():
            dest_path.unlink()

        for attempt in range(self.max_retries):
            try:
                downloaded_path = hf_hub_download(
                    repo_id=model.repo_id,
                    filename=model.filename,
                    revision=model.revision or "main",
                    token=self.token,
                    force_download=(attempt > 0),  # Force on retry
                )

                # Copy to final destination
                shutil.copy2(downloaded_path, dest_path)

                size = dest_path.stat().st_size
                return True, f"Downloaded {format_size(size)}"

            except Exception as e:
                if attempt < self.max_retries - 1:
                    time.sleep(2 ** attempt)  # Exponential backoff
                    continue
                return False, f"Failed after {self.max_retries} attempts: {e}"

        return False, "Unknown error"

    def run(self) -> Dict:
        """Run the download process. Returns stats dict."""
        print("=" * 60)
        print("ComfyUI Model Downloader")
        print("=" * 60)

        if not HF_AVAILABLE:
            print("ERROR: huggingface_hub not installed")
            print("Run: pip install huggingface_hub hf_transfer")
            return {"error": "missing_dependencies"}

        # Show config
        print(f"Output: {self.output_dir}")
        print(f"Token: {'*' * 10 + self.token[-4:] if self.token else 'Not set (some models may fail)'}")
        print(f"hf_transfer: {os.environ.get('HF_HUB_ENABLE_HF_TRANSFER', 'disabled')}")
        print(f"Verify sizes: {self.verify_sizes}")
        print(f"Dry run: {self.dry_run}")
        if self.categories:
            print(f"Categories: {', '.join(self.categories)}")
        print()

        # Find templates
        print("Scanning for workflow templates...")
        template_paths = find_template_paths(self.comfyui_path)
        if not template_paths:
            print("ERROR: No workflow templates found!")
            print("Make sure ComfyUI is installed with workflow templates.")
            return {"error": "no_templates"}

        print(f"Found {len(template_paths)} template files")

        # Extract models
        all_models = extract_models_from_templates(template_paths)
        print(f"Found {len(all_models)} unique models")

        # Filter by category
        if self.categories:
            all_models = [m for m in all_models if m.directory.lower() in self.categories]
            print(f"Filtered to {len(all_models)} models in categories: {', '.join(self.categories)}")

        if not all_models:
            print("No models to process!")
            return {"total": 0}

        # Check status of each model
        print("\nChecking existing files...")
        to_download = []
        ok_count = 0
        total_download_size = 0

        for model in all_models:
            status, local_size, expected_size = self.check_model_status(model)
            if status == 'missing':
                to_download.append(model)
                if self.verify_sizes:
                    size = get_remote_size(model, self.token)
                    if size:
                        model.expected_size = size
                        total_download_size += size
            elif status == 'incomplete':
                print(f"  INCOMPLETE: {model.name} ({format_size(local_size)} / {format_size(expected_size)})")
                to_download.append(model)
                if expected_size and local_size:
                    total_download_size += (expected_size - local_size)
            else:
                ok_count += 1

        print(f"\nAlready complete: {ok_count}")
        print(f"Need to download: {len(to_download)}")

        if total_download_size > 0:
            print(f"Estimated download size: {format_size(total_download_size)}")

            # Check disk space
            has_space, free_space = check_disk_space(self.output_dir, total_download_size)
            print(f"Free disk space: {format_size(free_space)}")
            if not has_space:
                print("WARNING: May not have enough disk space!")

        if not to_download:
            print("\nAll models verified and complete!")
            return {"total": len(all_models), "ok": ok_count, "downloaded": 0, "failed": 0}

        # Download
        print(f"\n{'[DRY RUN] Would download:' if self.dry_run else 'Downloading to:'} {self.output_dir}")
        print("=" * 60)

        stats = {"downloaded": 0, "failed": 0, "failed_models": []}
        start_time = time.time()

        for idx, model in enumerate(to_download, 1):
            progress = f"[{idx}/{len(to_download)}]"
            print(f"\n{progress} {model.name}")
            print(f"  {model.directory}/ | {model.repo_id}")

            success, message = self.download_model(model, progress)

            if success:
                print(f"  OK: {message}")
                stats["downloaded"] += 1
            else:
                print(f"  FAILED: {message}")
                stats["failed"] += 1
                stats["failed_models"].append(model.name)

        elapsed = time.time() - start_time

        # Summary
        print()
        print("=" * 60)
        print("SUMMARY")
        print("=" * 60)
        print(f"Downloaded: {stats['downloaded']}")
        print(f"Failed: {stats['failed']}")
        print(f"Time: {format_time(elapsed)}")

        if stats["failed_models"]:
            print(f"Failed models: {', '.join(stats['failed_models'][:5])}")
            if len(stats["failed_models"]) > 5:
                print(f"  ... and {len(stats['failed_models']) - 5} more")

        return {
            "total": len(all_models),
            "ok": ok_count,
            **stats
        }


def main():
    parser = argparse.ArgumentParser(
        description="Download models for ComfyUI workflow templates",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s                              Download all missing models
  %(prog)s --dry-run                    Show what would be downloaded
  %(prog)s --category checkpoints       Only download checkpoints
  %(prog)s --category loras vae         Download loras and VAEs
  %(prog)s --verify                     Only verify existing files
  %(prog)s --output /path/to/models     Custom output directory

Categories: checkpoints, loras, vae, text_encoders, clip_vision,
            controlnet, diffusion_models, embeddings, upscale_models, etc.
        """
    )

    parser.add_argument(
        "-o", "--output",
        type=Path,
        help="Output directory for models (default: auto-detect or ./models)"
    )
    parser.add_argument(
        "-c", "--category",
        nargs="+",
        help="Only download specific categories (e.g., checkpoints loras)"
    )
    parser.add_argument(
        "--comfyui-path",
        type=Path,
        help="Path to ComfyUI installation (auto-detected if not specified)"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be downloaded without downloading"
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Only verify existing files, don't download"
    )
    parser.add_argument(
        "--no-verify-sizes",
        action="store_true",
        help="Skip size verification (faster but won't detect incomplete files)"
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=3,
        help="Number of retry attempts for failed downloads (default: 3)"
    )
    parser.add_argument(
        "--token",
        help="HuggingFace token (or set HF_TOKEN env var)"
    )
    parser.add_argument(
        "--list-categories",
        action="store_true",
        help="List available categories and exit"
    )

    args = parser.parse_args()

    # Auto-detect ComfyUI path
    comfyui_path = args.comfyui_path
    if not comfyui_path:
        comfyui_path, _ = find_comfyui_paths()

    # List categories if requested
    if args.list_categories:
        templates = find_template_paths(comfyui_path)
        models = extract_models_from_templates(templates)
        categories = sorted(set(m.directory for m in models))
        print("Available categories:")
        for cat in categories:
            count = sum(1 for m in models if m.directory == cat)
            print(f"  {cat}: {count} models")
        return

    # Determine output directory
    output_dir = args.output
    if not output_dir:
        # Try to find existing model directory
        if comfyui_path:
            # Check for extra_model_paths.yaml
            extra_paths = comfyui_path / "extra_model_paths.yaml"
            if extra_paths.exists():
                try:
                    import yaml
                    with open(extra_paths) as f:
                        config = yaml.safe_load(f)
                    for key, val in config.items():
                        if isinstance(val, dict) and 'base_path' in val:
                            output_dir = Path(val['base_path'])
                            break
                except:
                    pass

            if not output_dir:
                output_dir = comfyui_path / "models"
        else:
            output_dir = Path("./models")

    # Create downloader
    downloader = ModelDownloader(
        output_dir=output_dir,
        comfyui_path=comfyui_path,
        token=args.token,
        verify_sizes=not args.no_verify_sizes,
        dry_run=args.dry_run or args.verify,
        categories=args.category,
        max_retries=args.retries,
    )

    # Run
    try:
        stats = downloader.run()
        sys.exit(0 if stats.get("failed", 0) == 0 else 1)
    except KeyboardInterrupt:
        print("\n\nInterrupted! Run again to resume (completed files will be skipped).")
        sys.exit(130)


if __name__ == "__main__":
    main()
