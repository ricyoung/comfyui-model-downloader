#!/bin/bash
# Convenience wrapper script for comfyui_model_downloader.py
#
# Usage:
#   ./download.sh                    # Download all
#   ./download.sh --dry-run          # Preview
#   ./download.sh --category loras   # Only loras

# Enable hf_transfer for faster downloads
export HF_HUB_ENABLE_HF_TRANSFER=1

# Get the directory of this script
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Try to find Python in common locations
if command -v python3 &> /dev/null; then
    PYTHON=python3
elif command -v python &> /dev/null; then
    PYTHON=python
elif [ -f "/data/ComfyUI/venv/bin/python" ]; then
    PYTHON="/data/ComfyUI/venv/bin/python"
else
    echo "Error: Python not found"
    exit 1
fi

# Check for required packages
$PYTHON -c "import huggingface_hub" 2>/dev/null || {
    echo "Installing dependencies..."
    $PYTHON -m pip install -q huggingface_hub hf_transfer
}

# Run the downloader
exec $PYTHON "$SCRIPT_DIR/comfyui_model_downloader.py" "$@"
