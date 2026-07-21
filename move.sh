#!/usr/bin/env bash
set -euo pipefail

# Move results/codes and results/pictures (with all contents) into ../recycle_bin

SRC_DIR="results"
DEST_DIR="../recycle_bin"

FOLDERS=("codes" "pictures")

mkdir -p "$DEST_DIR"

for folder in "${FOLDERS[@]}"; do
    src_path="$SRC_DIR/$folder"
    if [ -d "$src_path" ]; then
        # If destination already has a folder with the same name, merge/move contents in
        if [ -d "$DEST_DIR/$folder" ]; then
            echo "Destination $DEST_DIR/$folder already exists, moving contents into it..."
            mv "$src_path"/* "$DEST_DIR/$folder"/ 2>/dev/null || true
            rmdir "$src_path"
        else
            mv "$src_path" "$DEST_DIR/"
        fi
        echo "Moved $src_path -> $DEST_DIR/$folder"
    else
        echo "Warning: $src_path does not exist, skipping."
    fi
done

echo "Done."