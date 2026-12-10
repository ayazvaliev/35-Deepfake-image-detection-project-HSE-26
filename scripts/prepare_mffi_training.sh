#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
manifest=${1:-datasets/composite_full_splits.tsv.gz}
output=${2:-data/processed/mffi_training}
raw_root=${3:-data/raw/mffi_training}
python scripts/build_test_packs.py --manifest "$manifest" --manifest-metadata datasets/composite_full_splits.json --output "$output" --datasets mffi --mffi-full-splits --plan-only
python scripts/download_test_pack_sources.py --selection "$output/selection.parquet" --output "$raw_root" --datasets mffi --workers 16
python scripts/build_test_packs.py --manifest "$manifest" --manifest-metadata datasets/composite_full_splits.json --output "$output" --datasets mffi --mffi-full-splits --raw-root "$raw_root" --zip-per-split --workers 32
for partition in train validate test; do
    python scripts/validate_test_packs.py --archive "$output/mffi_${partition}.zip" --selection "$output/selection.parquet" --frozen-manifest "$manifest" --dataset mffi --partition "$partition" --require-full-partition --workers 32 --output "$output/validation.json"
done
