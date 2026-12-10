from __future__ import annotations

import argparse
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import stat
import struct
import tempfile
import time
import zipfile

import cv2
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image, __version__ as pillow_version


HASH_KEYS = ("group_id", "image_sha256", "decoded_sha256", "crop_sha256")
FROZEN_COLUMNS = ("sample_id", "image_sample_id", "dataset", "partition", "target", "generator", *HASH_KEYS)
RECEIPT_KIND = "independent_final_png_pack_validation"


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def pixel_sha256(image):
    image = np.ascontiguousarray(image)
    return hashlib.sha256(f"{image.dtype}:{image.shape}:".encode() + image.tobytes()).hexdigest()


def file_state(path):
    value = Path(path).stat()
    return value.st_ino, value.st_size, value.st_mtime_ns


def zip64_layout(path, expected_entries):
    path = Path(path)
    size = path.stat().st_size
    with path.open("rb") as stream:
        length = min(size, 65535 + 22 + 76)
        stream.seek(size - length)
        tail = stream.read(length)
        offset = len(tail)
        while True:
            offset = tail.rfind(bytes.fromhex("504b0506"), 0, offset)
            if offset < 0:
                raise ValueError("ZIP end-of-central-directory record is absent")
            if offset + 22 <= len(tail):
                values = struct.unpack_from("<IHHHHIIH", tail, offset)
                if offset + 22 + values[-1] == len(tail):
                    break
        absolute = size - length + offset
        _, disk, directory_disk, disk_entries, entries, directory_size, directory_offset, _ = values
        if disk or directory_disk:
            raise ValueError("Multi-volume ZIP is unsupported")
        used = False
        if absolute >= 20:
            stream.seek(absolute - 20)
            locator = stream.read(20)
            if locator[:4] == bytes.fromhex("504b0607"):
                _, locator_disk, record_offset, volumes = struct.unpack("<IIQI", locator)
                if locator_disk or volumes != 1:
                    raise ValueError("Invalid ZIP64 volume locator")
                stream.seek(record_offset)
                record = stream.read(56)
                if len(record) != 56 or record[:4] != bytes.fromhex("504b0606"):
                    raise ValueError("Invalid ZIP64 end-of-central-directory record")
                parsed = struct.unpack("<IQHHIIQQQQ", record)
                if parsed[1] < 44 or parsed[4] or parsed[5] or parsed[6] != parsed[7]:
                    raise ValueError("Invalid ZIP64 central-directory accounting")
                entries, directory_size, directory_offset = parsed[7:10]
                used = True
        required = expected_entries > 65535 or size > 0xFFFFFFFF
        if required and not used:
            raise ValueError("ZIP64 is required but its records are absent")
        if entries != expected_entries:
            raise ValueError("Central-directory entry count differs from selected files")
        if directory_offset + directory_size > absolute:
            raise ValueError("ZIP central-directory bounds are invalid")
    return {"used": used, "required": required, "entries": int(entries),
            "central_directory_bytes": int(directory_size), "central_directory_offset": int(directory_offset)}


def ordered_parallel(function, values, workers):
    if workers == 1:
        yield from map(function, values)
        return
    iterator = iter(values)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        pending = deque()
        for _ in range(workers * 2):
            value = next(iterator, None)
            if value is None:
                break
            pending.append(executor.submit(function, value))
        while pending:
            yield pending.popleft().result()
            value = next(iterator, None)
            if value is not None:
                pending.append(executor.submit(function, value))


def load_frozen(path):
    with Path(path).open("rb") as stream:
        compressed = stream.read(2) == bytes.fromhex("1f8b")
    frame = pd.read_csv(path, sep="\t", compression="gzip" if compressed else None,
                        usecols=list(FROZEN_COLUMNS), dtype=str, keep_default_na=False)
    if frame.sample_id.eq("").any() or frame.sample_id.duplicated().any():
        raise ValueError("Frozen sample IDs must be unique and nonempty")
    if not frame.partition.isin(["train", "validate", "test"]).all() or not frame.target.isin(["0", "1"]).all():
        raise ValueError("Frozen partitions or targets are invalid")
    return frame


def select_expected(selection_path, frozen, dataset, partition, expected_rows=None, require_full_partition=False):
    needed = set(FROZEN_COLUMNS) | {"filename"}
    available = set(pq.read_schema(selection_path).names)
    if not needed <= available:
        raise ValueError(f"Selection lacks columns: {sorted(needed - available)}")
    columns = [*FROZEN_COLUMNS, "filename"]
    if "label_generator" in available:
        columns.append("label_generator")
    selected = pd.read_parquet(selection_path, columns=columns)
    selected = selected.loc[selected.dataset.str.casefold().eq(dataset) & selected.partition.eq(partition)].copy()
    if selected.empty or selected.sample_id.duplicated().any() or selected.crop_sha256.duplicated().any():
        raise ValueError("Selected IDs and crop pixels must be nonempty and unique")
    if expected_rows is not None and len(selected) != expected_rows:
        raise ValueError("Selection count differs from the requested final pack count")
    ids = set(selected.sample_id)
    original = frozen.loc[frozen.sample_id.isin(ids)].copy()
    if len(original) != len(selected):
        raise ValueError("Selected IDs are absent from the frozen source manifest")
    by_id = original.set_index("sample_id").to_dict("index")
    for row in selected.to_dict("records"):
        saved = by_id[row["sample_id"]]
        if saved["dataset"].casefold() != dataset or saved["partition"] != partition:
            raise ValueError("Selected row belongs to another frozen split")
        if str(int(row["target"])) != saved["target"]:
            raise ValueError("Selected target differs from the frozen target")
        for key in ("image_sample_id", "generator", *HASH_KEYS):
            if str(row[key]) != saved[key]:
                raise ValueError(f"Selected {key} differs from its frozen source row")
    if require_full_partition:
        whole = frozen.loc[frozen.dataset.str.casefold().eq(dataset) & frozen.partition.eq(partition)]
        if ids != set(whole.sample_id):
            raise ValueError("Full pack does not contain every frozen dataset/partition row")
    other = frozen.loc[~frozen.partition.eq(partition)]
    overlaps = {key: len(set(original[key]) & set(other[key])) for key in HASH_KEYS}
    if any(overlaps.values()):
        raise ValueError(f"Cross-partition frozen group/hash overlaps: {overlaps}")
    prefix = partition + "/"
    prefixed = selected.filename.str.startswith(prefix)
    if prefixed.any() and not prefixed.all():
        raise ValueError("Selection mixes prefixed and root-relative filenames")
    selected["zip_filename"] = selected.filename.str.removeprefix(prefix) if prefixed.all() else selected.filename
    if selected.zip_filename.duplicated().any() or selected.zip_filename.eq("labels.csv").any():
        raise ValueError("Selection has duplicate or reserved ZIP filenames")
    return selected, overlaps, bool(prefixed.all())


def validate_png(archive, name, frozen):
    content = archive.read(name)
    if content[:8].hex() != "89504e470d0a1a0a" or content[12:16] != b"IHDR" or len(content) < 33:
        raise ValueError(f"Selected member is not a valid PNG: {name}")
    width, height, depth, color, compression, filtering, interlace = struct.unpack(">IIBBBBB", content[16:29])
    if (width, height, depth, color, compression, filtering) != (256, 256, 8, 2, 0, 0):
        raise ValueError(f"PNG must be 256x256 8-bit RGB: {name}")
    with Image.open(io.BytesIO(content)) as image:
        if image.format != "PNG" or image.mode != "RGB" or image.size != (256, 256):
            raise ValueError(f"Pillow PNG header validation failed: {name}")
        image.verify()
    with Image.open(io.BytesIO(content)) as image:
        image.load()
        rgb = np.asarray(image)
    if rgb.dtype != np.uint8 or rgb.shape != (256, 256, 3):
        raise ValueError(f"Pillow pixel type or shape differs: {name}")
    bgr = np.ascontiguousarray(rgb[:, :, ::-1])
    expected = frozen["crop_sha256"]
    if pixel_sha256(bgr) != expected:
        raise ValueError(f"Pillow pixels differ from frozen crop SHA256: {name}")
    decoded = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
    if decoded is None or not np.array_equal(decoded, bgr) or pixel_sha256(decoded) != expected:
        raise ValueError(f"OpenCV pixels differ from Pillow or frozen crop SHA256: {name}")
    return name, hashlib.sha256(content).hexdigest(), expected, len(content)


def validate_pack(archive_path, selection_path, frozen_path, dataset, partition, workers=8,
                  expected_rows=None, require_full_partition=False):
    if dataset not in {"df40", "mffi", "openforensics"} or partition not in {"train", "validate", "test"}:
        raise ValueError("Unsupported final dataset or partition")
    if not 1 <= workers <= 32:
        raise ValueError("Use 1..32 validation workers")
    started = time.monotonic()
    cv2.setNumThreads(1)
    archive_path, selection_path, frozen_path = map(Path, (archive_path, selection_path, frozen_path))
    initial = {str(path): file_state(path) for path in (archive_path, selection_path, frozen_path)}
    source_hashes = {str(path): file_sha256(path) for path in (archive_path, selection_path, frozen_path)}
    frozen = load_frozen(frozen_path)
    selected, overlaps, stripped = select_expected(selection_path, frozen, dataset, partition, expected_rows, require_full_partition)
    frozen_rows = len(frozen)
    del frozen
    expected = selected.set_index("zip_filename").to_dict("index")
    names = set(expected) | {"labels.csv"}
    layout = zip64_layout(archive_path, len(names))
    real_generators, fake_generators = Counter(), Counter()
    classes = Counter()
    pixel_digest = hashlib.sha256()
    png_bytes = 0
    with zipfile.ZipFile(archive_path) as archive:
        actual = archive.namelist()
        if len(actual) != len(set(actual)) or set(actual) != names:
            raise ValueError("ZIP must contain exactly the selected PNGs and labels.csv")
        for info in archive.infolist():
            parts = PurePosixPath(info.filename)
            if (info.is_dir() or stat.S_ISLNK(info.external_attr >> 16) or parts.is_absolute()
                    or "\\" in info.filename or ":" in parts.parts[0]
                    or any(part in {"", ".", ".."} for part in info.filename.split("/"))):
                raise ValueError("Unsafe ZIP member path or type")
        reader = csv.DictReader(io.StringIO(archive.read("labels.csv").decode("utf-8"), newline=""))
        if reader.fieldnames != ["filename", "label", "generator"]:
            raise ValueError("labels.csv header must be filename,label,generator")
        seen = set()
        for row in reader:
            name = row["filename"]
            if name in seen or name not in expected or set(row) != {"filename", "label", "generator"}:
                raise ValueError("Label filenames or columns differ from the selected rows")
            saved = expected[name]
            target = int(saved["target"])
            generator = "" if target == 0 else str(saved["generator"]).strip() or "unknown"
            if row["label"] != str(target) or row["generator"] != generator:
                raise ValueError("Labels or generator values differ from frozen metadata")
            if "label_generator" in saved and saved["label_generator"] != generator:
                raise ValueError("Selected label_generator differs from the frozen generator")
            classes[str(target)] += 1
            (real_generators if target == 0 else fake_generators)[generator] += 1
            seen.add(name)
        if seen != set(expected):
            raise ValueError("labels.csv is missing selected PNGs")
        function = lambda name: validate_png(archive, name, expected[name])
        for number, result in enumerate(ordered_parallel(function, sorted(expected), workers), 1):
            name, png_sha, crop_sha, count = result
            pixel_digest.update(json.dumps([name, png_sha, crop_sha], separators=(",", ":")).encode() + b"\n")
            png_bytes += count
            if number % 10000 == 0:
                print(json.dumps({"dataset": dataset, "partition": partition, "verified_pngs": number}), flush=True)
    for path in (archive_path, selection_path, frozen_path):
        if file_state(path) != initial[str(path)]:
            raise ValueError(f"Validation input changed during reading: {path.name}")
    if file_sha256(archive_path) != source_hashes[str(archive_path)]:
        raise ValueError("Archive bytes changed during validation")
    return {
        "status": "passed", "validated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset": dataset, "partition": partition, "archive": str(archive_path.resolve()),
        "archive_sha256": source_hashes[str(archive_path)], "archive_bytes": initial[str(archive_path)][1],
        "selection_path": str(selection_path.resolve()), "selection_sha256": source_hashes[str(selection_path)],
        "frozen_manifest_path": str(frozen_path.resolve()), "frozen_manifest_sha256": source_hashes[str(frozen_path)],
        "frozen_manifest_rows": frozen_rows, "frozen_rows_in_pack": len(selected), "zip_entries": len(names),
        "zip64": layout, "label_header": ["filename", "label", "generator"], "labels_rows": len(seen),
        "class_counts": dict(sorted(classes.items())), "real_generator_counts": dict(real_generators),
        "fake_generator_counts": dict(fake_generators), "all_png_checked": len(selected),
        "total_png_bytes": png_bytes, "ordered_png_and_frozen_pixel_digest_sha256": pixel_digest.hexdigest(),
        "selection_partition_prefix_stripped": stripped, "cross_partition_overlaps": overlaps,
        "workers": workers, "elapsed_seconds": round(time.monotonic() - started, 3),
        "validator_source_sha256": file_sha256(__file__),
        "runtime": {"opencv": cv2.__version__, "numpy": np.__version__, "pandas": pd.__version__, "Pillow": pillow_version},
        "pixel_hash_policy": "SHA256(f'{dtype}:{shape}:'.encode() + contiguous_uint8_BGR_pixels)",
        "checks": {"names_exact_and_unique": True, "safe_relative_paths_no_symlinks": True,
                   "labels_match_frozen_metadata": True, "all_png_crc_verified_when_read": True,
                   "all_png_256x256_rgb_uint8": True, "all_pillow_verify_and_load": True,
                   "all_pillow_and_opencv_pixels_equal": True, "all_frozen_crop_sha256_match": True,
                   "selected_metadata_matches_original_frozen_tsv": True, "cross_partition_overlaps_zero": True,
                   "complete_original_partition": require_full_partition, "archive_stable": True},
    }


def _save_locked_receipt(record, output):
    output = Path(output)
    if output.is_symlink() or output.parent.is_symlink():
        raise ValueError("Receipt output must not follow symlinks")
    receipt = {"schema_version": 1, "kind": RECEIPT_KIND, "packs": {}}
    if output.exists():
        receipt = json.loads(output.read_text())
        if receipt.get("schema_version") != 1 or receipt.get("kind") != RECEIPT_KIND:
            raise ValueError("Receipt output belongs to another tool")
    key = record["dataset"] + ":" + record["partition"]
    previous = receipt["packs"].get(key)
    if previous and previous["archive_sha256"] != record["archive_sha256"]:
        raise ValueError("Existing receipt is bound to another archive")
    receipt["packs"][key] = record
    receipt["updated_at_utc"] = record["validated_at_utc"]
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=output.parent, prefix="." + output.name + ".", delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(receipt, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    try:
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


def save_receipt(record, output):
    output = Path(output)
    if output.is_symlink() or output.parent.is_symlink():
        raise ValueError("Receipt output must not follow symlinks")
    output.parent.mkdir(parents=True, exist_ok=True)
    lock_path = output.with_name(output.name + ".lock")
    descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    if not stat.S_ISREG(os.fstat(descriptor).st_mode):
        os.close(descriptor)
        raise ValueError("Receipt lock must be a regular file")
    with os.fdopen(descriptor, "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _save_locked_receipt(record, output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--frozen-manifest", type=Path, required=True)
    parser.add_argument("--dataset", choices=("df40", "mffi", "openforensics"), required=True)
    parser.add_argument("--partition", choices=("train", "validate", "test"), required=True)
    parser.add_argument("--expected-rows", type=int)
    parser.add_argument("--require-full-partition", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    record = validate_pack(args.archive, args.selection, args.frozen_manifest, args.dataset, args.partition,
                           args.workers, args.expected_rows, args.require_full_partition)
    save_receipt(record, args.output)
    print(json.dumps(record, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
