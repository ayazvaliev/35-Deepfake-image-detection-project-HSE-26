from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import sys
import tempfile
import zipfile

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.preprocessing.source_crops import reconstruct_source_crop
from src.preprocessing.splits import proportional_sample
from src.preprocessing.verification_views import view_pixel_sha256

DATASETS = ("df40", "openforensics", "mffi")
DEFAULT_DATASETS = ("df40", "mffi")
HASH_KEYS = ("group_id", "image_sha256", "decoded_sha256", "crop_sha256")
STRATA = ("source_format", "source_jpeg_quality_bin", "yaw_bin", "light_bin", "face_mask_fraction_of_crop_bin")
REQUIRED = {
    "dataset", "sample_id", "image_sample_id", "partition", "target", "eligible", "generator",
    "native_method", "input_path", "crop_bounds", *HASH_KEYS,
}


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_manifest(path):
    with Path(path).open("rb") as stream:
        compressed = stream.read(2) == b"\x1f\x8b"
    return pd.read_csv(path, sep="\t", compression="gzip" if compressed else None,
                       dtype=str, keep_default_na=False)


def source_relative_path(input_path, dataset):
    parts = PurePosixPath(str(input_path).replace("\\", "/")).parts
    starts = [index + 2 for index in range(len(parts) - 1)
              if parts[index].casefold() == "raw" and parts[index + 1].casefold() == dataset]
    if not starts:
        raise ValueError(f"Cannot identify dataset-relative original path: {input_path}")
    tail = PurePosixPath(*parts[starts[-1]:])
    if not tail.parts or tail.is_absolute() or any(part in {".", ".."} for part in tail.parts):
        raise ValueError("Unsafe original source-relative path")
    return tail.as_posix()


def _prepare(frame):
    missing = REQUIRED - set(frame)
    if missing:
        raise ValueError(f"Missing frozen-manifest columns: {sorted(missing)}")
    result = frame.copy().reset_index(drop=True)
    if result["sample_id"].eq("").any() or result["sample_id"].duplicated().any():
        raise ValueError("Frozen sample_id values must be globally unique and nonempty")
    result["dataset_raw"] = result["dataset"]
    result["dataset"] = result["dataset"].astype(str).str.casefold()
    if not result["partition"].isin(["train", "validate", "test"]).all():
        raise ValueError("Only frozen train/validate/test rows are accepted")
    targets = pd.to_numeric(result["target"], errors="coerce")
    if not targets.isin([0, 1]).all():
        raise ValueError("Frozen targets must be binary 0/1")
    result["target"] = targets.astype(int)
    eligible = result["eligible"].astype(str).str.casefold()
    if not eligible.isin(["true", "false", "1", "0"]).all():
        raise ValueError("eligible must contain explicit booleans")
    result["eligible"] = eligible.isin(["true", "1"])
    for key in HASH_KEYS:
        if result[key].isna().any() or result[key].astype(str).eq("").any():
            raise ValueError(f"Frozen manifest requires complete {key}")
    for key in HASH_KEYS[1:]:
        if not result[key].astype(str).str.fullmatch(r"[0-9a-f]{64}").all():
            raise ValueError(f"Invalid {key}")
    return result


def _validate_quality(frame):
    if not frame["eligible"].all():
        raise ValueError("Selected frozen rows must be eligible")
    if "exclusion_flags" in frame:
        for value in frame["exclusion_flags"]:
            values = json.loads(value) if isinstance(value, str) else value
            if values is not None and len(values):
                raise ValueError("Selected row has exclusion flags")
    if "face_mask_fraction_of_crop" in frame:
        values = pd.to_numeric(frame["face_mask_fraction_of_crop"], errors="coerce")
        if not (values.notna() & np.isfinite(values) & values.gt(0.25) & values.le(1)).all():
            raise ValueError("Selected rows require known mask occupancy greater than0.25")


def capped_equal_allocation(capacities, total):
    if type(total) is not int or total < len(capacities) or total > sum(capacities.values()):
        raise ValueError("Fake quota must cover every method and fit its available capacity")
    allocation = {method: 0 for method in sorted(capacities)}
    remaining = total
    while remaining:
        active = [method for method in allocation if allocation[method] < capacities[method]]
        amount, extra = divmod(remaining, len(active))
        if amount == 0:
            for method in active[:extra]:
                allocation[method] += 1
            break
        for method in active:
            taken = min(amount, capacities[method] - allocation[method])
            allocation[method] += taken
            remaining -= taken
    return allocation


def _seed(seed, *parts):
    content = json.dumps([seed, *parts], separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(content).digest()[:8], "big")


def _sample(frame, count, seed):
    if count > len(frame):
        raise ValueError(f"Requested {count} independent rows, only {len(frame)} available")
    ordered = frame.sort_values("sample_id", kind="stable")
    strata = [column for column in STRATA if column in ordered]
    return proportional_sample(ordered, n=count, strata=strata, seed=seed)


def _independent_pool(frame, seed):
    ordered = frame.sort_values("sample_id", kind="stable").copy()
    ordered["_rank"] = ordered["sample_id"].map(
        lambda identifier: hashlib.sha256(f"{seed}:{identifier}".encode()).hexdigest()
    )
    ordered = ordered.sort_values(["_rank", "sample_id"], kind="stable")
    return ordered.drop_duplicates("group_id").drop_duplicates("image_sample_id").drop(columns="_rank")


def check_overlaps(selection, full, full_mffi=False):
    if full_mffi:
        for key in HASH_KEYS:
            if full.groupby(key)["partition"].nunique().gt(1).any():
                raise ValueError(f"Cross-partition leakage in frozen {key}")
    elif not selection["partition"].eq("test").all():
        raise ValueError("Test packs must contain only final test rows")
    heldout = full.loc[~full["partition"].eq("test")]
    overlap = {}
    for key in HASH_KEYS:
        values = set(selection.loc[selection["partition"].eq("test"), key])
        overlap[key] = len(values & set(heldout[key]))
    if any(overlap.values()):
        raise ValueError(f"Selected test rows overlap frozen train/validate: {overlap}")
    if selection["sample_id"].duplicated().any() or selection["crop_sha256"].duplicated().any():
        raise ValueError("Selected crops contain duplicate identifiers or exact pixels")
    return overlap


def _decorate(selection, full_mffi):
    result = selection.sort_values(["dataset", "partition", "target", "sample_id"], kind="stable").copy()
    result["source_relative_path"] = [source_relative_path(path, dataset)
                                      for path, dataset in zip(result["input_path"], result["dataset"])]
    result["label_generator"] = ["" if target == 0 else str(generator).strip() or "unknown"
                                  for target, generator in zip(result["target"], result["generator"])]
    filenames = []
    for row in result.itertuples(index=False):
        category = "real" if row.target == 0 else "fake"
        generator = row.label_generator or "real"
        generator = re.sub(r"[^A-Za-z0-9._-]+", "_", generator).strip("._") or "unknown"
        identifier = hashlib.sha256(row.sample_id.encode()).hexdigest()[:32]
        prefix = row.partition + "/" if full_mffi else ""
        filenames.append(f"{prefix}images/{category}/{generator}/{identifier}.png")
    result["filename"] = filenames
    if result.duplicated(["dataset", "filename"]).any():
        raise ValueError("Output filename collision")
    return result.reset_index(drop=True)


def plan_test_packs(frame, datasets=DEFAULT_DATASETS, seed=42, per_class=2000, df40_fake_count=2000, full_mffi=False):
    if type(seed) is not int or seed < 0 or type(per_class) is not int or per_class < 1:
        raise ValueError("seed must be nonnegative and per_class must be positive integers")
    datasets = tuple(datasets)
    if not datasets or len(datasets) != len(set(datasets)) or set(datasets) - set(DATASETS):
        raise ValueError("Select distinct supported datasets")
    full = _prepare(frame)
    quotas = {}
    if full_mffi:
        if datasets != ("mffi",):
            raise ValueError("Full MFFI mode requires --datasets mffi")
        selected = full.loc[full["dataset"].eq("mffi")].copy()
        if selected.empty:
            raise ValueError("Frozen MFFI rows are missing")
    else:
        test = full.loc[full["partition"].eq("test") & full["eligible"]]
        selected_parts = []
        used_groups, used_images = set(), set()
        if "df40" in datasets:
            pool = test.loc[test["dataset"].eq("df40")]
            real = pool.loc[pool["target"].eq(0)]
            fake = pool.loc[pool["target"].eq(1)]
            if real.empty or fake["native_method"].eq("").any() or fake["native_method"].nunique() != 17:
                raise ValueError("DF40 requires all real test faces and17 native fake methods")
            capacities = fake.groupby("native_method").size().to_dict()
            quotas = capped_equal_allocation(capacities, df40_fake_count)
            pieces = [real]
            for method, quota in quotas.items():
                pieces.append(_sample(fake.loc[fake["native_method"].eq(method)], quota, _seed(seed, "df40", method)))
            chosen = pd.concat(pieces, ignore_index=True)
            selected_parts.append(chosen)
            used_groups.update(chosen["group_id"])
            used_images.update(zip(chosen["dataset"], chosen["image_sample_id"]))
        for dataset in (name for name in DATASETS if name in datasets and name != "df40"):
            for target in (0, 1):
                pool = test.loc[test["dataset"].eq(dataset) & test["target"].eq(target)]
                pool = pool.loc[~pool["group_id"].isin(used_groups)]
                pool = pool.loc[[(dataset, image) not in used_images for image in pool["image_sample_id"]]]
                pool = _independent_pool(pool, _seed(seed, dataset, target, "representatives"))
                chosen = _sample(pool, per_class, _seed(seed, dataset, target))
                selected_parts.append(chosen)
                used_groups.update(chosen["group_id"])
                used_images.update(zip(chosen["dataset"], chosen["image_sample_id"]))
        selected = pd.concat(selected_parts, ignore_index=True)
    _validate_quality(selected)
    overlap = check_overlaps(selected, full, full_mffi)
    selected = _decorate(selected, full_mffi)
    identity = selected[["dataset", "sample_id", "partition", "target", "generator", "crop_sha256"]].to_dict("records")
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    audit = {
        "schema_version": 1, "mode": "mffi_full_splits" if full_mffi else "fixed_final_test_packs",
        "seed": seed, "input_rows": len(full), "selected_rows": len(selected), "selection_sha256": digest,
        "class_counts": selected.groupby(["dataset", "partition", "target"]).size().reset_index(name="rows").to_dict("records"),
        "df40_fake_method_quotas": quotas, "stratification": [column for column in STRATA if column in full],
        "cross_train_validation_overlaps": overlap,
        "selected_group_repetitions": int(selected["group_id"].duplicated().sum()),
        "selected_image_repetitions": int(selected.duplicated(["dataset", "image_sample_id"]).sum()),
        "of_mffi_one_group_and_image": not full_mffi,
        "real_generator_in_labels": "empty", "unknown_fake_generator": "unknown",
        "crop_pixel_identity_required": True, "original_png_byte_identity_claimed": False,
        "neural_inference": False,
    }
    mffi = full.loc[full["dataset"].eq("mffi")].copy()
    if not mffi.empty:
        mffi["source_relative_path"] = [source_relative_path(path, "mffi") for path in mffi["input_path"]]
    return selected, audit, mffi


def read_selection_plan(path):
    path = Path(path)
    sidecar = path.with_suffix(".json")
    if sidecar.exists():
        expected = json.loads(sidecar.read_text()).get("selection_file_sha256")
        if not expected or file_sha256(path) != expected:
            raise ValueError("Pinned selection file SHA256 differs from its sidecar")
    with path.open("rb") as stream:
        parquet = stream.read(4) == b"PAR1"
    return pd.read_parquet(path) if parquet else pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)


def reuse_selection_plan(frame, pinned, datasets=DEFAULT_DATASETS, seed=42):
    full = _prepare(frame)
    datasets = tuple(datasets)
    if not datasets or len(datasets) != len(set(datasets)) or set(datasets) - set(DATASETS):
        raise ValueError("Select distinct supported datasets")
    if not {"dataset", "sample_id"} <= set(pinned):
        raise ValueError("Pinned selection requires dataset and sample_id")
    pinned = pinned.loc[pinned["dataset"].astype(str).str.casefold().isin(datasets)].copy()
    if pinned.empty or pinned["sample_id"].duplicated().any():
        raise ValueError("Pinned selection must contain distinct requested sample IDs")
    lookup = full.set_index("sample_id", drop=False)
    if not set(pinned["sample_id"]) <= set(lookup.index):
        raise ValueError("Pinned selection contains IDs outside the frozen manifest")
    selected = lookup.loc[pinned["sample_id"]].reset_index(drop=True)
    critical = ("dataset", "image_sample_id", "partition", "target", "eligible", "generator", "native_method",
                "input_path", "crop_bounds", *HASH_KEYS)
    for column in critical:
        if column not in pinned:
            raise ValueError(f"Pinned selection lacks {column}")
        first = pinned[column].astype(str).reset_index(drop=True)
        second = selected[column].astype(str).reset_index(drop=True)
        if column in ("dataset", "eligible"):
            first, second = first.str.casefold(), second.str.casefold()
        if not first.equals(second):
            raise ValueError(f"Pinned selection differs from frozen manifest: {column}")
    _validate_quality(selected)
    overlap = check_overlaps(selected, full)
    selected = _decorate(selected, False)
    pinned_by_id = pinned.set_index("sample_id")
    for column in ("filename", "source_relative_path", "label_generator"):
        if column in pinned:
            old = selected["sample_id"].map(pinned_by_id[column]).fillna("").astype(str)
            if not old.equals(selected[column].astype(str)):
                raise ValueError(f"Pinned output mapping changed: {column}")
    records = selected[["dataset", "sample_id", "partition", "target", "generator", "crop_sha256"]].to_dict("records")
    digest = hashlib.sha256(json.dumps(records, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    fake_df40 = selected.loc[selected["dataset"].eq("df40") & selected["target"].eq(1)]
    audit = {
        "schema_version": 1, "mode": "fixed_final_test_packs", "seed": seed,
        "selection_mode": "validated_pinned_selection_without_resampling",
        "input_rows": len(full), "selected_rows": len(selected), "selection_sha256": digest,
        "class_counts": selected.groupby(["dataset", "partition", "target"]).size().reset_index(name="rows").to_dict("records"),
        "df40_fake_method_quotas": fake_df40.groupby("native_method").size().to_dict(),
        "cross_train_validation_overlaps": overlap,
        "selected_group_repetitions": int(selected["group_id"].duplicated().sum()),
        "selected_image_repetitions": int(selected.duplicated(["dataset", "image_sample_id"]).sum()),
        "real_generator_in_labels": "empty", "unknown_fake_generator": "unknown",
        "crop_pixel_identity_required": True, "original_png_byte_identity_claimed": False,
        "neural_inference": False,
    }
    mffi = full.loc[full["dataset"].eq("mffi")].copy()
    if not mffi.empty:
        mffi["source_relative_path"] = [source_relative_path(path, "mffi") for path in mffi["input_path"]]
    return selected, audit, mffi


def _safe_destination(root, relative):
    root = Path(root)
    if root.is_symlink():
        raise ValueError("Output root must not be a symlink")
    root = root.resolve()
    relative = PurePosixPath(str(relative))
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Output filename must be a safe relative path")
    path = root
    for part in relative.parts:
        path = path / part
        if path.is_symlink():
            raise ValueError("Output paths must not contain symlinks")
    if not path.resolve().is_relative_to(root):
        raise ValueError("Output path escapes its root")
    return path


def _atomic_bytes(path, content, replace=False):
    if path.is_symlink():
        raise ValueError("Refusing a symlink output")
    if path.exists() and not replace:
        if not path.is_file() or path.read_bytes() != content:
            raise ValueError(f"Existing output differs: {path.name}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix="." + path.name + ".", delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(content)
    try:
        if path.exists() and not replace:
            if not path.is_file() or path.read_bytes() != content:
                raise ValueError(f"Output appeared with different bytes: {path.name}")
            return
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_parquet(frame, path):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix="." + path.name + ".", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        frame.to_parquet(temporary, index=False)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_plan(selection, audit, mffi, output):
    output = Path(output)
    if output.is_symlink():
        raise ValueError("Output root must not be a symlink")
    output.mkdir(parents=True, exist_ok=True)
    previous = _safe_destination(output, "audit.json")
    if previous.exists():
        saved = json.loads(previous.read_text())
        if (saved.get("schema_version") != 1 or saved.get("mode") != audit["mode"]
                or saved.get("selection_sha256") != audit["selection_sha256"]):
            raise ValueError("Output already contains a different fixed selection; choose a fresh directory")
        if "export" in saved:
            audit["export"] = saved["export"]
    elif any(output.iterdir()):
        raise ValueError("Refusing nonempty output without a matching ownership audit")
    _atomic_parquet(selection, _safe_destination(output, "selection.parquet"))
    _atomic_bytes(_safe_destination(output, "selection.tsv"), selection.to_csv(sep="\t", index=False, lineterminator="\n").encode(), replace=True)
    if not mffi.empty:
        columns = ["sample_id", "image_sample_id", "partition", "target", "generator", "input_path", "crop_bounds",
                   "image_sha256", "decoded_sha256", "crop_sha256", "source_relative_path"]
        content = mffi[columns].to_csv(index=False, lineterminator="\n").encode()
        _atomic_bytes(_safe_destination(output, "mffi_split_manifest.csv"), content, replace=True)
    _atomic_bytes(previous, (json.dumps(audit, ensure_ascii=False, indent=2) + "\n").encode(), replace=True)


def _validate_zip(path, directory, names):
    try:
        with zipfile.ZipFile(path) as stream:
            if sorted(stream.namelist()) != sorted(names):
                raise ValueError("ZIP entries differ from selected labels and PNGs")
            if stream.testzip() is not None:
                raise ValueError("ZIP CRC verification failed")
            for name in names:
                if hashlib.sha256(stream.read(name)).hexdigest() != file_sha256(directory / name):
                    raise ValueError("ZIP member differs from the verified output file")
    except zipfile.BadZipFile as error:
        raise ValueError("Existing ZIP is invalid") from error


def _bounded_ordered_results(executor, function, items, limit):
    iterator = iter(items)
    pending = deque()
    for _ in range(limit):
        item = next(iterator, None)
        if item is None:
            break
        pending.append(executor.submit(function, item))
    while pending:
        result = pending.popleft().result()
        item = next(iterator, None)
        if item is not None:
            pending.append(executor.submit(function, item))
        yield result


def export_png_packs(selection, output, raw_root, full_mffi=False, pack_zip=True, workers=8, zip_per_split=False):
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    if zip_per_split and not full_mffi:
        raise ValueError("Per-split ZIP export requires full MFFI mode")
    output, raw_root = Path(output), Path(raw_root).expanduser().resolve()
    if output.is_symlink():
        raise ValueError("Output root must not be a symlink")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)

    @lru_cache(maxsize=8)
    def source(dataset, relative, expected_file, expected_pixels):
        base = (raw_root / dataset).resolve()
        path = (base / relative).resolve()
        if not path.is_relative_to(base):
            raise ValueError("Original path escapes selected raw root")
        content = path.read_bytes()
        if hashlib.sha256(content).hexdigest() != expected_file:
            raise ValueError("Original image SHA256 mismatch")
        image = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None or view_pixel_sha256(image) != expected_pixels:
            raise ValueError("Decoded original pixel SHA256 mismatch")
        return image

    def export_one(row):
        was_resumed = False
        destination = _safe_destination(output, row.dataset + "/" + row.filename)
        if destination.exists():
            content = destination.read_bytes()
            if not content.startswith(b"\x89PNG\r\n\x1a\n"):
                raise ValueError("Existing crop is not PNG")
            crop = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
            if crop is None or crop.shape != (256, 256, 3) or view_pixel_sha256(crop) != row.crop_sha256:
                raise ValueError("Existing PNG differs from the frozen crop pixels")
            was_resumed = True
        else:
            image = source(row.dataset, row.source_relative_path, row.image_sha256, row.decoded_sha256)
            bounds = json.loads(row.crop_bounds) if isinstance(row.crop_bounds, str) else row.crop_bounds
            crop = reconstruct_source_crop(image, bounds, 256)
            if crop.shape != (256, 256, 3) or crop.dtype != np.uint8 or view_pixel_sha256(crop) != row.crop_sha256:
                raise ValueError(f"Reconstructed crop pixel SHA256 mismatch: {row.sample_id}")
            ok, encoded = cv2.imencode(".png", crop, [cv2.IMWRITE_PNG_COMPRESSION, 9])
            if not ok:
                raise OSError("PNG encoding failed")
            content = encoded.tobytes()
            _atomic_bytes(destination, content)
        decoded = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
        if decoded is None or view_pixel_sha256(decoded) != row.crop_sha256:
            raise ValueError("Written PNG differs from recorded crop pixels")
        record = {"dataset": row.dataset, "filename": row.filename,
                  "sample_id": row.sample_id, "bytes": len(content), "png_sha256": hashlib.sha256(content).hexdigest()}
        return record, was_resumed

    records = []
    resumed = 0
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for record, was_resumed in _bounded_ordered_results(
            executor, export_one, selection.itertuples(index=False), workers * 2,
        ):
            records.append(record)
            resumed += int(was_resumed)
            if len(records) % 2000 == 0:
                print(json.dumps({"event": "png_progress", "completed": len(records),
                                  "total": len(selection), "resumed": resumed}), flush=True)
    reconstructed = len(records) - resumed
    packs = []
    for dataset, frame in selection.groupby("dataset", sort=True):
        directory = _safe_destination(output, dataset)
        label_files = []
        groups = frame.groupby("partition", sort=True) if full_mffi else [(None, frame)]
        for partition, rows in groups:
            name = partition + "/labels.csv" if partition else "labels.csv"
            labels_path = _safe_destination(directory, name)
            labels = rows[["filename", "target", "label_generator"]].copy()
            if partition:
                labels["filename"] = labels["filename"].str.removeprefix(partition + "/")
            labels.columns = ["filename", "label", "generator"]
            _atomic_bytes(labels_path, labels.to_csv(index=False, lineterminator="\n").encode())
            label_files.append(name)
        if zip_per_split:
            archive_groups = [
                (partition, directory / partition,
                 sorted([*rows["filename"].str.removeprefix(partition + "/"), "labels.csv"]), len(rows))
                for partition, rows in frame.groupby("partition", sort=True)
            ]
        else:
            archive_groups = [(None, directory, sorted([*frame["filename"].tolist(), *label_files]), len(frame))]
        for partition, archive_directory, names, count in archive_groups:
            archive_name = ("mffi_" + partition + ".zip" if partition else
                            "mffi_full_splits.zip" if full_mffi else "test_pack_" + dataset + ".zip")
            pack = {"dataset": dataset, "images": count, "labels_files": ["labels.csv"] if partition else label_files,
                    "zip_created": pack_zip, "partition": partition}
            if pack_zip:
                print(json.dumps({"event": "zip_verification_or_build", "archive": archive_name,
                                  "images": count}), flush=True)
                archive = _safe_destination(output, archive_name)
                if archive.exists():
                    _validate_zip(archive, archive_directory, names)
                else:
                    with tempfile.NamedTemporaryFile(dir=output, prefix="." + archive.name + ".", delete=False) as stream:
                        temporary = Path(stream.name)
                    try:
                        with zipfile.ZipFile(temporary, "w", allowZip64=True) as stream:
                            for name in names:
                                info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
                                info.create_system = 3
                                info.external_attr = 0o100644 << 16
                                info.compress_type = zipfile.ZIP_STORED
                                stream.writestr(info, (archive_directory / name).read_bytes())
                        _validate_zip(temporary, archive_directory, names)
                        if archive.exists():
                            raise ValueError("ZIP appeared while exporting; refusing to overwrite")
                        temporary.replace(archive)
                    finally:
                        temporary.unlink(missing_ok=True)
                pack.update(archive=archive.name, sha256=file_sha256(archive), zip_verified=True)
            packs.append(pack)
    _atomic_parquet(pd.DataFrame(records), _safe_destination(output, "png_checksums.parquet"))
    return {"crop_sha256_verified_rows": len(records), "png_roundtrip_verified": True,
            "source_and_decoded_sha256_verified_now_rows": reconstructed,
            "resumed_expected_pixel_png_rows": resumed, "verified_png_rows": len(records), "workers": workers, "maximum_pending_tasks": workers * 2, "zip64_enabled": True, "packs": packs}


def verify_manifest_file(path, metadata_path=None):
    digest = file_sha256(path)
    if metadata_path is not None:
        metadata = json.loads(Path(metadata_path).read_text())
        with Path(path).open("rb") as stream:
            compressed = stream.read(2) == b"\x1f\x8b"
        key = "archive_sha256" if compressed else "uncompressed_sha256"
        size_key = "archive_bytes" if compressed else "uncompressed_bytes"
        if metadata.get(key) != digest or metadata.get(size_key) != Path(path).stat().st_size:
            raise ValueError("Frozen split manifest SHA256 or byte size differs from its sidecar")
    return digest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--manifest-metadata", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DEFAULT_DATASETS))
    parser.add_argument("--selection-plan", type=Path)
    parser.add_argument("--per-class", type=int, default=2000)
    parser.add_argument("--df40-fake-count", type=int, default=2000)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--raw-root", type=Path)
    parser.add_argument("--mffi-full-splits", action="store_true")
    parser.add_argument("--no-zip", action="store_true")
    parser.add_argument("--zip-per-split", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.zip_per_split and (not args.mffi_full_splits or args.no_zip):
        parser.error("--zip-per-split requires --mffi-full-splits and cannot be combined with --no-zip")
    if not args.plan_only and args.raw_root is None:
        parser.error("--raw-root is required for PNG export")
    input_digest = verify_manifest_file(args.manifest, args.manifest_metadata)
    frame = read_manifest(args.manifest)
    if args.selection_plan:
        if args.mffi_full_splits:
            parser.error("--selection-plan is for fixed test packs, not full MFFI training splits")
        pinned = read_selection_plan(args.selection_plan)
        selection, audit, mffi = reuse_selection_plan(frame, pinned, args.datasets, args.seed)
        audit["pinned_selection_file_sha256"] = file_sha256(args.selection_plan)
    else:
        selection, audit, mffi = plan_test_packs(frame, args.datasets, args.seed, args.per_class,
                                               args.df40_fake_count, args.mffi_full_splits)
    audit["input_manifest_sha256"] = input_digest
    audit["input_manifest"] = str(args.manifest.resolve())
    write_plan(selection, audit, mffi, args.output)
    if not args.plan_only:
        audit["export"] = export_png_packs(selection, args.output, args.raw_root, args.mffi_full_splits,
                                           pack_zip=not args.no_zip and (not args.mffi_full_splits or args.zip_per_split),
                                           workers=args.workers, zip_per_split=args.zip_per_split)
        _atomic_bytes(_safe_destination(args.output, "audit.json"),
                      (json.dumps(audit, ensure_ascii=False, indent=2) + "\n").encode(), replace=True)
    print(json.dumps({key: audit[key] for key in ("mode", "selected_rows", "class_counts", "selection_sha256")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
