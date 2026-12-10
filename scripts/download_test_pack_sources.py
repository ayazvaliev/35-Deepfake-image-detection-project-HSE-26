from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import sys
import stat
import tempfile
import tarfile
import time
import threading
import zipfile

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.preprocessing.df40 import HTTPRangeFile, _coalesced_blocks, _extract_selected_block, acquire_selected
from scripts import recover_df40_tar as df40_tar_module

ZENODO_RECORD = "https://zenodo.org/api/records/5528418"
ZENODO_FILES = "https://zenodo.org/records/5528418/files/"
MFFI_URL = (
    "https://www.modelscope.cn/api/v1/datasets/DDLteam/MFFI/repo"
    "?Revision=fd9fce422da6ff231906dc06e984674f2332919a&FilePath=phase2/test.tar.gz"
)
MFFI_SHA256 = "27f709ffa91755cbeb5258ec439d1722efdfa49b0e5c460c85429f139c446eb6"
MFFI_BYTES = 7_133_438_131
OF_PARTS = (
    "Train_part_1.zip", "Train_part_2.zip", "Train_part_3.zip",
    "Train_part_4.zip", "Train_part_5.zip", "Val.zip",
    "Test-Dev_part_1.zip", "Test-Dev_part_2.zip",
)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError(f"Symlink in acquisition control path: {path}")
    descriptor, temporary = tempfile.mkstemp(prefix="." + path.name + ".", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w") as stream:
            stream.write(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
        os.replace(temporary, path)
    finally:
        if Path(temporary).exists():
            Path(temporary).unlink()


def safe_relative(value):
    text = str(value).replace("\\", "/")
    relative = PurePosixPath(text)
    if not text or relative.is_absolute() or any(part in {"..", "."} for part in text.split("/")):
        raise ValueError(f"Unsafe source relative path: {value}")
    if not relative.parts or ":" in relative.parts[0]:
        raise ValueError(f"Unsafe source relative path: {value}")
    return relative


def destination_for(output, row):
    base = Path(output).resolve()
    relative = safe_relative(row["source_relative_path"])
    destination = base / row["dataset"] / Path(*relative.parts)
    current = destination
    while current != base:
        if current.is_symlink():
            raise ValueError(f"Symlink in source destination: {current}")
        current = current.parent
    return destination


def promote_source(source, acquisition, row):
    source = Path(source)
    if sha256_file(source) != row["image_sha256"]:
        raise ValueError(f"Original SHA256 mismatch: {row['source_relative_path']}")
    destination = destination_for(acquisition.output, row)
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
    except FileExistsError:
        if destination.is_symlink() or sha256_file(destination) != row["image_sha256"]:
            raise ValueError(f"Existing selected source differs: {destination}")
    return destination


class LimitedRangeFile(HTTPRangeFile):
    def __init__(self, url, requests_per_second):
        self.rate_lock = threading.Lock()
        self.next_request = 0.0
        self.request_interval = 1.0 / requests_per_second
        super().__init__(url)

    def _request(self, first, last):
        with self.rate_lock:
            instant = max(time.monotonic(), self.next_request)
            self.next_request = instant + self.request_interval
        time.sleep(max(0.0, instant - time.monotonic()))
        return super()._request(first, last)


def load_selection(path):
    data = pd.read_parquet(path)
    required = {"dataset", "image_sample_id", "input_path", "image_sha256", "source_relative_path"}
    if not required <= set(data):
        raise ValueError(f"Selection lacks columns: {sorted(required - set(data))}")
    data = data.copy()
    data["dataset"] = data["dataset"].astype(str).str.casefold()
    if not set(data["dataset"]) <= {"df40", "openforensics", "mffi"}:
        raise ValueError("Selection contains an unsupported dataset")
    for row in data.to_dict("records"):
        safe_relative(row["source_relative_path"])
        digest = str(row["image_sha256"])
        if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
            raise ValueError(f"Missing original image SHA256: {row['image_sample_id']}")
    stable = ["dataset", "image_sample_id", "input_path", "image_sha256", "source_relative_path"]
    unique = data[stable].drop_duplicates()
    if unique.duplicated(["dataset", "image_sample_id"]).any():
        raise ValueError("One image ID has conflicting source paths or SHA256")
    if unique.groupby(["dataset", "source_relative_path"])["image_sha256"].nunique().gt(1).any():
        raise ValueError("One source path has conflicting SHA256")
    return data.drop_duplicates(["dataset", "image_sample_id"]).reset_index(drop=True)


class Acquisition:
    def __init__(self, selection, output, dataset):
        self.selection = Path(selection).resolve()
        if Path(output).is_symlink():
            raise ValueError("Acquisition output must not be a symlink")
        self.output = Path(output).resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        self.dataset = dataset
        self.rows = load_selection(self.selection)
        self.rows = self.rows[self.rows["dataset"].eq(dataset)].copy()
        self.state_path = self.output / "_acquisition" / (dataset + ".json")
        if self.state_path.parent.is_symlink():
            raise ValueError("Acquisition control directory must not be a symlink")
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        digest = sha256_file(self.selection)
        owner_path = self.state_path.with_suffix(".owner.json")
        lock_path = self.state_path.with_suffix(".lock")
        for path in (self.state_path, owner_path, lock_path):
            if path.is_symlink() or (path.exists() and not path.is_file()):
                raise ValueError(f"Unsafe acquisition control path: {path}")
        recognized_state = None
        if self.state_path.exists():
            recognized_state = json.loads(self.state_path.read_text())
            if (recognized_state.get("schema_version") != 1
                    or recognized_state.get("dataset") != dataset
                    or recognized_state.get("selection_sha256") != digest
                    or not isinstance(recognized_state.get("files"), dict)
                    or not isinstance(recognized_state.get("sources"), dict)):
                raise ValueError("Checkpoint is unrelated to this acquisition")
        owner = {"tool": "download_test_pack_sources", "dataset": dataset, "selection_sha256": digest}
        if owner_path.exists() and json.loads(owner_path.read_text()) != owner:
            raise ValueError("Acquisition ownership marker differs")
        if not owner_path.exists() and recognized_state is None:
            if lock_path.exists():
                raise ValueError("Pre-existing unowned acquisition lock")
            if (self.state_path.parent / (dataset + "_source_cache")).exists():
                raise ValueError("Pre-existing unowned acquisition source cache")
            if dataset == "df40":
                for relative in ("inventory.parquet", "selection.parquet", "metadata"):
                    if (self.output / dataset / relative).exists():
                        raise ValueError("Pre-existing unowned DF40 acquisition control data")
        descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            os.close(descriptor)
            raise ValueError("Acquisition lock is not a regular file")
        self.lock = os.fdopen(descriptor, "a")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except Exception:
            self.lock.close()
            raise
        if not owner_path.exists():
            write_json(owner_path, owner)
        self.state = recognized_state or {
            "schema_version": 1, "selection_sha256": digest, "dataset": dataset, "files": {}, "sources": {},
        }
        self.state["selection_path"] = str(self.selection)
        self.state["selection_sha256_kind"] = "selection_parquet_file_bytes"
        self.state["runtime_source_sha256"] = sha256_file(Path(__file__))
        self.since_checkpoint = 0
        self.checkpoint_step = max(50, len(self.rows) // 50)

    def save(self):
        write_json(self.state_path, self.state)

    def record(self, row, source):
        path = destination_for(self.output, row)
        actual = sha256_file(path)
        if actual != row["image_sha256"]:
            raise ValueError(f"Original SHA256 mismatch: {path}")
        self.state["files"][str(row["image_sample_id"])] = {
            "path": str(path), "source_relative_path": row["source_relative_path"],
            "image_sha256": actual, "bytes": path.stat().st_size, "source": source,
        }
        self.since_checkpoint += 1
        if self.since_checkpoint >= self.checkpoint_step:
            self.save()
            self.since_checkpoint = 0

    def pending(self):
        pending = []
        for row in self.rows.to_dict("records"):
            path = destination_for(self.output, row)
            if path.exists():
                source = self.state["files"].get(str(row["image_sample_id"]), {}).get("source", {"kind": "existing_expected_sha256"})
                self.record(row, source)
            else:
                pending.append(row)
        return pending


class OrderedRangeReader:
    def __init__(self, url, expected_size, workers=16, chunk_size=8 * 1024 * 1024):
        self.remote = HTTPRangeFile(url)
        if self.remote.size != expected_size:
            raise ValueError("Pinned tar source size changed")
        self.size = expected_size
        self.workers = workers
        self.chunk_size = chunk_size
        self.executor = ThreadPoolExecutor(max_workers=workers)
        self.pending = deque()
        self.buffer = memoryview(b"")
        self.position = 0
        self.next_offset = 0
        self.bytes_scheduled = 0
        self.bytes_completed = 0
        self.transfer_lock = threading.Lock()
        self.closed = False
        self._fill()

    def _fetch(self, first, last):
        block, content_range = self.remote._request(first, last)
        if content_range != f"bytes {first}-{last}/{self.size}":
            raise ValueError("Parallel tar source Content-Range mismatch")
        with self.transfer_lock:
            self.bytes_completed += len(block)
        return block

    def _fill(self):
        while len(self.pending) < self.workers and self.next_offset < self.size:
            first = self.next_offset
            last = min(self.size, first + self.chunk_size) - 1
            self.pending.append((first, self.executor.submit(self._fetch, first, last)))
            self.next_offset = last + 1
            self.bytes_scheduled += last - first + 1

    def read(self, size=-1):
        if size < 0:
            raise ValueError("Parallel tar reader requires bounded reads")
        chunks = []
        remaining = min(size, self.size - self.position)
        while remaining:
            if not self.buffer:
                if not self.pending:
                    break
                first, future = self.pending.popleft()
                if first != self.position:
                    raise ValueError("Noncontiguous parallel tar source stream")
                self.buffer = memoryview(future.result())
                self._fill()
            take = min(remaining, len(self.buffer))
            chunks.append(self.buffer[:take])
            self.buffer = self.buffer[take:]
            self.position += take
            remaining -= take
        return b"".join(chunks)

    def close(self):
        if self.closed:
            return
        self.closed = True
        for first, future in self.pending:
            future.cancel()
        self.executor.shutdown(wait=True, cancel_futures=True)
        self.remote.close()


class ParallelTarResponse:
    def __init__(self, url, workers, chunk_size):
        self.raw = OrderedRangeReader(url, df40_tar_module.ARCHIVE_BYTES, workers, chunk_size)
        self.status_code = 200
        self.headers = {
            "Content-Length": str(self.raw.size), "Content-Type": "application/gzip",
            "Content-Encoding": "identity",
        }

    def raise_for_status(self):
        return None

    def __enter__(self):
        return self

    def __exit__(self, *arguments):
        self.raw.close()


def recover_df40_parallel(root, workers=16, chunk_size=8 * 1024 * 1024):
    original_get = requests.get
    transports = []

    def open_source(url, **kwargs):
        if url.startswith(df40_tar_module.SOURCE_URL):
            response = ParallelTarResponse(url, workers, chunk_size)
            transports.append(response.raw)
            return response
        return original_get(url, **kwargs)

    try:
        result = df40_tar_module.recover(
            root, probe_bytes=min(80_000_000_000, df40_tar_module.ARCHIVE_BYTES), request_get=open_source,
        )
    finally:
        for transport in transports:
            transport.close()
        if transports:
            report = {
                "kind": "ordered_parallel_http_ranges", "http_status_per_range": 206,
                "url": df40_tar_module.SOURCE_URL, "workers": workers, "chunk_bytes": chunk_size,
                "delivered_compressed_bytes": sum(item.position for item in transports),
                "completed_range_bytes": sum(item.bytes_completed for item in transports),
                "scheduled_range_bytes": sum(item.bytes_scheduled for item in transports),
                "full_archive_sha256_verified": False, "disk_archive_saved": False,
            }
            write_json(Path(root) / "metadata/parallel_tar_transport.json", report)
            checkpoint = Path(root) / "metadata/stream_downloads.json"
            if checkpoint.exists():
                entries = json.loads(checkpoint.read_text())
                for entry in entries.values():
                    entry.setdefault("download_source", {})["transport"] = report
                write_json(checkpoint, entries)
    return result


def acquire_df40(acquisition, workers, backend, allow_tar, skip_primary=False, tar_workers=16):
    rows = acquisition.pending()
    if not rows:
        return
    snapshot = ROOT / "data/manifests/df40_inventory.parquet"
    provenance = json.loads(snapshot.with_suffix(".provenance.json").read_text())
    if sha256_file(snapshot) != provenance["snapshot_sha256"]:
        raise ValueError("Frozen authoritative DF40 inventory SHA256 mismatch")
    population = pd.read_parquet(snapshot)
    identifiers = [row["image_sample_id"] for row in rows]
    selected = population[population["sample_id"].isin(identifiers)].copy()
    if len(selected) != len(identifiers):
        raise ValueError("Selected final-test DF40 IDs are absent from authoritative inventory")
    by_id = {row["image_sample_id"]: row for row in rows}
    for row in selected.to_dict("records"):
        expected = PurePosixPath("images") / row["archive_partition"] / row["archive_member"]
        if safe_relative(by_id[row["sample_id"]]["source_relative_path"]) != expected:
            raise ValueError(f"DF40 selected member path differs from inventory: {row['sample_id']}")
        destination_for(acquisition.output, by_id[row["sample_id"]])
    output = acquisition.state_path.parent / "df40_source_cache"
    if output.is_symlink():
        raise ValueError("DF40 source cache must not be a symlink")
    output.mkdir(parents=True, exist_ok=True)
    inventory_path = output / "inventory.parquet"
    selection_path = output / "selection.parquet"
    for path in (inventory_path, selection_path, output / "metadata"):
        if path.is_symlink():
            raise ValueError(f"Symlink in DF40 acquisition control: {path}")
    if inventory_path.exists():
        if sha256_file(inventory_path) != provenance["snapshot_sha256"]:
            raise ValueError("Pre-existing DF40 inventory differs from authoritative snapshot")
    else:
        shutil.copyfile(snapshot, inventory_path)
    if selection_path.exists():
        previous_ids = set(pd.read_parquet(selection_path, columns=["sample_id"])["sample_id"])
        if not previous_ids <= set(acquisition.rows["image_sample_id"]):
            raise ValueError("Pre-existing DF40 selection contains unrelated IDs")
    descriptor, temporary = tempfile.mkstemp(prefix=".selection.", suffix=".parquet", dir=output)
    os.close(descriptor)
    try:
        selected.to_parquet(temporary, index=False)
        os.replace(temporary, selection_path)
    finally:
        if Path(temporary).exists():
            Path(temporary).unlink()
    try:
        acquired = acquire_selected(output, selected, archive_mode="selective", workers=workers, backend=backend)
    except RuntimeError:
        status_path = output / "metadata/acquisition_status.json"
        status = json.loads(status_path.read_text()) if status_path.exists() else {}
        missing = status.get("deferred_sources", [])
        supported = missing and all(message.split(":", 1)[0] in {"test/e4e", "test/pixart"} for message in missing)
        if not allow_tar or not supported:
            raise
        for archive_id, group in selected[
            selected["archive_partition"].eq("test") & selected["native_method"].isin(["e4e", "pixart"])
        ].groupby("archive_id"):
            if not skip_primary:
                try:
                    acquire_selected(output, group, archive_mode="selective", workers=workers, backend="primary")
                except RuntimeError as error:
                    print(f"Primary selected DF40 source unavailable: {group.iloc[0]['native_method']}: {error}", flush=True)
        try:
            acquired = acquire_selected(output, selected, archive_mode="selective", workers=workers, backend=backend)
        except RuntimeError:
            print("Recovering selected e4e/pixart originals from the pinned native tar stream", flush=True)
            result = recover_df40_parallel(output, tar_workers)
            if result:
                raise RuntimeError(f"Native DF40 tar recovery returned {result}")
            acquired = acquire_selected(output, selected, archive_mode="selective", workers=workers, backend=backend)
    for row in acquired.to_dict("records"):
        expected = by_id[row["sample_id"]]
        promote_source(row["path"], acquisition, expected)
        acquisition.record(expected, {
            "kind": row.get("download_source_kind", "primary"),
            "url": row.get("download_source_url", row["archive_url"]),
            "mirror_repository": row.get("mirror_repository", ""),
            "mirror_revision": row.get("mirror_revision", ""),
            "zip_crc32": row["zip_crc32"], "authoritative_inventory_sha256": provenance["snapshot_sha256"],
            "full_archive_sha256_verified": False,
        })


def bounded_results(function, values, workers):
    iterator = iter(values)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        pending = set()
        exhausted = False
        while pending or not exhausted:
            while not exhausted and len(pending) < workers * 2:
                value = next(iterator, None)
                if value is None:
                    exhausted = True
                else:
                    pending.add(executor.submit(function, value))
            if pending:
                completed, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in completed:
                    yield future.result()


def checked_zip_block(remote, block, acquisition):
    by_id = {row["sample_id"]: row for row in block[2]}
    with tempfile.TemporaryDirectory(prefix="zip-member-", dir=acquisition.state_path.parent) as directory:
        staged = [dict(row, path=str(Path(directory) / str(index))) for index, row in enumerate(block[2])]
        results = _extract_selected_block(remote, [block[0], block[1], staged])
        for result, staged_row in zip(results, staged):
            row = by_id[result["sample_id"]]
            if result["sha256"] != row["image_sha256"]:
                raise ValueError(f"Selected original SHA256 mismatch: {row['source_relative_path']}")
            promote_source(staged_row["path"], acquisition, row)
    return [by_id[result["sample_id"]] for result in results]

def acquire_openforensics(acquisition, workers, requests_per_second=1.7, max_gap=65536, max_block=1048576):
    rows = acquisition.pending()
    if not rows:
        return
    wanted = {}
    for row in rows:
        parts = safe_relative(row["source_relative_path"]).parts
        if len(parts) != 3 or parts[0] != "images" or parts[1] not in {"Train", "Val", "Test-Dev"}:
            raise ValueError(f"Unexpected original OpenForensics path: {row['source_relative_path']}")
        key = parts[1], parts[2]
        if key in wanted:
            raise ValueError("Repeated OpenForensics source path")
        wanted[key] = row
    response = requests.get(ZENODO_RECORD, timeout=(15, 60))
    response.raise_for_status()
    entries = {entry["key"]: entry for entry in response.json()["files"]}
    for name in OF_PARTS:
        split = "Train" if name.startswith("Train") else "Test-Dev" if name.startswith("Test-Dev") else "Val"
        if not any(key[0] == split for key in wanted):
            continue
        entry = entries[name]
        url = ZENODO_FILES + name + "?download=1"
        with LimitedRangeFile(url, requests_per_second) as remote:
            if remote.size != int(entry["size"]):
                raise ValueError("OpenForensics archive size differs from official record")
            with zipfile.ZipFile(remote) as archive:
                infos = sorted(archive.infolist(), key=lambda item: item.header_offset)
                end_offsets = {
                    info.header_offset: infos[index + 1].header_offset if index + 1 < len(infos) else archive.start_dir
                    for index, info in enumerate(infos)
                }
                selected = []
                found = set()
                for info in infos:
                    if info.is_dir():
                        continue
                    parts = PurePosixPath(info.filename.replace("\\", "/")).parts
                    if ".." in parts:
                        raise ValueError("Unsafe member path in official OpenForensics archive")
                    key = split, parts[-1]
                    if key not in wanted:
                        continue
                    if key in found:
                        raise ValueError("Ambiguous selected image in source archive")
                    found.add(key)
                    if info.file_size > 32 * 1024 * 1024:
                        raise ValueError("Unexpectedly large selected source image")
                    row = wanted[key]
                    selected.append({
                        **row, "sample_id": row["image_sample_id"],
                        "path": str(destination_for(acquisition.output, row)),
                        "relative_path": row["source_relative_path"], "archive_member": info.filename,
                        "zip_header_offset": info.header_offset, "zip_entry_end": end_offsets[info.header_offset],
                        "zip_compression": info.compress_type, "compressed_bytes": info.compress_size,
                        "uncompressed_bytes": info.file_size, "zip_crc32": f"{info.CRC:08x}",
                    })
            if not selected:
                continue
            required = sum(row["uncompressed_bytes"] for row in selected) + 256 * 1024 * 1024
            if shutil.disk_usage(acquisition.output).free < required:
                raise OSError("Insufficient disk space for selected originals")
            blocks = _coalesced_blocks(selected, max_gap=max_gap, max_block=max_block)
            source = {
                "kind": "official_zip_selected_ranges", "record": "5528418", "archive": name,
                "url": url, "archive_bytes": remote.size, "archive_checksum_declared": entry["checksum"],
                "full_archive_checksum_verified": False, "member_crc_verified": True,
            }
            print(json.dumps({"dataset": "openforensics", "archive": name, "images": len(selected), "ranges": len(blocks)}), flush=True)
            for results in bounded_results(lambda block: checked_zip_block(remote, block, acquisition), blocks, workers):
                for row in results:
                    acquisition.record(row, source)
                    parts = safe_relative(row["source_relative_path"]).parts
                    wanted.pop((parts[1], parts[2]))
            acquisition.state["sources"][name] = source
            acquisition.save()
    if wanted:
        raise RuntimeError(f"Selected OpenForensics originals absent from official ZIPs: {len(wanted)}")


class DigestReader:
    def __init__(self, stream):
        self.stream = stream
        self.digest = hashlib.sha256()
        self.bytes_read = 0
        self.next_report = 256 * 1024 * 1024

    def read(self, size=-1):
        block = self.stream.read(size)
        self.digest.update(block)
        self.bytes_read += len(block)
        if self.bytes_read >= self.next_report:
            print(json.dumps({"dataset": "mffi", "compressed_bytes": self.bytes_read}), flush=True)
            self.next_report = self.bytes_read + 256 * 1024 * 1024
        return block


def acquire_mffi(acquisition, workers=16):
    rows = acquisition.pending()
    if not rows:
        return
    wanted = {}
    for row in rows:
        parts = safe_relative(row["source_relative_path"]).parts
        if len(parts) != 3 or parts[:2] != ("phase2", "test"):
            raise ValueError("MFFI sources must be ordinary phase2/test originals")
        if parts[-1] in wanted:
            raise ValueError("Repeated selected MFFI source filename")
        wanted[parts[-1]] = row
    source = {
        "kind": "official_tar_stream_selected_members", "url": MFFI_URL,
        "revision": "fd9fce422da6ff231906dc06e984674f2332919a",
        "archive_bytes": MFFI_BYTES, "archive_sha256_declared": MFFI_SHA256,
        "full_archive_sha256_verified": False,
    }
    parallel = OrderedRangeReader(MFFI_URL, MFFI_BYTES, workers=workers)
    reader = DigestReader(parallel)
    try:
        with tarfile.open(fileobj=reader, mode="r|gz", bufsize=1024 * 1024) as archive:
            for member in archive:
                archive.members.clear()
                if not member.isfile() or Path(member.name).name not in wanted:
                    continue
                row = wanted.pop(Path(member.name).name)
                if member.size > 32 * 1024 * 1024:
                    raise ValueError("Unexpectedly large selected MFFI source image")
                with archive.extractfile(member) as incoming:
                    content = incoming.read()
                if hashlib.sha256(content).hexdigest() != row["image_sha256"]:
                    raise ValueError(f"MFFI original SHA256 mismatch: {member.name}")
                path = destination_for(acquisition.output, row)
                path.parent.mkdir(parents=True, exist_ok=True)
                descriptor, temporary = tempfile.mkstemp(prefix="." + path.name + ".", dir=path.parent)
                try:
                    with os.fdopen(descriptor, "wb") as stream:
                        stream.write(content)
                    promote_source(temporary, acquisition, row)
                finally:
                    if Path(temporary).exists():
                        Path(temporary).unlink()
                acquisition.record(row, {**source, "archive_member": member.name})
                if not wanted:
                    break
        for block in iter(lambda: reader.read(1024 * 1024), b""):
            pass
    finally:
        parallel.close()
    if reader.bytes_read != MFFI_BYTES or reader.digest.hexdigest() != MFFI_SHA256:
        raise ValueError("Pinned MFFI archive size or SHA256 mismatch")
    if wanted:
        raise RuntimeError(f"Selected MFFI originals missing: {len(wanted)}")
    source["full_archive_sha256_verified"] = True
    source["transport"] = "ordered_parallel_http_ranges"
    source["range_workers"] = workers
    source["range_chunk_bytes"] = parallel.chunk_size
    source["completed_range_bytes"] = parallel.bytes_completed
    acquisition.state["sources"]["mffi"] = source
    for details in acquisition.state["files"].values():
        if details["source"].get("url") == MFFI_URL:
            details["source"]["full_archive_sha256_verified"] = True


def run_dataset(args, dataset):
    acquisition = Acquisition(args.selection, args.output, dataset)
    acquisition.state["complete"] = False
    acquisition.state.pop("last_error", None)
    acquisition.state["options"] = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    acquisition.save()
    try:
        if dataset == "df40":
            acquire_df40(acquisition, args.workers, args.df40_backend, args.df40_tar_fallback,
                         args.df40_skip_primary, args.df40_tar_workers)
        elif dataset == "openforensics":
            acquire_openforensics(
                acquisition, args.workers, args.of_requests_per_second,
                int(args.of_max_gap_mib * 1024 * 1024), int(args.of_max_block_mib * 1024 * 1024),
            )
        else:
            acquire_mffi(acquisition, args.mffi_range_workers)
        for row in acquisition.rows.to_dict("records"):
            path = destination_for(acquisition.output, row)
            if not path.is_file() or sha256_file(path) != row["image_sha256"]:
                raise ValueError(f"Final selected original SHA256 verification failed: {path}")
        acquisition.state["complete"] = True
        acquisition.state["verified_source_images"] = len(acquisition.rows)
        acquisition.state["completed_unix_time"] = time.time()
        print(json.dumps({"complete": True, "dataset": dataset, "verified_source_images": len(acquisition.rows)}), flush=True)
    except Exception as error:
        acquisition.state["last_error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        acquisition.save()
        acquisition.lock.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", choices=("df40", "openforensics", "mffi"),
                        default=["df40", "openforensics", "mffi"])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--parallel-datasets", action="store_true")
    parser.add_argument("--of-requests-per-second", type=float, default=1.7)
    parser.add_argument("--of-max-gap-mib", type=float, default=0.0625)
    parser.add_argument("--of-max-block-mib", type=float, default=1.0)
    parser.add_argument("--df40-backend", choices=("auto", "primary", "hf-verified"), default="auto")
    parser.add_argument("--df40-tar-fallback", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--df40-skip-primary", action="store_true")
    parser.add_argument("--df40-tar-workers", type=int, default=16)
    parser.add_argument("--mffi-range-workers", type=int, default=16)
    args = parser.parse_args()
    if not 0 < args.of_requests_per_second <= 2 or not 0 <= args.of_max_gap_mib <= args.of_max_block_mib <= 128:
        parser.error("Use an OF rate in (0,2] and 0 <= gap <= block <= 128 MiB")
    if not 1 <= args.df40_tar_workers <= 32 or not 1 <= args.mffi_range_workers <= 32:
        parser.error("Tar range workers must be between 1 and 32")
    if not 1 <= args.workers <= 32 or len(args.datasets) != len(set(args.datasets)):
        parser.error("Use 1..32 workers and unique dataset names")
    if args.parallel_datasets:
        with ThreadPoolExecutor(max_workers=len(args.datasets)) as executor:
            futures = [executor.submit(run_dataset, args, dataset) for dataset in args.datasets]
            for future in futures:
                future.result()
    else:
        for dataset in args.datasets:
            run_dataset(args, dataset)


if __name__ == "__main__":
    main()
