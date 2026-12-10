import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys
import tempfile
import time
from urllib.parse import urlparse
import uuid

import requests


API = "https://www.googleapis.com/drive/v3/files"
UPLOAD = "https://www.googleapis.com/upload/drive/v3/files"
ROOT_FOLDER = "1fE8xB_Dz32OR4Hp7Zmr9etC5PCgdLHAM"
TEST_FOLDER = "1sHWAdVj2FZBrrXGXbPuyfWfqeHFLT6jP"
FIELDS = "id,name,mimeType,parents,size,md5Checksum,sha256Checksum,appProperties,trashed,webViewLink,capabilities(canAddChildren)"
FOLDER = "application/vnd.google-apps.folder"
EXPECTED = {("df40", "test"): "test_pack_df40.zip", **{("mffi", part): f"mffi_{part}.zip" for part in ("train", "validate", "test")}}
PROFILES = {"composite": EXPECTED, "openforensics": {("openforensics", "test"): "test_pack_openforensics.zip"}}


class DriveError(RuntimeError):
    pass


class RetryableError(DriveError):
    pass


def private_fd(path, create=False):
    flags = os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
    if create:
        flags |= os.O_CREAT
    try:
        fd = os.open(path, flags, 0o600)
    except OSError:
        raise DriveError("Cannot securely open private upload state") from None
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) & 0o077:
        os.close(fd)
        raise DriveError("Upload state must be an owned regular file with mode 0600")
    return fd


class Checkpoint:
    def __init__(self, path):
        self.path = Path(path).absolute()
        parent = self.path.parent
        if any(part.is_symlink() for part in (parent, *parent.parents)):
            raise DriveError("Upload checkpoint directory must not contain symlinks")
        info = parent.stat()
        if info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) & 0o022:
            raise DriveError("Upload checkpoint directory must be owned and not writable by others")
        self.data = {}

    @contextmanager
    def locked(self):
        fd = private_fd(str(self.path) + ".lock", create=True)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise DriveError("Another uploader holds this checkpoint lock") from None
            if self.path.exists() or self.path.is_symlink():
                state_fd = private_fd(self.path)
                with os.fdopen(state_fd) as stream:
                    self.data = json.load(stream)
            yield self
        finally:
            os.close(fd)

    def save(self):
        if self.path.exists() or self.path.is_symlink():
            os.close(private_fd(self.path))
        fd, name = tempfile.mkstemp(prefix=".drive-state-", dir=self.path.parent)
        try:
            with os.fdopen(fd, "w") as stream:
                json.dump(self.data, stream, sort_keys=True, indent=2)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(name, self.path)
            directory = os.open(self.path.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            if os.path.exists(name):
                os.unlink(name)


def read_token(path):
    try:
        value = Path(path).read_text().strip()
        token = json.loads(value)["access_token"] if value.startswith("{") else value
    except (OSError, ValueError, KeyError, TypeError):
        raise DriveError("Cannot read access token file") from None
    if not isinstance(token, str) or not token or any(char.isspace() for char in token):
        raise DriveError("Access token file has an invalid format")
    return token


def session_url(value):
    parsed = urlparse(value)
    if parsed.scheme != "https" or parsed.netloc != "www.googleapis.com" or parsed.path != "/upload/drive/v3/files":
        raise DriveError("Drive returned an unexpected upload session address")
    return value


class DriveClient:
    def __init__(self, token_file, session=None, sleep=time.sleep):
        self.token_file = token_file
        self.session = session or requests.Session()
        self.sleep = sleep

    def request(self, method, url, expected=(200,), retry=True, **kwargs):
        for attempt in range(7):
            response = None
            for auth_attempt in range(2):
                headers = dict(kwargs.get("headers", {}), Authorization="Bearer " + read_token(self.token_file))
                response = None
                try:
                    response = self.session.request(method, url, **dict(kwargs, headers=headers),
                                                    timeout=(20, 180), allow_redirects=False)
                except requests.RequestException:
                    break
                if response.status_code != 401:
                    break
            if response is not None and response.status_code in expected:
                return response
            status = response.status_code if response is not None else 0
            reasons = set()
            if status == 403:
                try:
                    reasons = {item.get("reason") for item in response.json().get("error", {}).get("errors", [])}
                except (ValueError, AttributeError, TypeError):
                    pass
            transient = status in (0, 408, 429, 500, 502, 503, 504) or (
                status == 403 and bool(reasons) and reasons <= {"rateLimitExceeded", "userRateLimitExceeded"})
            if not transient:
                raise DriveError(f"Drive request failed (HTTP {status}); check token, permission or quota")
            if not retry or attempt == 6:
                raise RetryableError("Drive request interrupted or temporarily unavailable")
            self.sleep(min(2 ** attempt, 30))
        raise DriveError("Drive retry limit reached")

    def get(self, identifier):
        response = self.request("GET", API + "/" + identifier, expected=(200, 404),
                                params={"fields": FIELDS, "supportsAllDrives": "true"})
        return response.json() if response.status_code == 200 else None

    def find(self, parent, name):
        escaped = name.replace("\\", "\\\\").replace("'", "\\'")
        query = f"trashed=false and '{parent}' in parents and name='{escaped}'"
        result, token = [], None
        while True:
            params = {"q": query, "fields": f"nextPageToken,files({FIELDS})", "pageSize": 1000,
                      "supportsAllDrives": "true", "includeItemsFromAllDrives": "true"}
            if token:
                params["pageToken"] = token
            value = self.request("GET", API, params=params).json()
            result.extend(value.get("files", []))
            token = value.get("nextPageToken")
            if not token:
                return result

    def reserve_id(self):
        return self.request("GET", API + "/generateIds", params={"count": 1, "space": "drive"}).json()["ids"][0]


def hash_file(path):
    sha, md5 = hashlib.sha256(), hashlib.md5()
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            sha.update(block)
            md5.update(block)
        after = os.fstat(stream.fileno())
    signature = lambda info: (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
    if signature(before) != signature(after):
        raise DriveError("A source archive changed while hashing")
    return sha.hexdigest(), md5.hexdigest(), signature(after)


def load_manifest(path, expected=None):
    expected = EXPECTED if expected is None else expected
    path = Path(path).resolve()
    raw = path.read_bytes()
    manifest = json.loads(raw)
    records, seen = [], set()
    for row in manifest["files"]:
        key = (row["dataset"], row["partition"])
        name = row["filename"]
        source = Path(row["final_path"])
        if key in seen or expected.get(key) != name or source.resolve().parent != path.parent or source.name != name or source.is_symlink():
            raise DriveError("Manifest must identify the expected local archives for the selected profile")
        sha, md5, signature = hash_file(source)
        if sha != row["sha256"] or source.stat().st_size != int(row["bytes"]):
            raise DriveError("Source archive does not match the final manifest")
        records.append(dict(row, md5=md5, signature=signature))
        seen.add(key)
    if seen != set(expected):
        raise DriveError("Manifest must contain all expected archives for the selected profile")
    return hashlib.sha256(raw).hexdigest(), records


def matches(remote, row, parent):
    return bool(remote and not remote.get("trashed") and remote.get("name") == row["filename"]
                and parent in remote.get("parents", [])
                and str(remote.get("size")) == str(row["bytes"]) and remote.get("md5Checksum") == row["md5"]
                and remote.get("sha256Checksum", row["sha256"]) == row["sha256"])


def with_parent_witness(client, remote, parent, name):
    if not remote:
        return remote
    if remote.get("name") != name:
        raise DriveError("Drive metadata name does not match the expected parent lookup")
    if "parents" in remote:
        if parent not in remote["parents"]:
            raise DriveError("Drive metadata identifies a conflicting parent folder")
        return remote
    witnesses = [item for item in client.find(parent, name)
                 if item.get("id") == remote.get("id") and item.get("name") == name
                 and parent in item.get("parents", []) and not item.get("trashed")]
    if not remote.get("id") or len(witnesses) != 1:
        raise DriveError("Drive parent folder could not be confirmed by an ID-matched scoped listing")
    return dict(remote, parents=witnesses[0]["parents"], parent_verification="folder_scoped_list")


def acknowledged(response, size):
    value = response.headers.get("Range")
    if not value:
        return 0
    match = re.fullmatch(r"bytes=0-(\d+)", value)
    if not match or not 0 < int(match[1]) + 1 <= size:
        raise DriveError("Drive returned an invalid acknowledged upload range")
    return int(match[1]) + 1


def mffi_folder(client, checkpoint, root):
    folders = client.find(root, "mffi_splits")
    if len(folders) > 1 or any(item.get("mimeType") != FOLDER for item in folders):
        raise DriveError("The mffi_splits destination is ambiguous")
    if folders:
        identifier = folders[0]["id"]
    else:
        state = checkpoint.data.setdefault("mffi_folder", {})
        if "id" not in state:
            state.update(id=client.reserve_id(), uuid=str(uuid.uuid4()))
            checkpoint.save()
        identifier = state["id"]
        for attempt in range(7):
            remote = client.get(identifier)
            if remote:
                break
            try:
                client.request("POST", API, expected=(200, 201, 409), retry=False,
                               params={"fields": FIELDS, "supportsAllDrives": "true"},
                               json={"id": identifier, "name": "mffi_splits", "mimeType": FOLDER,
                                     "parents": [root], "appProperties": {"pack_upload_uuid": state["uuid"]}})
            except RetryableError:
                client.sleep(min(2 ** attempt, 30))
        else:
            raise DriveError("Cannot confirm the mffi_splits folder creation")
    remote = with_parent_witness(client, client.get(identifier), root, "mffi_splits")
    if not remote or remote.get("mimeType") != FOLDER or remote.get("name") != "mffi_splits" or root not in remote.get("parents", []) or remote.get("trashed"):
        raise DriveError("MFFI destination folder validation failed")
    if not remote.get("capabilities", {}).get("canAddChildren"):
        raise DriveError("MFFI destination folder does not permit uploads")
    state = checkpoint.data.get("mffi_folder", {})
    if identifier == state.get("id") and remote.get("appProperties", {}).get("pack_upload_uuid") != state.get("uuid"):
        raise DriveError("Reserved MFFI folder ownership marker does not match")
    checkpoint.data["mffi_folder_id"] = identifier
    checkpoint.save()
    return identifier


def upload_one(client, checkpoint, row, parent, chunk_size, progress):
    entry = checkpoint.data["files"].setdefault(row["filename"], {})
    candidates = client.find(parent, row["filename"])
    if any(not matches(item, row, parent) for item in candidates):
        raise DriveError("A different file already occupies the destination archive name")
    if candidates:
        identifiers = sorted(item["id"] for item in candidates)
        if entry.get("id") and entry["id"] not in identifiers:
            raise DriveError("Another identical archive appeared; the reserved upload ID was preserved")
        if not entry.get("id"):
            entry.update(id=identifiers[0], adopted_existing=True)
        entry.update(complete=True, offset=row["bytes"])
    if "id" not in entry:
        entry.update(id=client.reserve_id(), uuid=str(uuid.uuid4()), offset=0)
    checkpoint.save()
    failures = 0
    with Path(row["final_path"]).open("rb") as stream:
        while True:
            remote = client.get(entry["id"])
            if remote:
                remote = with_parent_witness(client, remote, parent, row["filename"])
                if not matches(remote, row, parent):
                    raise DriveError("Reserved Drive file has different content or destination")
                marker = remote.get("appProperties", {}).get("pack_upload_uuid")
                if entry.get("uuid") and marker != entry["uuid"]:
                    raise DriveError("Reserved Drive file ownership marker does not match")
                entry.update(complete=True, offset=row["bytes"], md5=remote["md5Checksum"])
                entry.pop("session_url", None)
                checkpoint.save()
                return {"filename": row["filename"], "id": entry["id"], "folder_id": parent,
                        "bytes": row["bytes"], "sha256": row["sha256"], "md5": row["md5"],
                        "server_sha256": remote.get("sha256Checksum"), "upload_uuid": marker,
                        "parent_verification": remote.get("parent_verification", "file_metadata"),
                        "expected_upload_uuid": entry.get("uuid"),
                        "origin": "existing_identical" if entry.get("adopted_existing") else "uploaded_or_resumed", "verified": True}
            if entry.get("complete"):
                raise DriveError("Previously completed Drive file is no longer available")
            try:
                if not entry.get("session_url"):
                    response = client.request("POST", UPLOAD, retry=False,
                        expected=(200, 201, 409), params={"uploadType": "resumable", "fields": FIELDS, "supportsAllDrives": "true"},
                        headers={"X-Upload-Content-Type": "application/zip", "X-Upload-Content-Length": str(row["bytes"])},
                        json={"id": entry["id"], "name": row["filename"], "mimeType": "application/zip", "parents": [parent],
                              "appProperties": {"pack_upload_uuid": entry["uuid"], "sha256": row["sha256"]}})
                    if response.status_code == 409:
                        raise RetryableError("Waiting for the reserved Drive file")
                    entry["session_url"] = session_url(response.headers.get("Location", ""))
                    checkpoint.save()
                url = session_url(entry["session_url"])
                response = client.request("PUT", url, expected=(200, 201, 308, 404, 410), retry=False,
                                          headers={"Content-Length": "0", "Content-Range": f"bytes */{row['bytes']}"}, data=b"")
                if response.status_code in (404, 410):
                    entry.pop("session_url", None)
                    entry["offset"] = 0
                    checkpoint.save()
                    raise RetryableError("Upload session expired")
                if response.status_code in (200, 201):
                    failures += 1
                    if failures > 7:
                        raise DriveError("Completed upload metadata is not available")
                    client.sleep(min(2 ** (failures - 1), 30))
                    continue
                offset = acknowledged(response, row["bytes"])
                entry["offset"] = offset
                checkpoint.save()
                if offset == row["bytes"]:
                    failures += 1
                    if failures > 7:
                        raise DriveError("Final upload acknowledgement could not be confirmed")
                    client.sleep(min(2 ** (failures - 1), 30))
                    continue
                stream.seek(offset)
                while offset < row["bytes"]:
                    info = os.fstat(stream.fileno())
                    if (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns) != tuple(row["signature"]):
                        raise DriveError("A source archive changed during upload")
                    block = stream.read(min(chunk_size, row["bytes"] - offset))
                    end = offset + len(block)
                    if not block:
                        raise DriveError("Unexpected end of source archive")
                    response = client.request("PUT", url, expected=(200, 201, 308, 404, 410), retry=False,
                        headers={"Content-Type": "application/zip", "Content-Length": str(len(block)),
                                 "Content-Range": f"bytes {offset}-{end - 1}/{row['bytes']}"}, data=block)
                    if response.status_code in (404, 410):
                        entry.pop("session_url", None)
                        raise RetryableError("Upload session expired")
                    if response.status_code in (200, 201):
                        break
                    next_offset = acknowledged(response, row["bytes"])
                    if not offset < next_offset <= end:
                        raise RetryableError("No upload progress acknowledged")
                    offset = next_offset
                    stream.seek(offset)
                    entry["offset"] = offset
                    checkpoint.save()
                    failures = 0
                    progress({"filename": row["filename"], "uploaded_bytes": offset, "total_bytes": row["bytes"]})
            except RetryableError:
                failures += 1
                if failures > 7:
                    raise DriveError("Upload interrupted; rerun with the same checkpoint to resume") from None
                client.sleep(min(2 ** (failures - 1), 30))


def upload_packs(manifest, token_file, checkpoint_path, root_folder=ROOT_FOLDER, test_folder=TEST_FOLDER,
                 chunk_size=64 * 1024 * 1024, client=None, progress=lambda value: None, only=None, profile="composite"):
    if chunk_size <= 0 or chunk_size % (256 * 1024):
        raise DriveError("Upload chunk size must be a positive multiple of 256 KiB")
    if profile not in PROFILES:
        raise DriveError("Unknown upload profile")
    expected = PROFILES[profile]
    manifest_sha, records = load_manifest(manifest, expected)
    if only is not None:
        names = set(only)
        if not names or not names <= set(expected.values()):
            raise DriveError("Selected upload filenames must belong to the selected profile")
        records = [row for row in records if row["filename"] in names]
    binding = {"manifest_sha256": manifest_sha, "root_folder": root_folder, "test_folder": test_folder}
    if profile != "composite":
        binding["profile"] = profile
    client = client or DriveClient(token_file)
    with Checkpoint(checkpoint_path).locked() as checkpoint:
        if checkpoint.data and (checkpoint.data.get("schema_version") != 1 or checkpoint.data.get("binding") != binding):
            raise DriveError("Upload checkpoint belongs to a different manifest or destination")
        if not checkpoint.data:
            checkpoint.data = {"schema_version": 1, "binding": binding, "uuid": str(uuid.uuid4()), "files": {}}
            checkpoint.save()
        for identifier in (root_folder, test_folder):
            folder = client.get(identifier)
            if identifier == test_folder and folder:
                folder = with_parent_witness(client, folder, root_folder, folder.get("name"))
            if not folder or folder.get("mimeType") != FOLDER or folder.get("trashed") or (identifier == test_folder and root_folder not in folder.get("parents", [])):
                raise DriveError("Configured Drive destination folder is unavailable or invalid")
            if not folder.get("capabilities", {}).get("canAddChildren"):
                raise DriveError("Configured Drive destination folder does not permit uploads")
        needs_mffi_splits = any(row["dataset"] == "mffi" and row["partition"] != "test" for row in records)
        folders = client.find(root_folder, "mffi_splits") if needs_mffi_splits else []
        if len(folders) > 1 or any(item.get("mimeType") != FOLDER for item in folders):
            raise DriveError("The mffi_splits destination is ambiguous")
        mffi = folders[0]["id"] if folders else None
        required_bytes = 0
        for row in records:
            parent = test_folder if row["partition"] == "test" else mffi
            existing = client.find(parent, row["filename"]) if parent else []
            identifier = checkpoint.data["files"].get(row["filename"], {}).get("id")
            if identifier:
                known = client.get(identifier)
                if known:
                    known = with_parent_witness(client, known, parent, row["filename"])
                if known and all(item["id"] != identifier for item in existing):
                    existing.append(known)
            if any(not matches(item, row, parent) for item in existing):
                raise DriveError("A different file already occupies the destination archive name")
            if not existing:
                required_bytes += row["bytes"]
        quota = client.request("GET", "https://www.googleapis.com/drive/v3/about", params={"fields": "storageQuota"}).json()["storageQuota"]
        if "limit" in quota:
            available = int(quota["limit"]) - int(quota.get("usage", 0))
            if required_bytes > available:
                raise DriveError(f"Insufficient Drive quota: required_bytes={required_bytes}, available_bytes={available}")
        if needs_mffi_splits:
            mffi = mffi_folder(client, checkpoint, root_folder)
        result = [upload_one(client, checkpoint, row, test_folder if row["partition"] == "test" else mffi,
                             chunk_size, progress) for row in records]
        complete = all(checkpoint.data["files"].get(name, {}).get("complete", False) for name in expected.values())
        return {"complete": complete, "selected_complete": True, "manifest_sha256": manifest_sha, "files": result,
                "archives": len(result), "total_bytes": sum(item["bytes"] for item in result)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--root-folder", default=ROOT_FOLDER)
    parser.add_argument("--test-folder", default=TEST_FOLDER)
    parser.add_argument("--chunk-mib", type=int, choices=(32, 64), default=64)
    parser.add_argument("--profile", choices=sorted(PROFILES), default="composite")
    parser.add_argument("--only", nargs="+", choices=sorted({name for values in PROFILES.values() for name in values.values()}))
    args = parser.parse_args()
    try:
        result = upload_packs(args.manifest, args.token_file, args.checkpoint, args.root_folder,
                              args.test_folder, args.chunk_mib * 1024 * 1024,
                              progress=lambda value: print(json.dumps(value), flush=True), only=args.only, profile=args.profile)
        print(json.dumps(result, indent=2), flush=True)
    except DriveError as error:
        print(str(error), file=sys.stderr)
        return 1
    except (OSError, ValueError, KeyError, TypeError):
        print("Drive upload did not complete; check private checkpoint and token, then rerun. No existing files were overwritten.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
