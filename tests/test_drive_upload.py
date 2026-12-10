import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import unittest
from urllib.parse import parse_qs, urlparse

import requests

from scripts.upload_drive_packs import (
    API, EXPECTED, FOLDER, ROOT_FOLDER, TEST_FOLDER, Checkpoint, DriveClient,
    DriveError, acknowledged, read_token, upload_packs,
)


class Response:
    def __init__(self, status=200, value=None, headers=None):
        self.status_code = status
        self.value = {} if value is None else value
        self.headers = headers or {}

    def json(self):
        return self.value


class FakeDrive:
    def __init__(self):
        self.files = {
            ROOT_FOLDER: {"id": ROOT_FOLDER, "name": "root", "mimeType": FOLDER, "capabilities": {"canAddChildren": True}},
            TEST_FOLDER: {"id": TEST_FOLDER, "name": "test_packs", "mimeType": FOLDER, "parents": [ROOT_FOLDER], "capabilities": {"canAddChildren": True}},
        }
        self.sessions = {}
        self.reserved = 0
        self.creates = []
        self.writes = []
        self.available = 100_000_000
        self.final_lost = False
        self.bad_md5 = False
        self.partial_once = False
        self.expire_once = False
        self.folder_lost = False

    def request(self, method, url, **kwargs):
        parsed = urlparse(url)
        params = kwargs.get("params", {})
        if parsed.path.endswith("/about"):
            return Response(value={"storageQuota": {"limit": str(self.available), "usage": "0"}})
        if parsed.path.endswith("/generateIds"):
            self.reserved += 1
            return Response(value={"ids": ["reserved" + str(self.reserved)]})
        if method == "GET" and parsed.path == "/drive/v3/files":
            match = re.fullmatch(r"trashed=false and '([^']+)' in parents and name='([^']+)'", params["q"])
            values = [value for value in self.files.values()
                      if match[1] in value.get("parents", []) and value["name"] == match[2]]
            return Response(value={"files": values})
        if method == "GET" and parsed.path.startswith("/drive/v3/files/"):
            value = self.files.get(parsed.path.rsplit("/", 1)[1])
            return Response(200, value) if value else Response(404)
        if method == "POST" and parsed.path == "/drive/v3/files":
            value = kwargs["json"]
            value = dict(value, capabilities={"canAddChildren": True})
            self.files[value["id"]] = value
            self.creates.append(("folder", value["id"]))
            if self.folder_lost:
                self.folder_lost = False
                raise requests.ConnectionError("private-session-url-must-not-leak")
            return Response(200, value)
        if method == "POST" and parsed.path == "/upload/drive/v3/files":
            value = kwargs["json"]
            if value["id"] in self.files:
                return Response(409)
            key = "session" + str(len(self.sessions))
            self.sessions[key] = {"metadata": value, "data": bytearray(),
                                  "size": int(kwargs["headers"]["X-Upload-Content-Length"])}
            self.creates.append(("upload", value["id"]))
            return Response(headers={"Location": "https://www.googleapis.com/upload/drive/v3/files?upload_id=" + key})
        if method == "PUT":
            key = parse_qs(parsed.query)["upload_id"][0]
            state = self.sessions[key]
            if self.expire_once:
                self.expire_once = False
                return Response(404)
            content_range = kwargs["headers"]["Content-Range"]
            if content_range.startswith("bytes */"):
                length = len(state["data"])
                return Response(308, headers={"Range": f"bytes=0-{length - 1}"} if length else {})
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", content_range)
            start, end, size = map(int, match.groups())
            assert start == len(state["data"])
            assert end + 1 - start == len(kwargs["data"])
            assert size == state["size"]
            block = kwargs["data"]
            if self.partial_once:
                self.partial_once = False
                block = block[:len(block) // 2]
            state["data"].extend(block)
            self.writes.append((state["metadata"]["name"], start, len(block)))
            length = len(state["data"])
            if length == size:
                value = dict(state["metadata"], size=str(size), md5Checksum=hashlib.md5(state["data"]).hexdigest(),
                             sha256Checksum=hashlib.sha256(state["data"]).hexdigest())
                if self.bad_md5:
                    value["md5Checksum"] = "0" * 32
                self.files[value["id"]] = value
                if self.final_lost:
                    self.final_lost = False
                    raise requests.ConnectionError("private-session-url-must-not-leak")
                return Response(200, value)
            return Response(308, headers={"Range": f"bytes=0-{length - 1}"})
        raise AssertionError((method, parsed.path))


class DriveUploadTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name).resolve()
        self.token = self.root / "token"
        self.token.write_text("test-token")
        self.state = self.root / "checkpoint.json"
        rows = []
        for index, ((dataset, partition), name) in enumerate(EXPECTED.items()):
            path = self.root / name
            value = bytes([index + 1]) * (600_000 + index)
            path.write_bytes(value)
            rows.append({"dataset": dataset, "partition": partition, "filename": name,
                         "final_path": str(path), "bytes": len(value), "sha256": hashlib.sha256(value).hexdigest()})
        self.manifest = self.root / "manifest.json"
        self.manifest.write_text(json.dumps({"files": rows}))
        self.fake = FakeDrive()
        self.client = DriveClient(self.token, session=self.fake, sleep=lambda value: None)

    def tearDown(self):
        self.temporary.cleanup()

    def upload(self, **kwargs):
        return upload_packs(self.manifest, self.token, self.state, client=self.client,
                            chunk_size=256 * 1024, **kwargs)

    def test_partial_acknowledgement_and_unknown_final_result_reuse_reserved_id(self):
        self.fake.partial_once = True
        self.fake.final_lost = True
        result = self.upload(only=["test_pack_df40.zip"])
        self.assertTrue(result["selected_complete"])
        self.assertFalse(result["complete"])
        self.assertEqual(self.fake.reserved, 1)
        self.assertEqual(self.fake.writes[1][1], 131072)
        self.assertEqual(sum(value[2] for value in self.fake.writes), 600000)
        self.assertEqual(result["files"][0]["server_sha256"], hashlib.sha256(bytes([1]) * 600000).hexdigest())
        state = json.loads(self.state.read_text())
        self.assertNotIn("session_url", state["files"]["test_pack_df40.zip"])
        self.assertEqual(self.state.stat().st_mode & 0o777, 0o600)

    def test_interruption_resumes_at_server_offset_and_completed_files_are_reused(self):
        def stop(value):
            raise KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            self.upload(only=["test_pack_df40.zip"], progress=stop)
        state = json.loads(self.state.read_text())
        self.assertEqual(state["files"]["test_pack_df40.zip"]["offset"], 256 * 1024)
        result = self.upload(only=["test_pack_df40.zip"])
        self.assertEqual(self.fake.writes[1][1], 256 * 1024)
        count = len(self.fake.writes)
        repeated = self.upload(only=["test_pack_df40.zip"])
        self.assertEqual(repeated["files"][0]["id"], result["files"][0]["id"])
        self.assertEqual(len(self.fake.writes), count)
        self.assertEqual(self.fake.reserved, 1)

    def test_selected_then_all_share_checkpoint_with_quota_guard_and_zip_metadata_verification(self):
        self.fake.available = 700000
        first = self.upload(only=["test_pack_df40.zip"])
        self.assertTrue(first["selected_complete"])
        before = len(self.fake.writes)
        with self.assertRaisesRegex(DriveError, "Insufficient Drive quota"):
            self.upload()
        self.assertEqual(len(self.fake.writes), before)
        self.assertEqual(len([value for value in self.fake.creates if value[0] == "folder"]), 0)
        self.fake.available = 10_000_000
        self.fake.folder_lost = True
        complete = self.upload()
        self.assertTrue(complete["complete"])
        self.assertEqual(complete["archives"], 4)
        self.assertEqual(len([value for value in self.fake.creates if value[0] == "upload"]), 4)
        self.assertEqual(sum(value[2] for value in self.fake.writes), complete["total_bytes"])
        self.assertTrue(all(value["verified"] and value["server_sha256"] for value in complete["files"]))

    def test_expired_session_restarts_with_same_preallocated_id_and_folder_unknown_result(self):
        self.fake.expire_once = True
        self.fake.folder_lost = True
        result = self.upload()
        uploads = [identifier for kind, identifier in self.fake.creates if kind == "upload"]
        self.assertTrue(result["complete"])
        self.assertEqual(uploads[0], uploads[1])
        self.assertEqual(self.fake.reserved, 5)
        self.assertEqual(len([value for value in self.fake.creates if value[0] == "folder"]), 1)

    def test_existing_different_file_and_final_checksum_mismatch_are_not_overwritten(self):
        self.fake.files["foreign"] = {"id": "foreign", "name": "test_pack_df40.zip", "mimeType": "application/zip",
                                      "parents": [TEST_FOLDER], "size": "12", "md5Checksum": "0" * 32}
        with self.assertRaisesRegex(DriveError, "different file"):
            self.upload(only=["test_pack_df40.zip"])
        self.assertEqual(self.fake.creates, [])
        del self.fake.files["foreign"]
        self.fake.bad_md5 = True
        with self.assertRaisesRegex(DriveError, "different content"):
            self.upload(only=["test_pack_df40.zip"])
        self.assertEqual(len(self.fake.creates), 1)

    def test_manifest_and_checkpoint_tampering_fail_before_upload(self):
        self.upload(only=["test_pack_df40.zip"])
        before = len(self.fake.writes)
        self.manifest.write_text(self.manifest.read_text() + " ")
        with self.assertRaisesRegex(DriveError, "different manifest"):
            self.upload(only=["test_pack_df40.zip"])
        (self.root / "test_pack_df40.zip").write_bytes(b"corrupt")
        with self.assertRaisesRegex(DriveError, "final manifest"):
            self.upload(only=["test_pack_df40.zip"])
        self.assertEqual(len(self.fake.writes), before)

    def test_private_checkpoint_rejects_symlinks_insecure_permissions_and_concurrent_owner(self):
        target = self.root / "other"
        target.write_text("untouched")
        self.state.symlink_to(target)
        with self.assertRaises(DriveError):
            self.upload(only=["test_pack_df40.zip"])
        self.assertEqual(target.read_text(), "untouched")
        self.state.unlink()
        self.state.write_text("{}")
        self.state.chmod(0o644)
        with self.assertRaisesRegex(DriveError, "0600"):
            self.upload(only=["test_pack_df40.zip"])
        self.state.chmod(0o600)
        with Checkpoint(self.state).locked():
            with self.assertRaisesRegex(DriveError, "Another uploader"):
                self.upload(only=["test_pack_df40.zip"])

    def test_auth_reload_and_rate_only_retries_do_not_expose_server_errors(self):
        token = self.token
        seen = []
        class Reload:
            def request(self, method, url, **kwargs):
                seen.append(kwargs["headers"]["Authorization"])
                if len(seen) == 1:
                    token.write_text(json.dumps({"access_token": "replacement-token"}))
                    return Response(401, {"error": "private-secret"})
                return Response()
        client = DriveClient(token, session=Reload(), sleep=lambda value: None)
        client.request("GET", API)
        self.assertEqual(seen, ["Bearer test-token", "Bearer replacement-token"])
        calls = []
        class Denied:
            def request(self, method, url, **kwargs):
                calls.append(1)
                return Response(403, {"error": {"message": "private-secret", "errors": [{"reason": "storageQuotaExceeded"}]}})
        with self.assertRaises(DriveError) as caught:
            DriveClient(token, session=Denied(), sleep=lambda value: None).request("GET", API)
        self.assertEqual(len(calls), 1)
        self.assertNotIn("private-secret", str(caught.exception))
        calls.clear()
        class Limited:
            def request(self, method, url, **kwargs):
                calls.append(1)
                return Response(403, {"error": {"errors": [{"reason": "rateLimitExceeded"}]}}) if len(calls) == 1 else Response()
        DriveClient(token, session=Limited(), sleep=lambda value: None).request("GET", API)
        self.assertEqual(len(calls), 2)

    def test_invalid_ranges_and_token_formats_fail_cleanly(self):
        self.assertEqual(acknowledged(Response(308), 123), 0)
        for value in ("bytes=4-9", "bytes=0-124", "bad"):
            with self.assertRaises(DriveError):
                acknowledged(Response(308, headers={"Range": value}), 123)
        self.token.write_text('{"access_token":"bad token"}')
        with self.assertRaisesRegex(DriveError, "invalid format"):
            read_token(self.token)

    def test_identical_existing_binary_is_reused_with_zero_quota_and_no_ownership_claim(self):
        value = (self.root / "test_pack_df40.zip").read_bytes()
        self.fake.files["existing"] = {"id": "existing", "name": "test_pack_df40.zip", "mimeType": "application/octet-stream",
            "parents": [TEST_FOLDER], "size": str(len(value)), "md5Checksum": hashlib.md5(value).hexdigest(),
            "sha256Checksum": hashlib.sha256(value).hexdigest()}
        self.fake.available = 0
        result = self.upload(only=["test_pack_df40.zip"])
        self.assertEqual(self.fake.creates, [])
        self.assertEqual(result["files"][0]["origin"], "existing_identical")
        self.assertIsNone(result["files"][0]["expected_upload_uuid"])

    def test_checkpoint_id_survives_another_identical_name_appearing(self):
        with self.assertRaises(KeyboardInterrupt):
            self.upload(only=["test_pack_df40.zip"], progress=lambda value: (_ for _ in ()).throw(KeyboardInterrupt()))
        before = json.loads(self.state.read_text())["files"]["test_pack_df40.zip"]
        value = (self.root / "test_pack_df40.zip").read_bytes()
        self.fake.files["another"] = {"id": "another", "name": "test_pack_df40.zip", "parents": [TEST_FOLDER],
            "size": str(len(value)), "md5Checksum": hashlib.md5(value).hexdigest()}
        with self.assertRaisesRegex(DriveError, "reserved upload ID was preserved"):
            self.upload(only=["test_pack_df40.zip"])
        after = json.loads(self.state.read_text())["files"]["test_pack_df40.zip"]
        self.assertEqual(before, after)

    def test_reserved_uuid_and_server_sha256_are_verified(self):
        result = self.upload(only=["test_pack_df40.zip"])
        remote = self.fake.files[result["files"][0]["id"]]
        original = remote["sha256Checksum"]
        remote["sha256Checksum"] = "0" * 64
        with self.assertRaisesRegex(DriveError, "different file"):
            self.upload(only=["test_pack_df40.zip"])
        remote["sha256Checksum"] = original
        remote["appProperties"]["pack_upload_uuid"] = "different-owner"
        with self.assertRaisesRegex(DriveError, "ownership marker"):
            self.upload(only=["test_pack_df40.zip"])

    def test_full_range_without_completed_metadata_is_bounded_and_backed_off(self):
        original = self.fake.request
        waits = []
        def stuck(method, url, **kwargs):
            if method == "PUT":
                return Response(308, headers={"Range": "bytes=0-599999"})
            return original(method, url, **kwargs)
        self.fake.request = stuck
        self.client.sleep = waits.append
        with self.assertRaisesRegex(DriveError, "could not be confirmed"):
            self.upload(only=["test_pack_df40.zip"])
        self.assertEqual(len(waits), 7)
        self.assertTrue(all(value >= 1 for value in waits))
        self.assertEqual(self.fake.writes, [])

    def test_read_only_destination_stops_before_creating_any_remote_item(self):
        self.fake.files[ROOT_FOLDER]["capabilities"]["canAddChildren"] = False
        with self.assertRaisesRegex(DriveError, "does not permit uploads"):
            self.upload()
        self.assertEqual(self.fake.creates, [])

    def test_missing_get_parents_are_confirmed_by_same_id_in_parent_scoped_list(self):
        original = self.fake.request
        def omitted(method, url, **kwargs):
            response = original(method, url, **kwargs)
            if method == "GET" and urlparse(url).path.startswith("/drive/v3/files/") and response.status_code == 200:
                response = Response(value={key: value for key, value in response.json().items() if key != "parents"})
            return response
        self.fake.request = omitted
        result = self.upload()
        self.assertTrue(result["complete"])
        self.assertTrue(all(item["parent_verification"] == "folder_scoped_list" for item in result["files"]))
        writes = len(self.fake.writes)
        self.assertTrue(self.upload()["complete"])
        self.assertEqual(len(self.fake.writes), writes)

    def test_missing_get_parents_without_exact_listing_witness_or_conflicting_parents_fail(self):
        original = self.fake.request
        for case in ("absent", "wrong_id", "wrong_parent", "present_conflict"):
            def unconfirmed(method, url, **kwargs):
                response = original(method, url, **kwargs)
                if method == "GET" and urlparse(url).path == "/drive/v3/files/" + TEST_FOLDER:
                    value = dict(response.json())
                    if case == "present_conflict":
                        value["parents"] = ["wrong-parent"]
                    else:
                        value.pop("parents")
                    return Response(value=value)
                if method == "GET" and kwargs.get("params", {}).get("q", "").endswith("name='test_packs'"):
                    if case == "absent":
                        return Response(value={"files": []})
                    value = dict(response.json()["files"][0])
                    value["id" if case == "wrong_id" else "parents"] = "wrong-id" if case == "wrong_id" else ["wrong-parent"]
                    return Response(value={"files": [value]})
                return response
            self.fake.request = unconfirmed
            with self.subTest(case=case), self.assertRaisesRegex(DriveError, "parent"):
                self.upload()
            self.assertEqual(self.fake.creates, [])
            self.assertEqual(self.fake.writes, [])

    def test_test_archives_share_test_folder_and_train_validate_share_mffi_splits(self):
        result = self.upload()
        folders = {item["filename"]: item["folder_id"] for item in result["files"]}
        self.assertEqual(folders["test_pack_df40.zip"], TEST_FOLDER)
        self.assertEqual(folders["mffi_test.zip"], TEST_FOLDER)
        self.assertEqual(folders["mffi_train.zip"], folders["mffi_validate.zip"])
        self.assertNotEqual(folders["mffi_train.zip"], TEST_FOLDER)
        self.assertEqual(self.fake.files[folders["mffi_train.zip"]]["name"], "mffi_splits")

    def test_only_mffi_test_does_not_create_mffi_splits_and_existing_id_survives_parent_move(self):
        first = self.upload(only=["mffi_test.zip"])
        self.assertEqual(len([value for value in self.fake.creates if value[0] == "folder"]), 0)
        identifier = first["files"][0]["id"]
        remote = self.fake.files[identifier]
        old_state = self.state.read_bytes()
        writes = len(self.fake.writes)
        remote["parents"] = ["legacy-mffi-splits"]
        with self.assertRaisesRegex(DriveError, "conflicting parent"):
            self.upload(only=["mffi_test.zip"])
        self.assertEqual(self.state.read_bytes(), old_state)
        self.assertEqual(len(self.fake.writes), writes)
        remote["parents"] = [TEST_FOLDER]
        self.fake.available = 0
        resumed = self.upload(only=["mffi_test.zip"])
        self.assertEqual(resumed["files"][0]["id"], identifier)
        self.assertEqual(resumed["files"][0]["expected_upload_uuid"], first["files"][0]["expected_upload_uuid"])
        self.assertEqual(len(self.fake.writes), writes)

    def test_openforensics_profile_uploads_to_test_folder_without_mffi_and_reuses_existing_file(self):
        path = self.root / "test_pack_openforensics.zip"
        value = b"openforensics" * 50000
        path.write_bytes(value)
        row = {"dataset": "openforensics", "partition": "test", "filename": path.name,
               "final_path": str(path), "bytes": len(value), "sha256": hashlib.sha256(value).hexdigest()}
        self.manifest.write_text(json.dumps({"files": [row]}))
        result = self.upload(profile="openforensics")
        self.assertTrue(result["complete"])
        self.assertEqual(result["archives"], 1)
        self.assertEqual(result["files"][0]["folder_id"], TEST_FOLDER)
        self.assertEqual(result["files"][0]["server_sha256"], row["sha256"])
        self.assertEqual(len([item for item in self.fake.creates if item[0] == "folder"]), 0)
        writes = len(self.fake.writes)
        self.fake.available = 0
        repeated = self.upload(profile="openforensics")
        self.assertEqual(repeated["files"][0]["id"], result["files"][0]["id"])
        self.assertEqual(len(self.fake.writes), writes)
        state = json.loads(self.state.read_text())
        self.assertEqual(state["binding"]["profile"], "openforensics")

    def test_openforensics_profile_rejects_other_archives_and_incomplete_selection(self):
        with self.assertRaisesRegex(DriveError, "selected profile"):
            self.upload(profile="openforensics")
        path = self.root / "test_pack_openforensics.zip"
        value = b"openforensics"
        path.write_bytes(value)
        row = {"dataset": "openforensics", "partition": "test", "filename": path.name,
               "final_path": str(path), "bytes": len(value), "sha256": hashlib.sha256(value).hexdigest()}
        self.manifest.write_text(json.dumps({"files": [row]}))
        with self.assertRaisesRegex(DriveError, "selected profile"):
            self.upload()
        with self.assertRaisesRegex(DriveError, "selected profile"):
            self.upload(profile="openforensics", only=["mffi_test.zip"])
        self.manifest.write_text(json.dumps({"files": []}))
        with self.assertRaisesRegex(DriveError, "all expected archives"):
            self.upload(profile="openforensics")
        self.assertEqual(self.fake.creates, [])
        self.assertEqual(self.fake.writes, [])


if __name__ == "__main__":
    unittest.main()
