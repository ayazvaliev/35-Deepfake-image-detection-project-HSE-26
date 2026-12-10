import hashlib
import io
from pathlib import Path
import tempfile
import tarfile
import zlib
import unittest
from unittest.mock import patch
import zipfile

import pandas as pd

from scripts import download_test_pack_sources as D


class TestPackSourceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.content = b"selected original content"
        self.row = {
            "dataset": "openforensics", "sample_id": "face-1", "image_sample_id": "image-1",
            "input_path": "/old/data/raw/openforensics/images/Train/example.jpg",
            "image_sha256": hashlib.sha256(self.content).hexdigest(),
            "source_relative_path": "images/Train/example.jpg",
        }
        self.selection = self.root / "selection.parquet"
        pd.DataFrame([self.row]).to_parquet(self.selection, index=False)

    def acquisition(self):
        result = D.Acquisition(self.selection, self.root / "raw", "openforensics")
        self.addCleanup(result.lock.close)
        return result

    def zip_block(self, row):
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("Train/example.jpg", self.content)
        payload = stream.getvalue()
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            info = archive.infolist()[0]
            end = archive.start_dir
        record = {
            **row, "sample_id": row["image_sample_id"], "relative_path": row["source_relative_path"],
            "archive_member": info.filename, "zip_header_offset": info.header_offset,
            "zip_entry_end": end, "zip_compression": info.compress_type,
            "compressed_bytes": info.compress_size, "uncompressed_bytes": info.file_size,
            "zip_crc32": f"{info.CRC:08x}",
        }

        class Remote:
            def _request(self, first, last):
                return payload[first:last + 1], f"bytes {first}-{last}/{len(payload)}"

        return Remote(), [info.header_offset, end - 1, [record]]

    def test_selected_zip_crc_and_sha_publish_exact_original(self):
        acquisition = self.acquisition()
        remote, block = self.zip_block(self.row)
        result = D.checked_zip_block(remote, block, acquisition)
        self.assertEqual(len(result), 1)
        self.assertEqual(D.destination_for(acquisition.output, self.row).read_bytes(), self.content)

    def test_wrong_expected_sha_never_publishes_final_source(self):
        acquisition = self.acquisition()
        wrong = dict(self.row, image_sha256="0" * 64)
        remote, block = self.zip_block(wrong)
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            D.checked_zip_block(remote, block, acquisition)
        self.assertFalse(D.destination_for(acquisition.output, self.row).exists())

    def test_existing_unrelated_final_source_is_preserved(self):
        acquisition = self.acquisition()
        destination = D.destination_for(acquisition.output, self.row)
        destination.parent.mkdir(parents=True)
        destination.write_bytes(b"unrelated user file")
        remote, block = self.zip_block(self.row)
        with self.assertRaisesRegex(ValueError, "Existing selected source differs"):
            D.checked_zip_block(remote, block, acquisition)
        self.assertEqual(destination.read_bytes(), b"unrelated user file")

    def test_control_directory_symlink_is_rejected(self):
        raw = self.root / "raw"
        raw.mkdir()
        victim = self.root / "victim"
        victim.mkdir()
        (raw / "_acquisition").symlink_to(victim, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "control directory"):
            self.acquisition()
        self.assertEqual(list(victim.iterdir()), [])

    def test_source_symlink_and_relative_escape_are_rejected(self):
        acquisition = self.acquisition()
        for value in ("../escape", "/absolute", "images/./image.jpg", "images/../image.jpg"):
            with self.assertRaises(ValueError):
                D.safe_relative(value)
        (acquisition.output / "openforensics").symlink_to(self.root, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "Symlink"):
            D.destination_for(acquisition.output, self.row)

    def test_resume_revalidates_original_sha_and_preserves_owned_checkpoint(self):
        acquisition = self.acquisition()
        source = self.root / "input"
        source.write_bytes(self.content)
        D.promote_source(source, acquisition, self.row)
        acquisition.record(self.row, {"kind": "test"})
        acquisition.save()
        acquisition.lock.close()
        resumed = self.acquisition()
        self.assertEqual(resumed.pending(), [])
        D.destination_for(resumed.output, self.row).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            resumed.pending()

    def test_unrelated_df40_control_file_is_not_overwritten(self):
        row = dict(self.row, dataset="df40")
        pd.DataFrame([row]).to_parquet(self.selection, index=False)
        path = self.root / "raw/df40/inventory.parquet"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"unrelated inventory")
        with self.assertRaisesRegex(ValueError, "unowned DF40"):
            D.Acquisition(self.selection, self.root / "raw", "df40")
        self.assertEqual(path.read_bytes(), b"unrelated inventory")

    def test_parallel_ranges_reassemble_exact_uneven_bounded_stream(self):
        content = bytes(range(251)) * 1003

        class Remote:
            def __init__(self, url):
                self.size = len(content)

            def _request(self, first, last):
                return content[first:last + 1], f"bytes {first}-{last}/{len(content)}"

            def close(self):
                pass

        with patch.object(D, "HTTPRangeFile", Remote):
            reader = D.OrderedRangeReader("test", len(content), workers=4, chunk_size=4096)
            try:
                result = []
                for size in (1, 1500, 17313, 4096):
                    result.append(reader.read(size))
                while True:
                    block = reader.read(1023)
                    if not block:
                        break
                    result.append(block)
                self.assertEqual(b"".join(result), content)
                self.assertEqual(reader.position, len(content))
                self.assertEqual(reader.bytes_completed, len(content))
                self.assertEqual(reader.read(0), b"")
                with self.assertRaises(ValueError):
                    reader.read()
            finally:
                reader.close()


    def test_parallel_response_adapter_supports_recovery_request_protocol(self):
        content = b"bounded compressed source bytes"

        class Remote:
            def __init__(self, url):
                self.size = len(content)

            def _request(self, first, last):
                return content[first:last + 1], f"bytes {first}-{last}/{len(content)}"

            def close(self):
                pass

        def recover(root, probe_bytes, request_get=None):
            self.assertGreaterEqual(probe_bytes, len(content))
            with request_get(D.df40_tar_module.SOURCE_URL + "?probe=test") as response:
                response.raise_for_status()
                self.assertEqual(response.status_code, 200)
                self.assertEqual(int(response.headers["Content-Length"]), len(content))
                self.assertEqual(response.raw.read(len(content)), content)
            return 0

        original_get = D.requests.get
        with patch.object(D, "HTTPRangeFile", Remote), patch.object(D.df40_tar_module, "ARCHIVE_BYTES", len(content)), patch.object(D.df40_tar_module, "recover", recover):
            self.assertEqual(D.recover_df40_parallel(self.root, workers=2, chunk_size=4), 0)
        self.assertIs(D.requests.get, original_get)


    def test_real_native_recovery_reads_parallel_tar_and_verifies_selected_members(self):
        rows = []
        output = self.root / "native"
        output.mkdir()
        stream = io.BytesIO()
        with tarfile.open(fileobj=stream, mode="w:gz") as archive:
            for index, method in enumerate(("e4e", "pixart")):
                content = f"synthetic native member {method}".encode()
                member_path = f"{method}/ff/video{index}/inversions/example.jpg"
                row = {
                    "sample_id": method + "-selected", "native_method": method,
                    "archive_id": method + "-archive", "archive_partition": "test",
                    "archive_member": member_path, "zip_crc32": f"{zlib.crc32(content) & 0xFFFFFFFF:08x}",
                    "uncompressed_bytes": len(content),
                }
                rows.append(row)
                info = tarfile.TarInfo("DF40/" + member_path)
                info.size = len(content)
                archive.addfile(info, io.BytesIO(content))
        payload = stream.getvalue()
        frame = pd.DataFrame(rows)
        frame.to_parquet(output / "inventory.parquet", index=False)
        frame.to_parquet(output / "selection.parquet", index=False)

        class Remote:
            def __init__(self, url):
                self.size = len(payload)

            def _request(self, first, last):
                return payload[first:last + 1], f"bytes {first}-{last}/{len(payload)}"

            def close(self):
                pass

        with patch.object(D, "HTTPRangeFile", Remote), patch.object(D.df40_tar_module, "ARCHIVE_BYTES", len(payload)), patch.object(D.df40_tar_module, "ARCHIVE_SHA256", hashlib.sha256(payload).hexdigest()):
            self.assertEqual(D.recover_df40_parallel(output, workers=2, chunk_size=64), 0)
        for method in ("e4e", "pixart"):
            row = next(row for row in rows if row["native_method"] == method)
            destination = output / "images/test" / row["archive_member"]
            self.assertEqual(destination.read_bytes(), f"synthetic native member {method}".encode())
        import json
        progress = json.loads((output / "metadata/stream_progress.json").read_text())
        self.assertEqual(progress["status"], "complete")
        self.assertEqual(progress["recovered_images"], 2)
        self.assertIsNotNone(progress["first_native_verified"])


    def test_mffi_parallel_stream_saves_only_selected_and_verifies_full_archive_sha(self):
        row = dict(self.row, dataset="mffi", source_relative_path="phase2/test/example.jpg",
                   input_path="/old/data/raw/mffi/phase2/test/example.jpg")
        pd.DataFrame([row]).to_parquet(self.selection, index=False)
        stream = io.BytesIO()
        with tarfile.open(fileobj=stream, mode="w:gz") as archive:
            for name, content in (("example.jpg", self.content), ("unselected.jpg", b"unselected image")):
                info = tarfile.TarInfo("test/" + name)
                info.size = len(content)
                archive.addfile(info, io.BytesIO(content))
        payload = stream.getvalue()

        class Remote:
            def __init__(self, url):
                self.size = len(payload)

            def _request(self, first, last):
                return payload[first:last + 1], f"bytes {first}-{last}/{len(payload)}"

            def close(self):
                pass

        acquisition = D.Acquisition(self.selection, self.root / "raw", "mffi")
        self.addCleanup(acquisition.lock.close)
        with patch.object(D, "HTTPRangeFile", Remote), patch.object(D, "MFFI_BYTES", len(payload)), patch.object(D, "MFFI_SHA256", hashlib.sha256(payload).hexdigest()):
            D.acquire_mffi(acquisition, workers=2)
        self.assertEqual(D.destination_for(acquisition.output, row).read_bytes(), self.content)
        self.assertFalse((acquisition.output / "mffi/phase2/test/unselected.jpg").exists())
        self.assertTrue(acquisition.state["sources"]["mffi"]["full_archive_sha256_verified"])
        self.assertEqual(acquisition.state["sources"]["mffi"]["completed_range_bytes"], len(payload))

    def test_large_plan_checkpoint_count_is_bounded(self):
        frame = pd.DataFrame([dict(self.row, image_sample_id=f"image-{index}") for index in range(10001)])
        frame.to_parquet(self.selection, index=False)
        acquisition = self.acquisition()
        self.assertGreaterEqual(acquisition.checkpoint_step, 100)
        self.assertLessEqual(len(acquisition.rows) / acquisition.checkpoint_step, 51)


if __name__ == "__main__":
    unittest.main()
