import gzip
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import cv2
import numpy as np
import pandas as pd

from scripts.build_test_packs import (
    capped_equal_allocation, export_png_packs, plan_test_packs, read_manifest,
    verify_manifest_file, write_plan, reuse_selection_plan, read_selection_plan, DATASETS, DEFAULT_DATASETS,
)
from src.preprocessing.verification_views import view_pixel_sha256


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def row(dataset, identifier, target, partition="test", method=""):
    relative = "phase2/test/" + identifier + ".jpg"
    return {
        "dataset": dataset, "sample_id": dataset + ":" + identifier,
        "image_sample_id": dataset + ":image:" + identifier, "partition": partition,
        "target": target, "eligible": True, "generator": method if target else "real",
        "native_method": method, "input_path": "/previous/data/raw/" + dataset + "/" + relative,
        "crop_bounds": "[-4,7,48,48]", "group_id": dataset + ":group:" + identifier,
        "image_sha256": digest("file:" + dataset + identifier),
        "decoded_sha256": digest("decoded:" + dataset + identifier),
        "crop_sha256": digest("crop:" + dataset + identifier),
        "flags": "[]", "exclusion_flags": "[]", "face_mask_fraction_of_crop": 0.6,
        "source_format": "JPEG", "source_jpeg_quality_bin": "95",
        "yaw_bin": "frontal", "light_bin": "medium", "face_mask_fraction_of_crop_bin": "[0.5,0.75)",
    }


def fixture():
    records = [row("df40", "real-" + str(index), 0) for index in range(3)]
    records[1]["group_id"] = records[0]["group_id"]
    for index in range(17):
        for number in range(1 if index == 0 else 2 if index == 1 else 5):
            records.append(row("df40", f"fake-{index}-{number}", 1, method=f"method-{index:02}"))
    for dataset in ("openforensics", "mffi"):
        for target in (0, 1):
            for index in range(10):
                current = row(dataset, f"class-{target}-{index}", target)
                current["yaw_bin"] = "frontal" if index % 2 else "profile"
                if index == 9:
                    current["group_id"] = dataset + ":group:class-" + str(target) + "-8"
                records.append(current)
    records.append(row("140k", "train-reference", 0, partition="train"))
    return pd.DataFrame(records)


class TestPackPlanningTests(unittest.TestCase):
    def test_equal_quotas_take_all_rare_methods_before_redistributing(self):
        self.assertEqual(capped_equal_allocation({"a": 1, "b": 2, "c": 100, "d": 100}, 20),
                         {"a": 1, "b": 2, "c": 9, "d": 8})
        with self.assertRaises(ValueError):
            capped_equal_allocation({"a": 1, "b": 2}, 4)

    def test_selection_is_repeatable_under_row_reordering_and_keeps_all_df40_reals(self):
        frame = fixture()
        selected, audit, mffi = plan_test_packs(frame, datasets=DATASETS, per_class=4, df40_fake_count=35)
        reordered, second, _ = plan_test_packs(frame.sample(frac=1, random_state=7), datasets=DATASETS, per_class=4, df40_fake_count=35)
        self.assertEqual(selected["sample_id"].tolist(), reordered["sample_id"].tolist())
        self.assertEqual(audit["selection_sha256"], second["selection_sha256"])
        df40 = selected.loc[selected.dataset.eq("df40")]
        self.assertEqual(df40.target.value_counts().to_dict(), {1: 35, 0: 3})
        self.assertEqual(df40.loc[df40.target.eq(1), "native_method"].nunique(), 17)
        self.assertEqual(audit["df40_fake_method_quotas"]["method-00"], 1)
        for dataset in ("openforensics", "mffi"):
            part = selected.loc[selected.dataset.eq(dataset)]
            self.assertEqual(part.target.value_counts().to_dict(), {0: 4, 1: 4})
            self.assertFalse(part.group_id.duplicated().any())
            self.assertFalse(part.image_sample_id.duplicated().any())
        self.assertEqual(len(mffi), 20)

    def test_default_scope_and_pinned_subset_preserve_ids_filenames_and_reject_tampering(self):
        frame = fixture()
        original, _, _ = plan_test_packs(frame, datasets=DATASETS, per_class=4, df40_fake_count=35)
        pinned, audit, _ = reuse_selection_plan(frame, original)
        expected = original.loc[original.dataset.isin(DEFAULT_DATASETS)].reset_index(drop=True)
        self.assertEqual(pinned.sample_id.tolist(), expected.sample_id.tolist())
        self.assertEqual(pinned.filename.tolist(), expected.filename.tolist())
        self.assertEqual(set(pinned.dataset), {"df40", "mffi"})
        self.assertEqual(audit["selection_mode"], "validated_pinned_selection_without_resampling")
        default, _, _ = plan_test_packs(frame, per_class=4, df40_fake_count=35)
        self.assertEqual(set(default.dataset), {"df40", "mffi"})
        corrupt = original.copy()
        corrupt.loc[corrupt.dataset.eq("mffi"), "crop_sha256"] = "a" * 64
        with self.assertRaisesRegex(ValueError, "differs from frozen"):
            reuse_selection_plan(frame, corrupt)

    def test_published_pinned_selection_sidecar_rejects_changed_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "test_pack_selection.parquet"
            frame = fixture()
            frame.to_parquet(path, index=False)
            path.with_suffix(".json").write_text(json.dumps({
                "selection_file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }))
            self.assertEqual(len(read_selection_plan(path)), len(frame))
            path.write_bytes(path.read_bytes() + b"changed")
            with self.assertRaisesRegex(ValueError, "Pinned selection file SHA256"):
                read_selection_plan(path)

    def test_train_overlap_and_missing_mask_are_rejected(self):
        frame = pd.DataFrame([row("mffi", "real", 0), row("mffi", "fake", 1), row("140k", "held", 0, "train")])
        frame.loc[2, "group_id"] = frame.loc[0, "group_id"]
        with self.assertRaisesRegex(ValueError, "overlap"):
            plan_test_packs(frame, datasets=("mffi",), per_class=1)
        frame.loc[2, "group_id"] = "unique-heldout"
        frame.loc[0, "face_mask_fraction_of_crop"] = None
        with self.assertRaisesRegex(ValueError, "mask occupancy"):
            plan_test_packs(frame, datasets=("mffi",), per_class=1)

    def test_plan_owns_its_output_preserves_export_audit_and_writes_all_mffi_parts(self):
        frame = pd.DataFrame([row("mffi", "real", 0), row("mffi", "fake", 1),
                              row("mffi", "train", 0, "train"), row("mffi", "valid", 1, "validate")])
        selected, audit, mffi = plan_test_packs(frame, datasets=("mffi",), per_class=1)
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            (output / "unrelated.txt").write_text("keep")
            with self.assertRaisesRegex(ValueError, "ownership"):
                write_plan(selected, audit, mffi, output)
            (output / "unrelated.txt").unlink()
            audit["export"] = {"proof": "preserve"}
            write_plan(selected, audit, mffi, output)
            repeated = {key: value for key, value in audit.items() if key != "export"}
            write_plan(selected, repeated, mffi, output)
            self.assertEqual(json.loads((output / "audit.json").read_text())["export"], {"proof": "preserve"})
            all_mffi = pd.read_csv(output / "mffi_split_manifest.csv")
            self.assertEqual(set(all_mffi.partition), {"train", "validate", "test"})
            full, _, _ = plan_test_packs(frame, datasets=("mffi",), full_mffi=True)
            self.assertEqual(len(full), 4)
            self.assertTrue(all(name.startswith(part + "/images/") for name, part in zip(full.filename, full.partition)))

    def test_gzip_magic_and_sidecar_hash_are_checked(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "input.part"
            content = fixture().to_csv(sep="\t", index=False).encode()
            path.write_bytes(gzip.compress(content, mtime=0))
            self.assertEqual(len(read_manifest(path)), len(fixture()))
            sidecar = root / "input.json"
            sidecar.write_text(json.dumps({"archive_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                            "archive_bytes": path.stat().st_size}))
            verify_manifest_file(path, sidecar)
            path.write_bytes(path.read_bytes() + b"tampered")
            with self.assertRaisesRegex(ValueError, "sidecar"):
                verify_manifest_file(path, sidecar)


class TestPackPixelTests(unittest.TestCase):
    def make_selection(self, root, partitions=("test",)):
        records = []
        expected = {}
        for partition_index, partition in enumerate(partitions):
            for target in (0, 1):
                identifier = f"pixel-{partition}-{target}"
                current = row("mffi", identifier, target, partition=partition)
                current["generator"] = "unknown" if target else "real"
                image = np.zeros((64, 64, 3), np.uint8)
                image[..., 0] = np.arange(64, dtype=np.uint8)[None, :] * 3
                image[..., 1] = np.arange(64, dtype=np.uint8)[:, None] * 3
                image[..., 2] = 15 + target * 70 + partition_index * 30
                ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])
                self.assertTrue(ok)
                content = encoded.tobytes()
                image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
                square = np.full((48, 48, 3), 127, np.uint8)
                square[:, 4:] = image[7:55, :44]
                crop = cv2.resize(square, (256, 256), interpolation=cv2.INTER_CUBIC)
                current.update(image_sha256=hashlib.sha256(content).hexdigest(), decoded_sha256=view_pixel_sha256(image),
                               crop_sha256=view_pixel_sha256(crop))
                path = root / "raw/mffi/phase2/test" / (identifier + ".jpg")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
                expected[current["sample_id"]] = crop
                records.append(current)
        selection, audit, mffi = plan_test_packs(pd.DataFrame(records), datasets=("mffi",), per_class=1, full_mffi=len(partitions) > 1)
        write_plan(selection, audit, mffi, root / "out")
        return selection, expected

    def test_exact_png_labels_zip_and_resume_without_raw_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            selection, expected = self.make_selection(root)
            first = export_png_packs(selection, root / "out", root / "raw", workers=1)
            parallel = export_png_packs(selection, root / "parallel", root / "raw", workers=8)
            self.assertEqual(first["packs"][0]["sha256"], parallel["packs"][0]["sha256"])
            archive = root / "out/test_pack_mffi.zip"
            with zipfile.ZipFile(archive) as stream:
                self.assertIsNone(stream.testzip())
                self.assertEqual(set(stream.namelist()), {"labels.csv", *selection.filename})
            labels = pd.read_csv(root / "out/mffi/labels.csv", keep_default_na=False)
            self.assertEqual(list(labels), ["filename", "label", "generator"])
            self.assertEqual(labels.set_index("label").generator.to_dict(), {0: "", 1: "unknown"})
            for record in selection.itertuples():
                actual = cv2.imread(str(root / "out/mffi" / record.filename))
                np.testing.assert_array_equal(actual, expected[record.sample_id])
            for path in (root / "raw").rglob("*.jpg"):
                path.unlink()
            second = export_png_packs(selection, root / "out", root / "raw", workers=8)
            self.assertEqual(first["packs"][0]["sha256"], second["packs"][0]["sha256"])
            self.assertEqual(second["resumed_expected_pixel_png_rows"], 2)

    def test_full_mffi_exports_three_standalone_zip64_partitions(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            selection, expected = self.make_selection(root, partitions=("train", "validate", "test"))
            with patch.object(zipfile, "ZIP_FILECOUNT_LIMIT", 2):
                result = export_png_packs(selection, root / "out", root / "raw", full_mffi=True,
                                          zip_per_split=True, workers=4)
            self.assertEqual(len(result["packs"]), 3)
            self.assertEqual(result["maximum_pending_tasks"], 8)
            for partition in ("train", "validate", "test"):
                path = root / "out" / ("mffi_" + partition + ".zip")
                self.assertIn(b"PK\x06\x06", path.read_bytes())
                with zipfile.ZipFile(path) as stream:
                    self.assertIsNone(stream.testzip())
                    self.assertEqual(len(stream.namelist()), 3)
                    self.assertIn("labels.csv", stream.namelist())
                    self.assertFalse(any(name.startswith(partition + "/") for name in stream.namelist()))
                labels = pd.read_csv(root / "out/mffi" / partition / "labels.csv", keep_default_na=False)
                self.assertEqual(list(labels), ["filename", "label", "generator"])
                self.assertEqual(set(labels.label), {0, 1})

    def test_changed_original_wrong_crop_and_corrupt_existing_zip_fail_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            selection, _ = self.make_selection(root)
            original = root / "raw/mffi" / selection.iloc[0].source_relative_path
            content = original.read_bytes()
            original.write_bytes(content + b"changed")
            with self.assertRaisesRegex(ValueError, "Original image SHA256"):
                export_png_packs(selection, root / "out", root / "raw")
            original.write_bytes(content)
            wrong = selection.copy()
            wrong.loc[0, "crop_sha256"] = "a" * 64
            with self.assertRaisesRegex(ValueError, "crop pixel SHA256"):
                export_png_packs(wrong, root / "out", root / "raw")
            export_png_packs(selection, root / "out", root / "raw")
            archive = root / "out/test_pack_mffi.zip"
            archive.write_bytes(b"not a ZIP")
            with self.assertRaisesRegex(ValueError, "ZIP"):
                export_png_packs(selection, root / "out", root / "raw")
            self.assertEqual(archive.read_bytes(), b"not a ZIP")

    def test_corrupt_png_and_symlink_outputs_are_never_overwritten(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            selection, _ = self.make_selection(root)
            crop = root / "out/mffi" / selection.iloc[0].filename
            crop.parent.mkdir(parents=True)
            crop.write_bytes(b"unrelated")
            with self.assertRaisesRegex(ValueError, "not PNG"):
                export_png_packs(selection, root / "out", root / "raw")
            self.assertEqual(crop.read_bytes(), b"unrelated")
            crop.unlink()
            outside = root / "outside"
            outside.mkdir()
            crop.symlink_to(outside / "foreign.png")
            with self.assertRaisesRegex(ValueError, "symlink"):
                export_png_packs(selection, root / "out", root / "raw")
            self.assertFalse((outside / "foreign.png").exists())


if __name__ == "__main__":
    unittest.main()
