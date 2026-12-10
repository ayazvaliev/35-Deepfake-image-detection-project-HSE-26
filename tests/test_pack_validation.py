import csv
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path
import tempfile
import unittest
import zipfile

import cv2
import numpy as np
import pandas as pd

from scripts.validate_test_packs import save_receipt, validate_pack, zip64_layout


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def fixture(root):
    records, pixels = [], {}
    for number, (partition, target) in enumerate((("train", 0), ("train", 1), ("train", 1), ("validate", 0), ("test", 1))):
        image = np.full((256, 256, 3), (number * 20 + 1, number * 25 + 2, number * 30 + 3), np.uint8)
        identifier = "mffi:" + str(number)
        crop_sha = hashlib.sha256(f"{image.dtype}:{image.shape}:".encode() + image.tobytes()).hexdigest()
        relative = "images/" + ("fake" if target else "real") + "/" + str(number) + ".png"
        record = {"sample_id": identifier, "image_sample_id": identifier + ":image", "dataset": "mffi",
                  "partition": partition, "target": target, "generator": "unknown" if target else "real",
                  "group_id": "group:" + str(number), "image_sha256": digest("file" + str(number)),
                  "decoded_sha256": digest("decoded" + str(number)), "crop_sha256": crop_sha,
                  "filename": partition + "/" + relative, "label_generator": "unknown" if target else ""}
        records.append(record)
        pixels[relative] = image
    selection = pd.DataFrame(records)
    selected_path = root / "selection.parquet"
    frozen_path = root / "frozen.tsv.gz"
    selection.to_parquet(selected_path, index=False)
    selection.to_csv(frozen_path, sep="\t", index=False, compression="gzip")
    archive = root / "mffi_train.zip"
    write_zip(archive, selection.loc[selection.partition.eq("train")], pixels)
    return archive, selected_path, frozen_path, selection, pixels


def write_zip(path, selected, pixels, header=None, unsafe_name=None, wrong_pixels=False):
    labels = io.StringIO(newline="")
    writer = csv.writer(labels)
    writer.writerow(header or ["filename", "label", "generator"])
    with zipfile.ZipFile(path, "w") as archive:
        for index, row in enumerate(selected.itertuples()):
            name = row.filename.removeprefix(row.partition + "/")
            actual_name = unsafe_name if unsafe_name and index == 0 else name
            image = pixels[name].copy()
            if wrong_pixels and index == 0:
                image[0, 0, 0] += 1
            ok, content = cv2.imencode(".png", image)
            if not ok:
                raise RuntimeError("Fixture PNG encoding failed")
            archive.writestr(actual_name, content.tobytes())
            writer.writerow([actual_name, row.target, row.label_generator])
        archive.writestr("labels.csv", labels.getvalue())


class PackValidationTests(unittest.TestCase):
    def test_all_pixels_and_original_train_membership_match_with_parallel_workers(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive, selected, frozen, frame, pixels = fixture(root)
            one = validate_pack(archive, selected, frozen, "mffi", "train", workers=1, require_full_partition=True)
            many = validate_pack(archive, selected, frozen, "mffi", "train", workers=4, require_full_partition=True)
            self.assertEqual(one["all_png_checked"], 3)
            self.assertEqual(one["class_counts"], {"0": 1, "1": 2})
            self.assertEqual(one["real_generator_counts"], {"": 1})
            self.assertEqual(one["fake_generator_counts"], {"unknown": 2})
            self.assertEqual(one["ordered_png_and_frozen_pixel_digest_sha256"], many["ordered_png_and_frozen_pixel_digest_sha256"])
            self.assertEqual(one["archive_sha256"], many["archive_sha256"])
            self.assertTrue(one["selection_partition_prefix_stripped"])
            self.assertTrue(all(value == 0 for value in one["cross_partition_overlaps"].values()))

    def test_full_partition_cannot_silently_omit_frozen_rows(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive, selected, frozen, frame, pixels = fixture(root)
            frame.loc[frame.sample_id.ne("mffi:1")].to_parquet(selected, index=False)
            with self.assertRaisesRegex(ValueError, "every frozen"):
                validate_pack(archive, selected, frozen, "mffi", "train", require_full_partition=True)

    def test_source_metadata_changes_and_cross_partition_hashes_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive, selected, frozen, frame, pixels = fixture(root)
            changed = frame.copy()
            changed.loc[0, "target"] = 1
            changed.to_parquet(selected, index=False)
            with self.assertRaisesRegex(ValueError, "target"):
                validate_pack(archive, selected, frozen, "mffi", "train")
            frame.to_parquet(selected, index=False)
            frame.loc[3, "group_id"] = frame.loc[0, "group_id"]
            frame.to_csv(frozen, sep="\t", index=False, compression="gzip")
            with self.assertRaisesRegex(ValueError, "Cross-partition"):
                validate_pack(archive, selected, frozen, "mffi", "train")

    def test_wrong_png_pixels_and_labels_header_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive, selected, frozen, frame, pixels = fixture(root)
            train = frame.loc[frame.partition.eq("train")]
            write_zip(archive, train, pixels, wrong_pixels=True)
            with self.assertRaisesRegex(ValueError, "frozen crop SHA256"):
                validate_pack(archive, selected, frozen, "mffi", "train")
            write_zip(archive, train, pixels, header=["filename", "target", "generator"])
            with self.assertRaisesRegex(ValueError, "header"):
                validate_pack(archive, selected, frozen, "mffi", "train")

    def test_unsafe_names_and_extra_members_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive, selected, frozen, frame, pixels = fixture(root)
            train = frame.loc[frame.partition.eq("train")]
            write_zip(archive, train, pixels, unsafe_name="../foreign.png")
            frame.loc[0, "filename"] = "train/../foreign.png"
            frame.to_parquet(selected, index=False)
            with self.assertRaisesRegex(ValueError, "Unsafe ZIP"):
                validate_pack(archive, selected, frozen, "mffi", "train")
            archive, selected, frozen, frame, pixels = fixture(root)
            with zipfile.ZipFile(archive, "a") as stream:
                stream.writestr("unrelated.txt", "keep")
            with self.assertRaisesRegex(ValueError, "entry count"):
                validate_pack(archive, selected, frozen, "mffi", "train")

    def test_receipt_refuses_unrelated_or_changed_artifact_without_overwriting(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive, selected, frozen, frame, pixels = fixture(root)
            record = validate_pack(archive, selected, frozen, "mffi", "train")
            output = root / "receipt.json"
            output.write_text("{}")
            with self.assertRaisesRegex(ValueError, "another tool"):
                save_receipt(record, output)
            self.assertEqual(output.read_text(), "{}")
            output.unlink()
            save_receipt(record, output)
            original = output.read_bytes()
            changed = {**record, "archive_sha256": "a" * 64}
            with self.assertRaisesRegex(ValueError, "another archive"):
                save_receipt(changed, output)
            self.assertEqual(output.read_bytes(), original)
            self.assertEqual(json.loads(original)["packs"]["mffi:train"]["all_png_checked"], 3)

    def test_parallel_partition_receipts_keep_every_completed_pack(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive, selected, frozen, frame, pixels = fixture(root)
            record = validate_pack(archive, selected, frozen, "mffi", "train")
            output = root / "receipt.json"
            records = [{**record, "partition": partition} for partition in ("train", "validate", "test")]
            with ThreadPoolExecutor(max_workers=3) as executor:
                list(executor.map(lambda value: save_receipt(value, output), records))
            self.assertEqual(set(json.loads(output.read_text())["packs"]), {"mffi:train", "mffi:validate", "mffi:test"})

    def test_openforensics_cli_balanced_faces_and_cross_dataset_near_copy_groups(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive, selected, frozen, frame, pixels = fixture(root)
            faces = frame.loc[[0, 1, 3, 4]].copy()
            faces["filename"] = ["test/" + name.split("/", 1)[1] for name in faces.filename]
            faces["partition"] = "test"
            faces["dataset"] = "openforensics"
            faces["sample_id"] = faces.sample_id.str.replace("mffi:", "openforensics:", regex=False)
            faces["image_sample_id"] = faces.image_sample_id.str.replace("mffi:", "openforensics:", regex=False)
            faces.to_parquet(selected, index=False)
            archive = root / "test_pack_openforensics.zip"
            write_zip(archive, faces, pixels)
            old_train_copy = faces.iloc[0].to_dict()
            old_train_copy.update(dataset="mffi", partition="train", sample_id="mffi:old-train-copy",
                                  image_sample_id="mffi:old-train-source", image_sha256=digest("other-source-bytes"),
                                  decoded_sha256=digest("other-decoded-pixels"), crop_sha256=digest("other-crop-pixels"))
            pd.concat([faces, pd.DataFrame([old_train_copy])]).to_csv(frozen, sep="\t", index=False, compression="gzip")
            with self.assertRaisesRegex(ValueError, "Cross-partition") as caught:
                validate_pack(archive, selected, frozen, "openforensics", "test")
            self.assertIn("'group_id': 1", str(caught.exception))
            self.assertIn("'image_sha256': 0", str(caught.exception))
            self.assertIn("'decoded_sha256': 0", str(caught.exception))
            self.assertIn("'crop_sha256': 0", str(caught.exception))
            faces.to_csv(frozen, sep="\t", index=False, compression="gzip")
            output = root / "of_validation.json"
            command = [sys.executable, str(Path(__file__).resolve().parents[1] / "scripts/validate_test_packs.py"),
                       "--archive", str(archive), "--selection", str(selected), "--frozen-manifest", str(frozen),
                       "--dataset", "openforensics", "--partition", "test", "--expected-rows", "4",
                       "--workers", "2", "--output", str(output)]
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            record = json.loads(output.read_text())["packs"]["openforensics:test"]
            self.assertEqual(record["class_counts"], {"0": 2, "1": 2})
            self.assertEqual(record["all_png_checked"], 4)
            self.assertTrue(all(value == 0 for value in record["cross_partition_overlaps"].values()))

    def test_zip64_entry_accounting_above_65535(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "many.zip"
            with zipfile.ZipFile(path, "w", allowZip64=True) as archive:
                for index in range(65536):
                    archive.writestr(str(index), b"")
            result = zip64_layout(path, 65536)
            self.assertTrue(result["used"])
            self.assertTrue(result["required"])
            self.assertEqual(result["entries"], 65536)
            with self.assertRaisesRegex(ValueError, "entry count"):
                zip64_layout(path, 65535)


if __name__ == "__main__":
    unittest.main()
