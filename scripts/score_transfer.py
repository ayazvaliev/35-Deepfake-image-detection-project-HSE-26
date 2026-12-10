import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))
from notebook_src.resnet_finetune import metrics, score_images

PACKS_DIR = ROOT / "data" / "raw" / "test_packs"
PACKS = ["test_pack_df40", "mffi_test", "test_pack_140k", "test_pack_openforensics"]
RESULTS = ROOT / "results" / "finetune_140k"
WEIGHTS = RESULTS / "ft_flip_1.0_42.pt"
# 99th percentile of real scores on valid 140k, as in ML.ipynb evaluate("ft_flip_1.0_42")
THRESHOLD = 0.962291


def score_pack(pack):
    labels = pd.read_csv(PACKS_DIR / pack / "labels.csv", keep_default_na=False)
    images = [PACKS_DIR / pack / name for name in labels["filename"]]
    return labels.assign(набор=pack, score=score_images(WEIGHTS, images))


def summary_rows(frame, pack):
    target, score = frame["label"].to_numpy(), frame["score"].to_numpy()
    rows = [{"набор": pack, "n_real": int((target == 0).sum()), "n_fake": int((target == 1).sum()),
             **metrics(target, score, THRESHOLD)}]
    fakes = frame[frame["label"] == 1]
    for generator, group in fakes.groupby("generator"):
        rows.append({"набор": f"{pack}: {generator}", "n_fake": len(group),
                     "tpr_thr": float((group["score"] > THRESHOLD).mean())})
    return rows


def main():
    start = time.time()
    frames = []
    for pack in PACKS:
        frames.append(score_pack(pack))
        print(f"{pack}: {len(frames[-1])} images, {time.time() - start:.0f} s", flush=True)
    scores = pd.concat(frames, ignore_index=True)
    scores[["набор", "filename", "label", "generator", "score"]].to_csv(RESULTS / "transfer_scores.csv.gz", index=False)
    rows = [row for pack, frame in zip(PACKS, frames) for row in summary_rows(frame, pack)]
    columns = ["набор", "n_real", "n_fake", "tpr@fpr1", "tpr@fpr5", "auc", "fpr_thr", "tpr_thr"]
    summary = pd.DataFrame(rows, columns=columns).astype({"n_real": "Int64", "n_fake": "Int64"})
    summary.to_csv(RESULTS / "transfer.csv", index=False)
    print(f"total {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
