import os
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from .of_baseline import color_jitter, device, jpeg, resize, resnet, to_tensor

AUGMENTATIONS = ["none", "flip", "jpeg", "scale", "blur", "color", "all"]
FRACTIONS = [0.1, 0.25, 0.5, 1.0]
# with 2 workers JPEG decoding starves the GPU
NUM_WORKERS = min(8, os.cpu_count() or 2)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_rgb(path):
    return cv2.cvtColor(cv2.imread(str(path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def augment(image, name, rng):
    def use(kind):
        return name in (kind, "all") and rng.random() < 0.5

    image = np.asarray(image)
    if use("flip"):
        image = image[:, ::-1]
    if use("scale"):
        side = int(rng.integers(192, 257))
        top, left = (int(rng.integers(0, image.shape[0] - side + 1)) for _ in range(2))
        image = image[top:top + side, left:left + side]
    image = np.ascontiguousarray(image)
    if use("jpeg"):
        image = jpeg(image, int(rng.integers(40, 101)))
    if use("blur"):
        image = cv2.GaussianBlur(image, (0, 0), float(rng.uniform(0.2, 1.5)))
    image = resize(image, 224)
    return color_jitter(image, rng) if use("color") else image


class FaceDataset(Dataset):
    def __init__(self, images, rows, targets, augmentation="none", seed=42, jpeg_quality=None):
        self.images = images
        self.jpeg_quality = jpeg_quality
        self.rows = np.asarray(rows)
        self.targets = targets
        self.augmentation = augmentation
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image = self.images[row]
        if isinstance(image, (str, Path)):
            image = read_rgb(image)
        if self.jpeg_quality:
            image = jpeg(image, self.jpeg_quality)
        view = augment(image, self.augmentation, self.rng)
        return to_tensor([view])[0], torch.tensor(self.targets[row], dtype=torch.float32)


# each worker copy gets its own rng, otherwise workers repeat the same augmentations
def seed_worker(_):
    info = torch.utils.data.get_worker_info()
    info.dataset.rng = np.random.default_rng(torch.initial_seed() % 2**32)


def make_loader(images, rows, targets, augmentation="none", balanced=False, seed=42, batch_size=64, num_workers=NUM_WORKERS,
                jpeg_quality=None):
    dataset = FaceDataset(images, rows, targets, augmentation, seed, jpeg_quality)
    generator = torch.Generator().manual_seed(seed)
    sampler = None
    if balanced:
        labels = targets[rows]
        weights = 1.0 / np.bincount(labels)[labels]
        sampler = WeightedRandomSampler(torch.as_tensor(weights), len(rows), generator=generator)
    return DataLoader(dataset, batch_size=batch_size, sampler=sampler, num_workers=num_workers,
                      generator=generator, worker_init_fn=seed_worker, pin_memory=torch.cuda.is_available())


def part_rows(table, parts):
    return np.flatnonzero(table["part"].isin(parts).to_numpy())


def train_rows(table, fraction, seed):
    rows = part_rows(table, ["train"])
    if fraction >= 1:
        return rows
    subset, _ = train_test_split(rows, train_size=fraction, stratify=table["label"].to_numpy()[rows], random_state=seed)
    return np.sort(subset)


def threshold_at(real_scores):
    return float(np.percentile(real_scores, 99))


def metrics(target, scores, threshold):
    fpr, tpr, _ = roc_curve(target, scores)
    predicted = scores > threshold
    return {"tpr@fpr1": float(np.interp(0.01, fpr, tpr)),
            "tpr@fpr5": float(np.interp(0.05, fpr, tpr)),
            "auc": float(roc_auc_score(target, scores)),
            "fpr_thr": float(predicted[target == 0].mean()),
            "tpr_thr": float(predicted[target == 1].mean())}


def evaluate(table, rows, scores, out_dir, name):
    parts = table["part"].to_numpy()[rows]
    targets = table["label"].to_numpy()[rows]
    threshold = threshold_at(scores[(parts == "valid") & (targets == 0)])
    pd.DataFrame({"row": rows, "part": parts, "label": targets, "score": scores}).to_csv(
        out_dir / f"{name}_scores.csv.gz", index=False)
    return pd.DataFrame([{"model": name, "part": part, "threshold": threshold,
                          **metrics(targets[parts == part], scores[parts == part], threshold)}
                         for part in ["valid", "test"]])


def build_model():
    model = resnet()
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.layer4.parameters():
        parameter.requires_grad = True
    model.fc = torch.nn.Linear(512, 1)
    return model.to(device())


def predict(model, batches):
    model.eval()
    scores = []
    with torch.inference_mode():
        for batch, _ in batches:
            scores.append(torch.sigmoid(model(batch.to(device())).squeeze(1)).cpu().numpy())
    return np.concatenate(scores)


def score_images(weights_path, images, jpeg_quality=None, batch_size=64, num_workers=NUM_WORKERS):
    model = build_model()
    model.load_state_dict(torch.load(weights_path, map_location=device(), weights_only=True))
    rows = np.arange(len(images))
    return predict(model, make_loader(images, rows, np.zeros(len(images)), batch_size=batch_size,
                                      num_workers=num_workers, jpeg_quality=jpeg_quality))


def crop_faces(paths, out_dir, yunet_path):
    root = Path(__file__).resolve().parents[2]
    for path in (str(root), str(root / "service")):
        if path not in sys.path:
            sys.path.append(path)
    from app.services.face_crop import FaceCropper
    from app.services.inference import decode_image

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cropper = FaceCropper(Path(yunet_path))
    crops = []
    for index, path in enumerate(paths):
        image = np.asarray(decode_image(Path(path).read_bytes()).convert("RGB"))
        face = cropper.crop(image)
        if face is None:
            crops.append(None)
            continue
        crop_path = out_dir / f"{index}.png"
        cv2.imwrite(str(crop_path), cv2.cvtColor(face.image, cv2.COLOR_RGB2BGR))
        crops.append(crop_path)
    return crops


def crop_scores(weights_path, images, table, yunet_path, crop_dir, out_dir, name):
    rows = part_rows(table, ["valid", "test"])
    crops = crop_faces([images[row] for row in rows], crop_dir, yunet_path)
    found = np.array([crop is not None for crop in crops])
    scores = np.full(len(rows), np.nan)
    scores[found] = score_images(weights_path, [crop for crop in crops if crop is not None])
    frame = pd.DataFrame({"row": rows, "part": table["part"].to_numpy()[rows], "label": table["label"].to_numpy()[rows],
                          "score": scores, "face_found": found})
    frame.to_csv(Path(out_dir) / f"{name}_crop_scores.csv.gz", index=False)
    return frame


def train_epoch(model, batches, optimizer, criterion):
    # frozen blocks stay in eval so their BatchNorm statistics do not drift
    model.eval()
    model.layer4.train()
    model.fc.train()
    losses = []
    for batch, target in batches:
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(batch.to(device())).squeeze(1), target.to(device()))
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    return float(np.mean(losses))


def finetune(images, table, augmentation="flip", fraction=1.0, seed=42, out_dir="results/finetune",
             epochs=6, batch_size=64, num_workers=NUM_WORKERS):
    set_seed(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"ft_{augmentation}_{fraction}_{seed}"
    targets = table["label"].to_numpy()
    valid = part_rows(table, ["valid"])
    model = build_model()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4, weight_decay=1e-4)
    criterion = torch.nn.BCEWithLogitsLoss()
    loader_args = {"batch_size": batch_size, "num_workers": num_workers}
    train_batches = make_loader(images, train_rows(table, fraction, seed), targets, augmentation,
                                balanced=True, seed=seed, **loader_args)
    valid_batches = make_loader(images, valid, targets, **loader_args)
    best, best_state, logs = -1.0, None, []
    for epoch in range(1, epochs + 1):
        loss = train_epoch(model, train_batches, optimizer, criterion)
        scores = predict(model, valid_batches)
        result = metrics(targets[valid], scores, threshold_at(scores[targets[valid] == 0]))
        logs.append({"epoch": epoch, "train_loss": loss, **{f"valid_{k}": v for k, v in result.items()}})
        print(f"{name} epoch {epoch}/{epochs} loss={loss:.4f} valid tpr@fpr1={result['tpr@fpr1']:.4f} "
              f"auc={result['auc']:.4f}", flush=True)
        if result["tpr@fpr1"] > best:
            best = result["tpr@fpr1"]
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    model.load_state_dict(best_state)
    torch.save(best_state, out_dir / f"{name}.pt")
    pd.DataFrame(logs).to_csv(out_dir / f"{name}_log.csv", index=False)
    evaluation = part_rows(table, ["valid", "test"])
    scores = predict(model, make_loader(images, evaluation, targets, **loader_args))
    return evaluate(table, evaluation, scores, out_dir, name).assign(augmentation=augmentation, fraction=fraction, seed=seed)


def embeddings(images, rows, targets, batch_size=64, num_workers=NUM_WORKERS):
    model = resnet()
    model.fc = torch.nn.Identity()
    model.to(device()).eval()
    vectors = []
    with torch.inference_mode():
        for batch, _ in make_loader(images, rows, targets, batch_size=batch_size, num_workers=num_workers):
            vectors.append(model(batch.to(device())).cpu().numpy())
    return np.concatenate(vectors)


def linear_probe(images, table, fractions=(1.0,), seed=42, out_dir="results/finetune", batch_size=64, num_workers=NUM_WORKERS):
    set_seed(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = table["label"].to_numpy()
    train = part_rows(table, ["train"])
    evaluation = part_rows(table, ["valid", "test"])
    features = embeddings(images, np.concatenate([train, evaluation]), targets, batch_size, num_workers)
    results = []
    for fraction in fractions:
        fit = train_rows(table, fraction, seed)
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=seed))
        model.fit(features[np.searchsorted(train, fit)], targets[fit])
        scores = model.predict_proba(features[len(train):])[:, 1]
        name = f"probe_{fraction}_{seed}"
        results.append(evaluate(table, evaluation, scores, out_dir, name).assign(augmentation="none", fraction=fraction, seed=seed))
    return pd.concat(results, ignore_index=True)
