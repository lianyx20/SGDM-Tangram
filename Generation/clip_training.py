"""Shared CLIP fine-tuning for the two target feature sets."""

import argparse
import csv
import json
import random
from pathlib import Path

import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


def column(path, name):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return [row[name] for row in csv.DictReader(stream)]


def training_pairs(keys, eeg_keys, image_dir, target_dir, annotations=None, matches=None):
    """Keep the original zero-based annotation slots within groups of five."""
    pairs = []
    for i, key in enumerate(keys):
        slot = i % 5
        if matches is None:
            slots = (1, 2, 4) if key in eeg_keys else (1, 2, 3)
            if slot not in slots:
                continue
            target = f"{target_dir}/{key}_{slot}.png"
        else:
            if key in eeg_keys and slot == 4:
                continue
            target = matches[annotations[i]]
        pairs.append((image_dir / f"{key}.png", target))
    return pairs


def load_pairs(args):
    from eegdatasets_tang_clip2 import EEGDataset

    eeg = [
        EEGDataset(
            str(args.data_path),
            subjects=[args.subject],
            train=train,
            multilabel=False,
            textmode="picture",
            featpth=f"dataset_features/{args.subject}-filteranno",
        )
        for train in (False, True)
    ]
    keys = column(args.root / "filter_anno.csv", "key")
    images = [path for split in eeg for path in split.img]
    eeg_keys = {Path(path).stem for path in images}
    image_dir = args.root / "KILOGRAM/expdataset/whole"
    if args.variant == "things":
        full = column(args.root / "full_forcontext.csv", "anno_whole")
        with args.matches.open(encoding="utf-8") as stream:
            targets = json.load(stream)["tang2img"]
        if len(full) != len(targets):
            raise ValueError("Expected one THINGS match list per full annotation")
        matches = {}
        for text, options in zip(full, targets):
            matches.setdefault(text, options[0])
        annotations = column(args.root / "filter_anno.csv", "anno_whole")
        train = training_pairs(keys, eeg_keys, image_dir, None, annotations, matches)
        prefix = "This picture is "
        references = []
        for split in eeg:
            if len(split.img) != len(split.text):
                raise ValueError("EEG image and annotation counts differ")
            for text in split.text:
                annotation = text[len(prefix) :] if text.startswith(prefix) else text
                references.append(matches[annotation])
    else:
        train = training_pairs(keys, eeg_keys, image_dir, args.target_dir)
        references = [f"{args.target_dir}/{Path(path).stem}_3.png" for path in images]
    if len(images) != len(references):
        raise ValueError("EEG image and reference counts differ")
    # As in the original evaluation, keep the last target for repeated images.
    return train, list(dict(zip(images, references)).items())


class TangramDataset(Dataset):
    def __init__(self, pairs, transform, features):
        self.pairs = pairs
        self.transform = transform
        self.features = features

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        path, target = self.pairs[index]
        with Image.open(path) as image:
            return self.transform(image.convert("RGB")), self.features[target]


def load_features(path):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if len(data["files"]) != len(data["clipfeat"]):
        raise ValueError(f"Feature count mismatch in {path}")
    features = {}
    for name, vector in zip(data["files"], data["clipfeat"]):
        features.setdefault(name, vector)
    return features


def losses(model, images, targets):
    encoded = model.encode_image(images)
    logits = (encoded @ targets.T) * model.logit_scale.exp()
    labels = torch.arange(len(images), device=images.device)
    contrastive = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
    similarity = F.cosine_similarity(encoded, targets, dim=-1)
    mse = F.mse_loss(similarity, torch.ones_like(similarity))
    return encoded, contrastive, mse, similarity


@torch.no_grad()
def evaluate(model, loader, device, seed):
    model.eval()
    rng = random.Random(seed)
    totals = dict(loss_cons=0.0, loss_mse=0.0, simi=0.0)
    hits = [0, 0]
    queries = samples = 0
    for images, targets in loader:
        targets = targets.to(device)
        encoded, ce, mse, similarity = losses(model, images.to(device), targets)
        n = len(images)
        totals["loss_cons"] += ce.item() * n
        totals["loss_mse"] += mse.item() * n
        totals["simi"] += similarity.sum().item()
        samples += n
        # Keep ten-way recall comparable. Smaller tails only contribute to losses.
        if n >= 10:
            scores = F.normalize(encoded) @ F.normalize(targets).T
            for _ in range(10):
                ids = rng.sample(range(n), 10)
                top = scores[ids][:, ids].topk(2).indices
                matched = top == torch.arange(10, device=device)[:, None]
                hits[0] += matched[:, 0].sum().item()
                hits[1] += matched.sum().item()
                queries += 10
    if not samples:
        raise ValueError("Empty evaluation dataset")
    means = {name: value / samples for name, value in totals.items()}
    means["loss"] = means["loss_cons"]
    means["loss_comb"] = means["loss_cons"] + 10 * means["loss_mse"]
    for k, count in enumerate(hits, 1):
        means[f"recall{k}"] = count / queries if queries else None
    return means


def main(variant):
    things = variant == "things"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("../myEEG"))
    parser.add_argument("--data_path", type=Path)
    parser.add_argument("--subject", default="sub-01")
    parser.add_argument(
        "--features",
        type=Path,
        default=Path("variables")
        / ("things_imgfeat.pt" if things else "controlsd_imgfeat_ind5.pt"),
    )
    if things:
        parser.add_argument(
            "--matches", type=Path, default=Path("variables/tangram_things_match_full.json")
        )
    else:
        parser.add_argument("--target-dir", default="generated_imgs/anno2img_control/prompt_no")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--epochs", type=int, default=40 if things else 20)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    args.variant = variant
    args.data_path = args.data_path or args.root / "whiten/Preprocessed_data_250Hz"
    output = args.output_dir or Path("fintune_ckpts/CLIP") / f"{args.subject}-{variant}"

    import open_clip
    from torchvision import transforms

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    train, eeg = load_pairs(args)
    features = load_features(args.features)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    missing = {key for pairs in (train, eeg) for _, key in pairs if key not in features}
    if missing:
        raise ValueError(f"{len(missing)} missing target features, e.g. {min(missing)}")
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-H-14", pretrained="laion2b_s32b_b79k", precision="fp32", device=device
    )
    augment = transforms.Compose([transforms.RandomHorizontalFlip(), preprocess])
    loader = DataLoader(TangramDataset(train, augment, features), batch_size=32, shuffle=True)
    evaluation = {"train": list(dict(train).items()), "eeg_combined": eeg}
    model.requires_grad_(False)
    for block in model.visual.transformer.resblocks[-3:]:
        block.requires_grad_(True)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-4)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "eval.csv").open("w", newline="", encoding="utf-8") as stream:
        for epoch in range(1, args.epochs + 1):
            model.train()
            for images, targets in tqdm(loader, desc=f"Epoch {epoch}"):
                optimizer.zero_grad()
                _, ce, mse, _ = losses(model, images.to(device), targets.to(device))
                (ce + 500 * mse).backward()
                optimizer.step()
            if epoch % (21 if things else 10) == 0:
                torch.save(model.state_dict(), output / f"clip_tangram_finetuned_{epoch}.pth")
            row = {"epoch": epoch}
            for name, pairs in evaluation.items():
                dataset = TangramDataset(pairs, preprocess, features)
                batches = DataLoader(
                    dataset,
                    batch_size=32,
                    shuffle=True,
                    generator=torch.Generator().manual_seed(args.seed),
                )
                metrics = evaluate(model, batches, device, args.seed)
                row.update({f"{name}_{key}": value for key, value in metrics.items()})
            if epoch == 1:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            print(row)
    torch.save(model.state_dict(), output / "clip_tangram_finetuned.pth")
    torch.save(optimizer.state_dict(), output / "opti_tangram_finetuned.pth")
