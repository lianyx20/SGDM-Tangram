"""Stage 1 EEG training. The paper-specific model and losses are external."""

import argparse
import csv
from datetime import datetime
from importlib import import_module
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader


def mat2upper(mat):
    i, j = torch.triu_indices(7, 7, offset=1, device=mat.device)
    return mat[..., i, j]


def upper2mat(upper):
    mat = upper.new_zeros(*upper.shape[:-1], 7, 7)
    i, j = torch.triu_indices(7, 7, offset=1, device=upper.device)
    mat[..., i, j] = mat[..., j, i] = upper
    return mat


def Bcode2order(cogcode):
    order = torch.tensor([0, 5, 4, 3, 2, 1], dtype=torch.float, device=cogcode.device)
    return order[cogcode.long()]


def get_symm_gmat(gmat_all):
    """Return [batch, 4, 21] for both independent swaps of equivalent pieces."""
    mat = upper2mat(gmat_all)
    permutations = (
        [0, 1, 2, 3, 4, 5, 6],
        [0, 1, 3, 2, 4, 5, 6],
        [0, 1, 2, 3, 4, 6, 5],
        [0, 1, 3, 2, 4, 6, 5],
    )
    return torch.stack([mat2upper(mat[:, p][:, :, p]) for p in permutations], dim=1)


def load_preview_decoder(device):
    from diffusers import AutoencoderKL
    from diffusers.image_processor import VaeImageProcessor

    vae = (
        AutoencoderKL.from_pretrained(
            "stabilityai/stable-diffusion-xl-base-1.0",
            subfolder="vae",
            torch_dtype=torch.float32,
            variant="fp16",
        )
        .to(device)
        .eval()
        .requires_grad_(False)
    )
    processor = VaeImageProcessor()

    @torch.no_grad()
    def decode(latents, directory, first):
        directory.mkdir(parents=True, exist_ok=True)
        decoded = vae.decode(latents).sample
        for index, image in enumerate(processor.postprocess(decoded, output_type="pil"), first):
            image.save(directory / f"reconstructed_image_{index}.png")

    return decode


def run_epoch(
    model, loader, device, components, optimizer=None, preview=None, alpha=2, beta=1, subject_id=1
):
    training = optimizer is not None
    model.train(training)
    totals = dict(loss=0.0, loss_latent=0.0, loss_reg=0.0, loss_penalty=0.0)
    count = 0
    for eeg, _, _, _, _, _, gmat, latent in loader:
        eeg = eeg[:, :, :250].to(device)
        ids = torch.full((len(eeg),), subject_id, device=device, dtype=torch.long)
        targets = Bcode2order(get_symm_gmat(gmat.to(device)))
        with torch.set_grad_enabled(training):
            if training:
                optimizer.zero_grad()
            prediction, structure = model(eeg, ids)
            if prediction.shape != latent.shape:
                raise ValueError(f"Latent shapes differ: {prediction.shape} and {latent.shape}")
            latent_loss = F.l1_loss(prediction, latent.to(device))
            reg = beta * components.symm_reg_loss(structure, targets).mean()
            penalty = alpha * components.structure_penalty(structure).mean()
            loss = latent_loss + reg + penalty
            if training:
                loss.backward()
                optimizer.step()
        if preview is not None:
            decoder, directory = preview
            decoder(prediction.detach(), directory, count)
        totals["loss"] += loss.item() * len(eeg)
        totals["loss_latent"] += latent_loss.item() * len(eeg)
        totals["loss_reg"] += reg.item() * len(eeg)
        totals["loss_penalty"] += penalty.item() * len(eeg)
        count += len(eeg)
    if not count:
        raise ValueError("Empty EEG dataset")
    return {key: value / count for key, value in totals.items()}


def train_subject(args, components, dataset_cls, subject, device, decoder, run_id):
    model = getattr(components, args.encoder_type)().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    split = {"subjects": [subject]} if args.insubject else {"exclude_subject": subject}
    train, test = [
        DataLoader(
            dataset_cls(args.data_path, train=training, **split),
            batch_size=args.batch_size,
            shuffle=training,
        )
        for training in (True, False)
    ]
    tag = subject if args.insubject else f"cross_exclude_{subject}"
    output = args.output_dir / args.encoder_type / tag / run_id
    output.mkdir(parents=True, exist_ok=False)
    with (output / f"{args.encoder_type}_{tag}.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        for epoch in range(args.epochs):
            metrics = run_epoch(
                model, train, device, components, optimizer, subject_id=args.subject_id
            )
            scheduler.step()
            # Generation uses the original zero-based preview directory numbers.
            preview = None
            if decoder and epoch % 25 == 0:
                preview = (decoder, output / f"epoch_{epoch}")
            validation = run_epoch(
                model, test, device, components, preview=preview, subject_id=args.subject_id
            )
            row = {"epoch": epoch + 1}
            row.update({f"train_{key}": value for key, value in metrics.items()})
            row.update({f"test_{key}": value for key, value in validation.items()})
            if epoch == 0:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            print(subject, row)
            if (epoch + 1) % 50 == 0 or epoch + 1 == args.epochs:
                torch.save(model.state_dict(), output / f"{epoch + 1}.pth")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_path", default="../myEEG/splitv3/whiten/Preprocessed_data_250Hz")
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/contrast"))
    parser.add_argument(
        "--components",
        required=True,
        help="Python module providing the encoder, symm_reg_loss and structure_penalty",
    )
    parser.add_argument("--encoder_type", default="ATM_CogMulti")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument(
        "--no-insubject", dest="insubject", action="store_false", help="Leave one subject out"
    )
    parser.add_argument(
        "--no-previews", dest="previews", action="store_false", help="Skip VAE decoding"
    )
    parser.add_argument("--gpu", default="cuda:0")
    parser.add_argument("--device", choices=["cpu", "gpu"], default="gpu")
    parser.add_argument("--subjects", nargs="+", default=[f"sub-{i:02d}" for i in range(1, 25)])
    parser.add_argument(
        "--subject-id",
        type=int,
        default=1,
        help="Model conditioning ID, independent of the dataset split",
    )
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1:
        parser.error("Epochs and batch size must be positive")
    try:
        components = import_module(args.components)
        from eegdatasets_leaveone_v3 import EEGDataset
    except ImportError as error:
        parser.error(f"{error}. See README for the required external modules.")
    for name in (args.encoder_type, "symm_reg_loss", "structure_penalty"):
        if not callable(getattr(components, name, None)):
            parser.error(f"{args.components} must provide {name}")
    use_cuda = args.device == "gpu" and torch.cuda.is_available()
    device = torch.device(args.gpu if use_cuda else "cpu")
    decoder = load_preview_decoder(device) if args.previews else None
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    for subject in args.subjects:
        train_subject(args, components, EEGDataset, subject, device, decoder, run_id)


if __name__ == "__main__":
    main()
