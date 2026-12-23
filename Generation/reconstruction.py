"""Control images and paired reconstruction metrics used by the notebooks."""

import cv2
import numpy as np
import torch
from PIL import Image


def control_mask(path, mode="shadow"):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Cannot read image: {path}")
    blurred = cv2.GaussianBlur(cv2.equalizeHist(image), (5, 5), 0)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = np.ones((3, 3), np.uint8)
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=2)
    shadow = cv2.dilate(opened, kernel, iterations=3)
    if mode == "shadow":
        return shadow
    if mode == "edge":
        mean = shadow.mean()
        return cv2.Canny(shadow, int(0.67 * mean), int(min(255, 1.33 * mean)))
    if mode == "skeleton":
        from skimage.morphology import skeletonize

        return skeletonize(shadow > 0).astype(np.uint8) * 255
    raise ValueError(f"Unknown control mode: {mode}")


def mask_scores(original, reconstruction, max_shift=10):
    reference = control_mask(original)
    h, w = reference.shape
    candidate = cv2.resize(control_mask(reconstruction), (w, h), interpolation=cv2.INTER_NEAREST)

    def iou(mask):
        union = np.logical_or(reference, mask).sum()
        return np.logical_and(reference, mask).sum() / union if union else 0.0

    direct = best = iou(candidate)
    shifts = range(-max_shift, max_shift + 1)
    for dx in shifts:
        for dy in shifts:
            transform = np.float32([[1, 0, dx], [0, 1, dy]])
            best = max(best, iou(cv2.warpAffine(candidate, transform, (w, h))))
    return direct, best


def read_images(paths):
    from torchvision.transforms import Resize, ToTensor

    resize = Resize((256, 256))
    to_tensor = ToTensor()
    tensors = []
    for path in paths:
        with Image.open(path) as image:
            tensors.append(to_tensor(resize(image.convert("RGB"))))
    return torch.stack(tensors)


def ssim_scores(originals, reconstructions):
    from skimage.color import rgb2gray
    from skimage.metrics import structural_similarity

    if originals.shape != reconstructions.shape:
        raise ValueError("Expected one reconstruction of matching size per original")
    reference = rgb2gray(originals.permute(0, 2, 3, 1).numpy())
    candidate = rgb2gray(reconstructions.permute(0, 2, 3, 1).numpy())
    return [
        structural_similarity(
            a, b, gaussian_weights=True, sigma=1.5, use_sample_covariance=False, data_range=1.0
        )
        for a, b in zip(reference, candidate)
    ]


def two_way_identification(real, predicted):
    """Fraction of mismatched originals beaten by the correct one, per prediction."""
    n = len(real)
    if n < 2 or real.shape != predicted.shape:
        raise ValueError("Identification requires at least two aligned feature pairs")
    correlations = np.corrcoef(real, predicted)[:n, n:]
    if not np.isfinite(correlations).all():
        raise ValueError("Undefined correlation. Check for constant or invalid features.")
    return (correlations < correlations.diagonal()).sum(axis=0) / (n - 1)


@torch.no_grad()
def features(images, model, transform, device, layer=None):
    batches = []
    for batch in images.split(8):
        output = model(transform(batch.to(device)))
        if layer is not None:
            output = output[layer]
        batches.append(output.flatten(1).float().cpu().numpy())
    return np.concatenate(batches)


def feature_scores(originals, reconstructions, device, swav=None):
    """Load pretrained networks only if the caller requests feature metrics."""
    import clip
    from scipy.spatial.distance import correlation
    from torchvision import models, transforms
    from torchvision.models.feature_extraction import create_feature_extractor

    def paired(model, size, layer=None, clip_input=False):
        mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
        if clip_input:
            mean = [0.48145466, 0.4578275, 0.40821073]
            std = [0.26862954, 0.26130258, 0.27577711]
        transform = transforms.Compose([transforms.Resize(size), transforms.Normalize(mean, std)])
        return [
            features(batch, model, transform, device, layer)
            for batch in (originals, reconstructions)
        ]

    result = {}
    alex = (
        create_feature_extractor(
            models.alexnet(weights=models.AlexNet_Weights.IMAGENET1K_V1),
            return_nodes=["features.4", "features.11"],
        )
        .to(device)
        .eval()
    )
    for key, layer in (("alexnet2", "features.4"), ("alexnet5", "features.11")):
        result[key] = two_way_identification(*paired(alex, 256, layer))
    del alex
    inception = (
        create_feature_extractor(
            models.inception_v3(weights=models.Inception_V3_Weights.DEFAULT).eval(),
            return_nodes=["avgpool"],
        )
        .to(device)
        .eval()
    )
    result["inception"] = two_way_identification(*paired(inception, 342, "avgpool"))
    del inception
    encoder, _ = clip.load("ViT-L/14", device=device)
    result["clip"] = two_way_identification(*paired(encoder.encode_image, 224, clip_input=True))
    del encoder
    if swav is not None:
        extractor = create_feature_extractor(swav, return_nodes=["avgpool"]).to(device).eval()
        real, predicted = paired(extractor, 224, "avgpool")
        result["swav"] = [correlation(a, b) for a, b in zip(real, predicted)]
    return result
