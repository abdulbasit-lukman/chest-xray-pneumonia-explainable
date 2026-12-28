"""MobileNetV2 transfer-learning model + Grad-CAM.

The ImageNet-pretrained MobileNetV2 backbone is frozen and used as a
feature extractor (1280-d pooled features); a logistic-regression head is
trained on top. MobileNetV2 (~3.5M parameters) keeps the whole pipeline
trainable on CPU, which is the point of this baseline: an honest,
reproducible starting point before reaching for fine-tuning. Grad-CAM is
computed on the final convolutional block against the exact trained head
(scaler folded into the head weights), so the saliency map reflects the
classifier that was evaluated, not a stand-in.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMG_SIZE = 224


def build_backbone() -> nn.Module:
    # One thread is markedly faster than the default on small shared-CPU
    # machines (thread contention dominates MobileNetV2's tiny kernels);
    # measured ~3.5x on the VM this was developed on.
    torch.set_num_threads(1)
    weights = models.MobileNet_V2_Weights.IMAGENET1K_V1
    net = models.mobilenet_v2(weights=weights)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def eval_transform():
    return transforms.Compose(
        [
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


@torch.no_grad()
def extract_features(net, images, batch_size=32, flip=False):
    """Pooled 1280-d features for a list of PIL images.

    ``flip=True`` extracts features of horizontally flipped copies, which is
    how flip augmentation is applied without storing augmented images.
    """
    tf = eval_transform()
    feats = []
    for i in range(0, len(images), batch_size):
        batch = []
        for img in images[i:i + batch_size]:
            im = img.convert("RGB")
            if flip:
                im = im.transpose(Image.FLIP_LEFT_RIGHT)
            batch.append(tf(im))
        x = torch.stack(batch)
        f = net.features(x)
        f = nn.functional.adaptive_avg_pool2d(f, 1).flatten(1)
        feats.append(f.numpy())
    return np.concatenate(feats)


def binary_head_to_two_logits(coef: np.ndarray, intercept: float):
    """Express a binary logistic head as two symmetric logits.

    scikit-learn's binary head gives p(pneumonia) = sigmoid(w.x + b). The
    pair logit_pneumonia = (w.x + b)/2, logit_normal = -(w.x + b)/2 has
    exactly the same softmax probabilities, and gives Grad-CAM a meaningful
    gradient for *both* classes (the normal-class CAM is the mirror of the
    pneumonia one, which is itself worth knowing when reading the maps).
    Returns (weight (2, d), bias (2,)) in [normal, pneumonia] order.
    """
    w = np.asarray(coef, dtype=np.float64).reshape(-1)
    weight = np.stack([-w / 2.0, w / 2.0])
    bias = np.array([-intercept / 2.0, intercept / 2.0])
    return weight, bias


class GradCAM:
    """Grad-CAM on MobileNetV2's last conv block for a linear 2-class head."""

    def __init__(self, net, head_weight: np.ndarray, head_bias: np.ndarray):
        """head_weight: (2, 1280) [normal, pneumonia], head_bias: (2,)."""
        self.net = net
        self.target_layer = net.features[-1]
        self.head = nn.Linear(head_weight.shape[1], head_weight.shape[0])
        with torch.no_grad():
            self.head.weight.copy_(
                torch.tensor(head_weight, dtype=torch.float32))
            self.head.bias.copy_(
                torch.tensor(head_bias, dtype=torch.float32))
        self.activations = None
        self.gradients = None
        self.target_layer.register_forward_hook(self._fwd)
        self.target_layer.register_full_backward_hook(self._bwd)

    def _fwd(self, module, inputs, output):
        self.activations = output

    def _bwd(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def __call__(self, image: Image.Image, class_idx: int | None = None):
        """Return (class probabilities, CAM upsampled to image size, class used).

        Probabilities are [p(normal), p(pneumonia)]. The CAM is for
        ``class_idx`` (default: the predicted class) and is normalised to
        [0, 1] for display; it shows relative focus within this image, not
        an absolute strength comparable across images.
        """
        img = image.convert("RGB")
        x = eval_transform()(img).unsqueeze(0)
        # Need gradients w.r.t. activations even though the backbone is frozen.
        for p in self.net.parameters():
            p.requires_grad_(True)
        self.net.zero_grad()
        feats = self.net.features(x)
        pooled = nn.functional.adaptive_avg_pool2d(feats, 1).flatten(1)
        logits = self.head(pooled)
        probs = torch.softmax(logits, dim=1)[0].detach().numpy()
        if class_idx is None:
            class_idx = int(np.argmax(probs))
        logits[0, class_idx].backward()
        for p in self.net.parameters():
            p.requires_grad_(False)

        acts = self.activations[0].detach()   # C x h x w
        grads = self.gradients[0].detach()    # C x h x w
        weights = grads.mean(dim=(1, 2))      # C
        cam = torch.relu((weights[:, None, None] * acts).sum(0)).numpy()
        if cam.max() > 0:
            cam = cam / cam.max()
        cam_img = Image.fromarray((cam * 255).astype(np.uint8)).resize(
            img.size, Image.BILINEAR
        )
        return probs, np.asarray(cam_img) / 255.0, class_idx


def cam_focus_summary(cam: np.ndarray) -> dict:
    """Plain-language description of where a CAM concentrates.

    Splits the image into a 3x3 grid and reports which cell holds the peak,
    how the saliency mass divides between left/centre/right and
    top/middle/bottom thirds, and whether the peak sits near the image
    border (a common shortcut cue: markers, collimation edges, text).
    This describes the map; it does not validate the reasoning behind it.
    """
    h, w = cam.shape
    peak_y, peak_x = np.unravel_index(np.argmax(cam), cam.shape)
    total = cam.sum() if cam.sum() > 0 else 1.0
    cols = [cam[:, :w // 3].sum(), cam[:, w // 3:2 * w // 3].sum(),
            cam[:, 2 * w // 3:].sum()]
    rows = [cam[:h // 3].sum(), cam[h // 3:2 * h // 3].sum(),
            cam[2 * h // 3:].sum()]
    col_names = ["left", "centre", "right"]
    row_names = ["upper", "middle", "lower"]
    peak_col = min(int(peak_x / max(w, 1) * 3), 2)
    peak_row = min(int(peak_y / max(h, 1) * 3), 2)
    border = (peak_x < 0.08 * w or peak_x > 0.92 * w
              or peak_y < 0.08 * h or peak_y > 0.92 * h)
    return {
        "peak_region": f"{row_names[peak_row]}-{col_names[peak_col]}",
        "peak_xy_fraction": [float(peak_x / max(w, 1)),
                             float(peak_y / max(h, 1))],
        "mass_left_centre_right": [float(c / total) for c in cols],
        "mass_upper_middle_lower": [float(r / total) for r in rows],
        "peak_near_border": bool(border),
    }
