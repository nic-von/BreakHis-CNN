import os
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn.functional as F

CLASS_NAMES = ["Benign", "Malignant"]

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class GradCAM:
    def __init__(self, model, target_layer, device):
        self.model = model
        self.target_layer = target_layer
        self.device = device

        self.activations = None
        self.gradients = None

        self.forward_hook = self.target_layer.register_forward_hook(
            self.save_activation
        )
        self.backward_hook = self.target_layer.register_full_backward_hook(
            self.save_gradient
        )

    def save_activation(self, module, input, output):
        self.activations = output.detach()

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, image_tensor, class_idx=None):
        self.model.eval()

        image_tensor = image_tensor.unsqueeze(0).to(self.device)

        output = self.model(image_tensor)

        if class_idx is None:
            class_idx = torch.argmax(output, dim=1).item()

        score = output[:, class_idx]

        self.model.zero_grad()
        score.backward()

        gradients = self.gradients
        activations = self.activations

        weights = gradients.mean(dim=(2, 3), keepdim=True)

        cam = (weights * activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)

        cam = F.interpolate(
            cam,
            size=image_tensor.shape[2:],
            mode="bilinear",
            align_corners=False
        )

        cam = cam.squeeze().cpu().numpy()

        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)

        pred_idx = torch.argmax(output, dim=1).item()
        probs = torch.softmax(output, dim=1)[0].detach().cpu().numpy()

        return cam, pred_idx, probs

    def remove_hooks(self):
        self.forward_hook.remove()
        self.backward_hook.remove()


def denormalize(tensor):
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)

    img = tensor.cpu() * std + mean
    img = img.clamp(0, 1)

    return img.permute(1, 2, 0).numpy()


def save_gradcam_examples(
    model,
    target_layer,
    test_dataset,
    model_name,
    save_path,
    n=2,
    device=None
):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    gradcam = GradCAM(model, target_layer, device)

    idxs = np.random.choice(
        len(test_dataset),
        size=min(n, len(test_dataset)),
        replace=False
    )

    fig, axes = plt.subplots(
        nrows=len(idxs),
        ncols=3,
        figsize=(12, 4 * len(idxs))
    )

    if len(idxs) == 1:
        axes = np.expand_dims(axes, axis=0)

    for row, idx in enumerate(idxs):
        image, label = test_dataset[idx]

        cam, pred_idx, probs = gradcam.generate(image)

        original_img = denormalize(image)
        true_idx = label.item()

        axes[row, 0].imshow(original_img)
        axes[row, 0].set_title(
            f"Original\nGT: {CLASS_NAMES[true_idx]}"
        )
        axes[row, 0].axis("off")

        axes[row, 1].imshow(cam, cmap="jet")
        axes[row, 1].set_title("Grad-CAM Heatmap")
        axes[row, 1].axis("off")

        axes[row, 2].imshow(original_img)
        axes[row, 2].imshow(cam, cmap="jet", alpha=0.45)
        axes[row, 2].set_title(
            f"{model_name}\n"
            f"Pred: {CLASS_NAMES[pred_idx]} "
            f"({probs[pred_idx] * 100:.1f}%)\n"
            f"GT: {CLASS_NAMES[true_idx]}"
        )
        axes[row, 2].axis("off")

    plt.suptitle(f"Grad-CAM Explainability - {model_name}", fontsize=14)
    plt.tight_layout()

    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()

    gradcam.remove_hooks()

    print(f"Αποθηκεύτηκε Grad-CAM για {model_name}: {os.path.abspath(save_path)}")