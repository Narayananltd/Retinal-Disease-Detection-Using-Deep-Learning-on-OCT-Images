
# ============================================================
# Retinal Disease Detection Using Deep Learning on OCT Images
# Manual Grad-CAM Implementation
# ============================================================

import numpy as np
import torch
import torch.nn.functional as F


def generate_gradcam(model, image_tensor, target_class=None):
    """
    Generate a Grad-CAM heatmap for an OCT image.

    Parameters
    ----------
    model : torch.nn.Module
        Trained ResNet18 model.

    image_tensor : torch.Tensor
        Preprocessed image tensor of shape [1, 3, 224, 224].

    target_class : int or None
        Class index to explain. If None, uses predicted class.

    Returns
    -------
    cam : numpy.ndarray
        Normalized heatmap with values between 0 and 1.

    predicted_class : int
        Predicted class index.
    """

    model.eval()

    target_layer = model.layer4[-1]

    activations = {}
    gradients = {}

    def forward_hook(module, inputs, output):
        activations["value"] = output

        output.register_hook(
            lambda gradient: gradients.update(
                {"value": gradient}
            )
        )

    hook_handle = target_layer.register_forward_hook(forward_hook)

    try:
        model.zero_grad(set_to_none=True)

        with torch.enable_grad():

            input_tensor = image_tensor.clone().detach()
            input_tensor.requires_grad_(True)

            outputs = model(input_tensor)

            predicted_class = outputs.argmax(dim=1).item()

            if target_class is None:
                target_class = predicted_class

            target_score = outputs[0, target_class]

            target_score.backward()

            activation = activations["value"]
            gradient = gradients["value"]

            weights = gradient.mean(
                dim=(2, 3),
                keepdim=True
            )

            cam = (weights * activation).sum(dim=1)

            cam = F.relu(cam)

            cam = F.interpolate(
                cam.unsqueeze(1),
                size=(224, 224),
                mode="bilinear",
                align_corners=False
            )

            cam = cam.squeeze().detach().cpu().numpy()

            cam_min = cam.min()
            cam_max = cam.max()

            if cam_max > cam_min:
                cam = (cam - cam_min) / (cam_max - cam_min)
            else:
                cam = np.zeros_like(cam)

    finally:
        hook_handle.remove()

    return cam, predicted_class


def create_gradcam_overlay(original_image, cam, alpha=0.4):
    """
    Blend a Grad-CAM heatmap with the original OCT image.

    Parameters
    ----------
    original_image : PIL.Image
        Original uploaded image.

    cam : numpy.ndarray
        Normalized Grad-CAM heatmap.

    alpha : float
        Heatmap blending strength.

    Returns
    -------
    PIL.Image
        RGB overlay image.
    """

    from PIL import Image

    original_image = original_image.convert("RGB")
    original_image = original_image.resize((224, 224))

    original_array = np.asarray(
        original_image,
        dtype=np.float32
    ) / 255.0

    cam = np.clip(cam, 0, 1)

    # Create a simple red-yellow heatmap.
    heatmap = np.zeros(
        (224, 224, 3),
        dtype=np.float32
    )

    heatmap[:, :, 0] = cam
    heatmap[:, :, 1] = cam * cam
    heatmap[:, :, 2] = 0.15 * (1 - cam)

    overlay = (
        (1 - alpha) * original_array
        + alpha * heatmap
    )

    overlay = np.clip(overlay, 0, 1)

    overlay = (overlay * 255).astype(np.uint8)

    return Image.fromarray(overlay)
