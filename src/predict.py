
# ============================================================
# Retinal Disease Detection Using Deep Learning on OCT Images
# Image Preprocessing and Prediction
# ============================================================

import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image

from src.model import CLASS_NAMES, DEVICE


# ------------------------------------------------------------
# Image preprocessing
# ------------------------------------------------------------

IMAGE_TRANSFORMS = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ------------------------------------------------------------
# Preprocess uploaded image
# ------------------------------------------------------------

def preprocess_image(image):
    """
    Convert an input image into a normalized model tensor.
    """

    if not isinstance(image, Image.Image):
        raise TypeError("Input must be a valid PIL image.")

    image = image.convert("RGB")

    tensor = IMAGE_TRANSFORMS(image)

    tensor = tensor.unsqueeze(0)

    return tensor


# ------------------------------------------------------------
# Perform prediction
# ------------------------------------------------------------

def predict_image(image, model):
    """
    Predict retinal disease class and class probabilities.
    """

    tensor = preprocess_image(image)

    tensor = tensor.to(DEVICE)

    model.eval()

    with torch.no_grad():

        outputs = model(tensor)

        probabilities = F.softmax(outputs, dim=1)

        predicted_index = torch.argmax(
            probabilities,
            dim=1
        ).item()

    predicted_class = CLASS_NAMES[predicted_index]

    probability_values = probabilities[0].cpu().numpy()

    probability_dict = {
        class_name: float(probability_values[index])
        for index, class_name in enumerate(CLASS_NAMES)
    }

    confidence = probability_dict[predicted_class]

    return predicted_class, confidence, probability_dict
