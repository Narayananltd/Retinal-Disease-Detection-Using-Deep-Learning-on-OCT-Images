
# ============================================================
# Retinal Disease Detection Using Deep Learning on OCT Images
# Streamlit Dashboard
# ============================================================
import io
import sys
from pathlib import Path

import streamlit as st
import matplotlib.pyplot as plt

from PIL import Image

# ------------------------------------------------------------
# Project path configuration
# ------------------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.model import load_model, CLASS_NAMES
from src.predict import predict_image
from src.gradcam import generate_gradcam, create_gradcam_overlay


# ------------------------------------------------------------
# Streamlit page configuration
# ------------------------------------------------------------

st.set_page_config(
    page_title="Retinal Disease Detection | OCT AI",
    page_icon="👁️",
    layout="wide"
)


# ------------------------------------------------------------
# Custom styling
# ------------------------------------------------------------

st.markdown(
    """
    <style>
    .main {
        background-color: #f8fafc;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    .main-title {
        font-size: 2.3rem;
        font-weight: 700;
        color: #153448;
    }

    .sub-title {
        color: #64748b;
        font-size: 1.05rem;
    }

    .prediction-box {
        background-color: #e8f4f8;
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #c5e1eb;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ------------------------------------------------------------
# Header
# ------------------------------------------------------------

st.markdown(
    '<div class="main-title">👁️ Retinal Disease Detection</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-title">'
    'Deep Learning-based Classification of Retinal OCT Images'
    '</div>',
    unsafe_allow_html=True
)

st.divider()

st.markdown(
    """
    This application uses a fine-tuned ResNet18 deep learning model
    to classify retinal Optical Coherence Tomography (OCT) images
    into four categories.
    """
)


# ------------------------------------------------------------
# Class information
# ------------------------------------------------------------

with st.expander("About the four retinal image classes"):

    st.markdown("""
    - **CNV** — Choroidal Neovascularization
    - **DME** — Diabetic Macular Edema
    - **DRUSEN** — Drusen-associated retinal findings
    - **NORMAL** — OCT image categorized as normal in the dataset
    """)


# ------------------------------------------------------------
# Load trained model
# ------------------------------------------------------------

@st.cache_resource
def get_model():

    return load_model()


# ------------------------------------------------------------
# Image upload
# ------------------------------------------------------------

st.subheader("Upload an OCT Image")

uploaded_file = st.file_uploader(
    "Choose a retinal OCT image",
    type=["jpg", "jpeg", "png", "bmp", "tiff"],
    help="Upload a retinal OCT image for model prediction."
)


# ------------------------------------------------------------
# Prediction and visualization
# ------------------------------------------------------------

if uploaded_file is not None:

    try:

        original_image = Image.open(uploaded_file)

        original_image.load()

        original_image = original_image.convert("RGB")

        st.subheader("Uploaded Image")

        col1, col2 = st.columns([1, 1])

        with col1:

           st.image(
              original_image,
              caption="Uploaded OCT Image",
              width=350
           )

        with col2:

            st.markdown("### Image Information")

            st.write("Image dimensions:", original_image.size)

            st.write("Image mode:", original_image.mode)

            st.write("File name:", uploaded_file.name)

        st.divider()

        # ----------------------------------------------------
        # Predict
        # ----------------------------------------------------

        with st.spinner("Analyzing OCT image..."):

            model = get_model()

            predicted_class, confidence, probabilities = (
                predict_image(original_image, model)
            )

        # ----------------------------------------------------
        # Prediction result
        # ----------------------------------------------------

        st.subheader("Prediction Result")

        result_col1, result_col2 = st.columns([1, 2])

        with result_col1:

             st.markdown(
                f"""
                <div class="prediction-box">
                    <h3>{predicted_class}</h3>
                    <h4>Confidence: {confidence:.2%}</h4>
                </div>
                """,
                unsafe_allow_html=True
             )

        with result_col2:

            st.write("Prediction Confidence")

            st.progress(float(confidence))

        st.divider()

        # ----------------------------------------------------
        # Probability visualization
        # ----------------------------------------------------

        st.subheader("Class Probability Distribution")

        probability_values = [
            probabilities[class_name]
            for class_name in CLASS_NAMES
        ]

        fig, ax = plt.subplots(figsize=(6, 3))

        ax.bar(
            CLASS_NAMES,
            probability_values
        )

        ax.set_ylabel("Probability")
        ax.set_xlabel("Retinal Class")
        ax.set_ylim(0, 1)

        ax.set_title("Model Prediction Probabilities")

        ax.grid(
            axis="y",
            linestyle="--",
            alpha=0.3
        )

        plt.tight_layout()

        chart_col1, chart_col2, chart_col3 = st.columns([1, 3, 1])

        with chart_col2:

            st.pyplot(fig, use_container_width=True)

        plt.close(fig)

        # ----------------------------------------------------
        # Probability table
        # ----------------------------------------------------

        st.subheader("Prediction Probabilities")

        prob_col1, prob_col2 = st.columns([1, 2])

        with prob_col2:

            for class_name in CLASS_NAMES:

                probability = probabilities[class_name]

                st.write(
                    f"**{class_name}:** {probability:.2%}"
                )

                st.progress(float(probability))

        st.divider()

        # ----------------------------------------------------
        # Grad-CAM explainability
        # ----------------------------------------------------

        st.subheader("Model Explainability — Grad-CAM")

        st.write(
            "The heatmap highlights image regions that influenced "
            "the model's prediction. It is an explanation of the "
            "model's behavior, not a clinical finding."
        )

        with st.spinner("Generating Grad-CAM visualization..."):

            from src.predict import preprocess_image

            image_tensor = preprocess_image(original_image)

            cam, gradcam_predicted_class = generate_gradcam(
                model,
                image_tensor
            )

            gradcam_overlay = create_gradcam_overlay(
                original_image,
                cam
            )

            
            gradcam_col1, gradcam_col2, gradcam_col3 = st.columns(
                [1, 2, 1]
            )

            with gradcam_col2:

                image_col1, image_col2 = st.columns(2)

                with image_col1:

                    st.image(
                        original_image.resize((224, 224)),
                        caption="Original OCT Image",
                        use_container_width=True
                    )

                with image_col2:

                    st.image(
                        gradcam_overlay,
                        caption="Grad-CAM Heatmap Overlay",
                        use_container_width=True
                    )

        

        # ----------------------------------------------------
        # Download Grad-CAM
        # ----------------------------------------------------

        gradcam_buffer = io.BytesIO()

        gradcam_overlay.save(
            gradcam_buffer,
            format="PNG"
        )

        st.download_button(
            label="Download Grad-CAM Image",
            data=gradcam_buffer.getvalue(),
            file_name="gradcam_overlay.png",
            mime="image/png"
        )

    except Exception as error:

        st.error(
            "Unable to process this image. Please upload a valid "
            "retinal OCT image."
        )

        st.exception(error)


# ------------------------------------------------------------
# Medical disclaimer
# ------------------------------------------------------------

st.divider()

st.warning(
    """
    **Medical Disclaimer**

    This application is an educational and research prototype.
    It is not a medical device and is not intended to diagnose,
    treat, cure, or prevent any disease.

    Predictions may be incorrect. Model confidence does not
    represent clinical certainty. Always consult a qualified
    ophthalmologist or healthcare professional for medical
    evaluation and diagnosis.
    """
)


# ------------------------------------------------------------
# Footer
# ------------------------------------------------------------

st.caption(
    "Retinal Disease Detection Using Deep Learning on OCT Images | "
    "Educational Deep Learning Project"
)
