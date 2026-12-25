from pathlib import Path
import json

import streamlit as st
import tensorflow as tf
from PIL import Image

from src.predict import predict_image

st.set_page_config(page_title="Smart Plant Health", page_icon="🌿")
st.title("🌿 Smart Plant Growth Monitoring & Disease Detection")
st.write("Upload a clear leaf image to classify its visible condition.")

MODEL_PATH = Path("artifacts/plant_disease_model.keras")
CLASSES_PATH = Path("artifacts/class_names.json")


@st.cache_resource
def load_model_and_classes():
    model = tf.keras.models.load_model(MODEL_PATH)
    classes = json.loads(CLASSES_PATH.read_text(encoding="utf-8"))
    return model, classes


if not MODEL_PATH.is_file() or not CLASSES_PATH.is_file():
    st.warning(
        "No trained model found yet. Prepare the dataset and run the training "
        "command in README.md before using predictions."
    )
    st.stop()

uploaded = st.file_uploader("Choose a leaf image", type=["jpg", "jpeg", "png"])
if uploaded is not None:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Uploaded leaf image", use_container_width=True)

    if st.button("Analyze leaf", type="primary"):
        with st.spinner("Analyzing image..."):
            model, class_names = load_model_and_classes()
            result = predict_image(image, model, class_names)

        st.subheader("Predicted class")
        st.success(result["class_name"])
        st.metric("Model confidence", f"{result['confidence'] * 100:.1f}%")
        st.caption("Confidence is a model score, not a guarantee of correctness.")
        st.subheader("Scores by class")
        st.bar_chart(result["probabilities"])
        st.info(
            "Use this prototype as a screening aid only. Confirm important crop "
            "health decisions with a qualified agricultural expert."
        )
