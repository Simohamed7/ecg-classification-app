import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import io

# ---------------------- PARAMÈTRES ----------------------
MODEL_PATH = "best_model_single.h5"  # Ton modèle sauvegardé
IMG_HEIGHT, IMG_WIDTH = 224, 224
CLASS_NAMES = ['F3', 'N0', 'Q4', 'S1', 'V2']  # Remplace avec tes vraies classes

# ---------------------- CHARGER LE MODÈLE ----------------------
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(MODEL_PATH)
    return model

model = load_model()

# ---------------------- FONCTIONS ----------------------
def preprocess_image(image: Image.Image):
    image = image.resize((IMG_WIDTH, IMG_HEIGHT))
    img_array = tf.keras.utils.img_to_array(image)
    img_array = np.expand_dims(img_array, axis=0)  # shape (1,224,224,3)
    img_array = img_array / 255.0
    return img_array

def predict(image: Image.Image):
    processed = preprocess_image(image)
    predictions = model.predict(processed)
    predicted_class = CLASS_NAMES[np.argmax(predictions)]
    confidence = np.max(predictions) * 100
    return predicted_class, confidence, predictions[0]

# ---------------------- UI STREAMLIT ----------------------
st.set_page_config(page_title="Classification ECG", layout="centered")
st.title("🫀 Classification ECG avec MobileNetV2")

uploaded_file = st.file_uploader("📤 Importer une image ECG", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Lire l'image
    image = Image.open(io.BytesIO(uploaded_file.read())).convert("RGB")
    st.image(image, caption="Image importée", use_container_width=True)

    # Prédiction
    predicted_class, confidence, all_probs = predict(image)

    st.markdown(f"### ✅ Classe prédite : **{predicted_class}**")
    st.markdown(f"Confiance : **{confidence:.2f}%**")

    # Affichage des probabilités
    st.subheader("📊 Probabilités par classe")
    for i, class_name in enumerate(CLASS_NAMES):
        st.write(f"{class_name} : {all_probs[i]*100:.2f}%")
