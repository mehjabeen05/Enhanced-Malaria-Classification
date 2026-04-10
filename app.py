import streamlit as st
import cv2
import numpy as np
import joblib
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB3
from tensorflow.keras.applications.efficientnet import preprocess_input

st.set_page_config(page_title="Malaria Detection", layout="centered")

@st.cache_resource
def load_models():
    base_model = EfficientNetB3(weights='imagenet', include_top=False, pooling='avg')
    svm_model = joblib.load('svm_rbf_model.pkl')
    scaler = joblib.load('scaler.pkl')
    return base_model, svm_model, scaler

base_model, svm_model, scaler = load_models()

def apply_bbhe(image):
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    merged_lab = cv2.merge([cl, a, b])
    enhanced_image = cv2.cvtColor(merged_lab, cv2.COLOR_LAB2RGB)
    return enhanced_image

def extract_single_feature(img_array, model):
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)
    feature_vector = model.predict(img_array, verbose=0).flatten()
    return feature_vector

st.title("Malaria Cell Image Classifier")

uploaded_file = st.file_uploader("Upload a Cell Image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    opencv_image = cv2.imdecode(file_bytes, 1)
    rgb_image = cv2.cvtColor(opencv_image, cv2.COLOR_BGR2RGB)

    enhanced_rgb_img = apply_bbhe(rgb_image)

    col1, col2 = st.columns(2)
    with col1:
        st.image(rgb_image, caption="Original Image", use_column_width=True)
    with col2:
        st.image(enhanced_rgb_img, caption="BBHE Enhanced", use_column_width=True)

    if st.button("Detect Malaria"):
        with st.spinner("Analyzing image..."):
            img_resized = cv2.resize(rgb_image, (224, 224))
            enhanced_resized = cv2.resize(enhanced_rgb_img, (224, 224))

            orig_feature = extract_single_feature(img_resized, base_model)
            enh_feature = extract_single_feature(enhanced_resized, base_model)

            fused_feature = np.concatenate((orig_feature, enh_feature))
            scaled_feature = scaler.transform([fused_feature])

            prediction = svm_model.predict(scaled_feature)[0]
            probability = svm_model.predict_proba(scaled_feature)[0]

            class_label = "Parasitized" if prediction == 1 else "Uninfected"
            confidence = probability[1] if prediction == 1 else probability[0]

            if prediction == 1:
                st.error(f"### Prediction: {class_label}")
            else:
                st.success(f"### Prediction: {class_label}")
                
            st.info(f"**Confidence:** {confidence * 100:.2f}%")