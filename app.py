import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

# 1. Page Configuration
st.set_page_config(
    page_title="Breast Cancer Detection AI",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
    <style>
    .stButton>button {
        width: 100%;
        background-color: #0d6efd;
        color: white;
        font-weight: bold;
        border-radius: 8px;
        height: 3em;
        border: none;
    }
    .stButton>button:hover {
        background-color: #0b5ed7;
        color: white;
    }
    </style>
""", unsafe_allow_html=True)

# 2. Sidebar Setup
with st.sidebar:
    st.header("Control Panel")
    st.write("---")
    st.markdown("### Model Information")
    st.info("**Architecture:** VGG16 (Fine-Tuned)\n\n**Dataset:** BUSI (Ultrasound)")
    st.write("---")
    st.markdown("### System Status")
    
    @st.cache_resource
    def load_my_model():
        return tf.keras.models.load_model('breast_cancer_model.keras')

    try:
        model = load_my_model()
        st.success("Model Status: Ready")
    except Exception as e:
        model = None
        st.error("Model Status: Not Found")

# 3. Main Dashboard Layout
st.title("Breast Ultrasound Diagnostic Dashboard")
st.caption("Computer-Aided Diagnosis System for Breast Cancer Identification")
st.write("---")

col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.subheader("1. Image Upload")
    uploaded_file = st.file_uploader("Select an ultrasound image...", type=["png", "jpg", "jpeg"])
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert('RGB')
        st.image(image, caption="Uploaded Image", use_container_width=True)

with col2:
    st.subheader("2. Diagnostic Analysis")
    
    if uploaded_file is None:
        st.info("Please upload an ultrasound image to initiate analysis.")
    elif model is None:
        st.warning("Model file 'breast_cancer_model.keras' not found. Please ensure training is completed.")
    else:
        if st.button("Analyze Image"):
            with st.spinner("Analyzing medical features..."):
                # ==========================================================
                # Preprocessing MUST match exactly what was used in training
                # (project.py / train.py used: resize to 224x224 then
                # divide by 255.0). Using a different preprocessing method
                # here (like vgg16's built-in preprocess_input) would feed
                # the model data in a format it never learned, and hurt
                # accuracy badly even though the model itself is accurate.
                # ==========================================================
                size = (224, 224)
                image_resized = ImageOps.fit(image, size, Image.Resampling.LANCZOS)
                img_array = np.asarray(image_resized, dtype=np.float32)
                img_normalized = img_array / 255.0

                img_reshape = np.expand_dims(img_normalized, axis=0)
                
                # Prediction
                # NOTE: The model's last layer already has activation='softmax',
                # so model.predict() already returns normalized probabilities
                # that sum to 1. Applying tf.nn.softmax() again on top of that
                # would distort the confidence scores. We use the raw output
                # directly instead.
                probabilities = model.predict(img_reshape)[0]
                
                class_names = ['Benign', 'Malignant', 'Normal']
                result_idx = np.argmax(probabilities)
                confidence = probabilities[result_idx] * 100

                st.write("---")
                
                # Display Results
                st.markdown("### Primary Diagnosis")
                if result_idx == 0:
                    st.warning(f"## {class_names[result_idx]}")
                elif result_idx == 1:
                    st.error(f"## {class_names[result_idx]}")
                else:
                    st.success(f"## {class_names[result_idx]}")

                # Metrics Row
                m1, m2 = st.columns(2)
                m1.metric("Classification", class_names[result_idx])
                m2.metric("Confidence Score", f"{confidence:.2f}%")

                st.write("---")
                st.markdown("### Class Probability Distribution")
                
                # Chart
                df_prob = pd.DataFrame({
                    'Category': class_names,
                    'Probability (%)': probabilities * 100
                }).set_index('Category')
                
                st.bar_chart(df_prob)
