import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image
import os

# Configuration
IMG_SIZE = (224, 224)

@st.cache_resource
def load_classification_model(model_path):
    if not os.path.exists(model_path):
        return None
    print(f"Loading model from {model_path}...")
    model = tf.keras.models.load_model(model_path)
    return model

def preprocess_image(uploaded_file):
    img = Image.open(uploaded_file)
    img = img.convert('RGB')
    img = img.resize(IMG_SIZE)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array /= 255.0  # Normalize
    return img, img_array

def main():
    st.title("Aerial Object Classification: Bird vs Drone")
    st.write("Upload an aerial image to classify it.")
    
    # Model Selection
    model_choice = st.sidebar.selectbox("Choose Model", ["Custom CNN", "Transfer Learning (MobileNetV2)"])
    if model_choice == "Custom CNN":
        model_path = "models/final_custom_model.keras"
    else:
        model_path = "models/final_transfer_model.keras"
        
    model = load_classification_model(model_path)
    
    if model is None:
        st.sidebar.warning(f"Model file not found at {model_path}. Please train the model first.")
    else:
        st.sidebar.success(f"Loaded {model_choice}")

    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        # Display Image
        original_img, processed_img = preprocess_image(uploaded_file)
        st.image(original_img, caption="Uploaded Image", use_column_width=True)
        
        if model is not None:
            # Predict
            if st.button("Classify"):
                with st.spinner("Classifying..."):
                    prediction = model.predict(processed_img)
                    # Prediction is probability of class 1 (Drone usually, check mapping)
                    # In prepare_data: 0: "bird", 1: "drone"
                    # flow_from_directory sorts alphabetically: bird, drone. So bird=0, drone=1.
                    
                    score = prediction[0][0]
                    if score > 0.5:
                        label = "Drone"
                        confidence = score
                    else:
                        label = "Bird"
                        confidence = 1 - score
                    
                    st.success(f"Prediction: **{label}**")
                    st.write(f"Confidence: {confidence*100:.2f}%")
                    st.progress(int(confidence * 100))

if __name__ == "__main__":
    main()
