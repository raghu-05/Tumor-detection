import os
import json
import numpy as np
from PIL import Image
import tensorflow as tf
import streamlit as st
from dotenv import load_dotenv
import google.generativeai as genai

# Load environment variables
load_dotenv()

# Configure Google Generative AI API
genai.configure(api_key=os.getenv("GENAI_API_KEY"))

# Function to load Gemini Pro and get response
model = genai.GenerativeModel("gemini-pro")
chat = model.start_chat(history=[])

# Function to get structured Gemini LLM responses
def get_gemini_response(question):
    response_text = ""
    response = chat.send_message(question, stream=True)
    for chunk in response:
        response_text += chunk.text
    return response_text

# Streamlit App Configuration
st.set_page_config(page_title="Medical Tumor Detection & Health Assistant", layout="wide")
st.markdown("# 🧠 Medical Tumor Detection System")

st.markdown("### Upload MRI images to detect brain, kidney, liver, or skin tumors.")

option = st.selectbox(
    "Choose a detection type:",
    ["Select", "🧠 Brain Tumor", "💧 Kidney Tumor", "🍏 Liver Tumor", "🌟 Skin Tumor"],
)

if option != "Select":
    working_dir = os.path.dirname(os.path.abspath(__file__))
    model_map = {
        "🧠 Brain Tumor": ("brain_tumor_detection_model.h5", "class_indices1.json"),
        "💧 Kidney Tumor": ("kidney_tumor_detection_model.h5", "class_indices2.json"),
        "🍏 Liver Tumor": ("liver_tumor_detection_model.h5", "class_indices3.json"),
        "🌟 Skin Tumor": ("skin_tumor_detection_model.h5", "class_indices4.json"),
    }

    model_file, class_file = model_map[option]
    model_path = os.path.join(working_dir, "trained_model", model_file)
    class_indices_path = os.path.join(working_dir, class_file)

    # Load model and class indices
    try:
        model = tf.keras.models.load_model(model_path)
        class_indices = json.load(open(class_indices_path))
    except Exception as e:
        st.error(f"Error loading model or class indices: {e}")
        st.stop()

    st.write(f"### {option} Detection")
    uploaded_image = st.file_uploader("Upload an image (JPG/PNG)...", type=["jpg", "jpeg", "png"])

    def preprocess_image(uploaded_img):
        img = Image.open(uploaded_img).convert("RGB").resize((150, 150))
        img_array = np.array(img).reshape(1, 150, 150, 3) / 255.0  # Normalize
        return img_array

    if uploaded_image:
        st.image(uploaded_image, caption="Uploaded Image", width=250)
        if st.button("Classify Image"):
            img_array = preprocess_image(uploaded_image)
            predictions = model.predict(img_array)
            top_pred_idx = predictions.argmax()
            predicted_class_name = class_indices[str(top_pred_idx)]
            probability = predictions[0][top_pred_idx]
            st.success(f"Prediction: {predicted_class_name} ({probability * 100:.2f}% confidence)")

            if st.button("Get Prescription and Health Advice"):
                question = (
                    f"What is the best 7-day diet plan, medications, health tips, and weekly activities for a patient with a {predicted_class_name}? "
                    "Provide the details in a structured table format."
                )
                response = get_gemini_response(question)
                
                # Display response as professional table
                st.markdown("### Medical Advice")
                st.markdown(response)
