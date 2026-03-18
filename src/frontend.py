import streamlit as st
import requests
from PIL import Image
import pandas as pd

# FastAPI endpoint
API_URL = "http://127.0.0.1:8000/predict"

st.set_page_config(page_title="Brain Tumor Detection", layout="centered")

st.title("🧠 Brain Tumor Detection App")
st.write("Upload an MRI image to predict tumor type")

# in the Sidebar info are display
st.sidebar.header("📊 Model Information")

st.sidebar.write("""
**Model:** EfficientNet (Transfer Learning)  
**Input Size:** 224 x 224  
**Classes:**  
- Glioma  
- Meningioma  
- No Tumor  
- Pituitary  

**Frameworks Used:**  
- TensorFlow / Keras  
- FastAPI (Backend)  
- Streamlit (Frontend)  

**Description:**  
This model predicts brain tumor type from MRI images.
""")

# Upload image
uploaded_file = st.file_uploader("Choose an MRI Image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display image
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", width=500) 

    if st.button("Predict"):
        with st.spinner("Processing..."):

            files = {
                "file": (
                    uploaded_file.name,
                    uploaded_file.getvalue(),
                    uploaded_file.type
                )
            }

            # Send request to FastAPI
            response = requests.post(API_URL, files=files)

            if response.status_code == 200:
                result = response.json()

                
                if "error" in result:
                    st.error(result["error"])
                else:
                    st.success("Prediction Complete ✅")

                    # Main result
                    st.subheader(f"Predicted Class : {result['predicted_class']}")
                    st.write(f"Confidence : {result['confidence_prediction']} %")

                    # Probabilities
                    st.subheader("All Class Probabilities:")
                    

                    df = pd.DataFrame(
                        list(result["all_probabilities"].items()),
                        columns=["Class", "Probability (%)"]
                    )
                    st.dataframe(df,hide_index=True)

                    # Bar chart
                    st.bar_chart(result["all_probabilities"])

            else:
                st.error("Error in prediction API ❌")