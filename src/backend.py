from fastapi import FastAPI,UploadFile,File
import tensorflow as tf 
from keras.applications.efficientnet import preprocess_input
import numpy as np
import cv2
import os

Model_File = 'model_file'
os.makedirs(Model_File,exist_ok=True)

app = FastAPI()

# Loading The Model
model = tf.keras.models.load_model(os.path.join(Model_File,"brain_tumor_model.keras"))
class_name = ['Glioma Tumor', 'Meningioma Tumor', 'Nontumor', 'Pituitary Tumor']

# Image Pre-Preocessing
def process_image(image):
    image = cv2.resize(image, (224, 224))
    image = image.astype(np.float32)
    image = preprocess_input(image)
    image = np.expand_dims(image, axis=0)
    return image

# Prediction Route 
@app.post("/predict")
async def predict(file:UploadFile=File(...)):
    contents = await file.read()
    np_arr = np.frombuffer(contents,np.uint8)
    image = cv2.imdecode(np_arr,cv2.IMREAD_COLOR)
    image = cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
    preprocessed_image = process_image(image)
    prediction = model.predict(preprocessed_image)
    predict_class = class_name[np.argmax(prediction)]
    confidence = float(np.max(prediction))
    all_probabilities = {
        class_name[i]: round(float(prediction[0][i]) * 100, 2)
        for i in range(len(class_name))
    }
    return {
        "predicted_class" : predict_class,
        "confidence_prediction" : round(confidence*100,2),
        "all_probabilities" : all_probabilities
    }
