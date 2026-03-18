## 🧠 Brain Tumor Detection using EfficientNetB0 & Keras Tuner

### 📌 Project Overview

This project focuses on **Brain Tumor Detection** using Deep Learning. It leverages **Transfer Learning (EfficientNetB0)** along with **Keras Tuner** to automatically find the best model architecture and hyperparameters.

The model classifies brain MRI images into **4 categories** using a robust and optimized pipeline.

---

### 🚀 Features

* ✅ Transfer Learning using EfficientNetB0
* ✅ Hyperparameter tuning with Keras Tuner
* ✅ Data Augmentation for better generalization
* ✅ Early Stopping & Learning Rate Scheduling
* ✅ Logging system for tracking training process
* ✅ Modular and production-ready pipeline

---

### 📂 Project Structure

```
├── model_file/                  # Saved trained model
├── log_file/                   # Log files
├── Keras_Tuner_Directory/      # Hyperparameter tuning results
├── Training/                   # Training dataset (directory-based)
├── Testing/                    # Testing dataset (directory-based)
├── main.py                     # Main training script
└── README.md                   # Project documentation
```

---

### 🧠 Model Architecture

* Base Model: EfficientNetB0 (Pretrained on ImageNet)
* Custom Layers:

  * GlobalAveragePooling2D
  * Dense Layers (tuned)
  * Batch Normalization
  * Dropout (regularization)
* Output Layer:

  * 4-class Softmax classification

---

### ⚙️ Technologies Used

* Python
* TensorFlow / Keras
* Keras Tuner
* NumPy / Pandas
* Logging

---

### 📊 Data Preprocessing

* Image resizing: **224 × 224**
* Data augmentation:

  * Rotation
  * Zoom
  * Shear
  * Horizontal Flip
  * Width & Height Shift
* Preprocessing using EfficientNet's `preprocess_input`

---

### 🔍 Hyperparameter Tuning

Keras Tuner is used to optimize:

* Number of Dense Layers
* Number of Units per Layer
* Dropout Rate
* Kernel Initializer
* L2 Regularization
* Learning Rate

---

### 🏃 How to Run the Project

### 1️⃣ Install Dependencies

```bash
pip install tensorflow keras-tuner
```

### 2️⃣ Prepare Dataset

Organize dataset like:

```
Training/
   ├── class1/
   ├── class2/
   ├── class3/
   ├── class4/

Testing/
   ├── class1/
   ├── class2/
   ├── class3/
   ├── class4/
```

### 3️⃣ Run Training

```bash
python main.py
```

---

### 📈 Callbacks Used

* **EarlyStopping**

  * Prevents overfitting
  * Restores best weights
* **ReduceLROnPlateau**

  * Dynamically reduces learning rate

---

### 📝 Logging

* Logs are stored in:

```
log_file/brain_tumor_detection.log
```

* Tracks:

  * Data loading
  * Model building
  * Training progress
  * Errors

---

### 💾 Model Output

* Saved Model Path:

```
model_file/brain_tumor_model.keras
```

---

### ⚠️ Notes

* Ensure dataset paths are correct:

  ```python
  "/content/Training"
  "/content/Testing"
  ```
* GPU is recommended for faster training
* Increase `max_trials` in Keras Tuner for better optimization

---

### 🔮 Future Improvements

* Add Grad-CAM visualization
* Improve dataset size and balance

---

### 👨‍💻 Author
Tejas Patil
    - Aspiring Data Scientist & ML Engineer
