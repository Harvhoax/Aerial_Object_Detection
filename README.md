# Aerial Object Classification & Detection (Bird vs Drone)

## Overview
This project provides a deep learning solution for classifying aerial images into "Bird" or "Drone" categories. It includes:
- **Data Preparation**: Automatic organization of YOLO-formatted datasets into classification folders.
- **Model Training**: Support for Custom CNN and Transfer Learning (MobileNetV2) models.
- **Inference App**: An interactive Streamlit application for real-time classification.
- **Object Detection**: (Optional) Scripts to train YOLOv8 for object detection.

## Setup

1.  **Clone the Repository**
    ```bash
    git clone https://github.com/yourusername/Aerial_Objection.git
    cd Aerial_Objection
    ```
2.  **Create a Virtual Environment**
    ```powershell
    python -m venv venv
    .\venv\Scripts\activate  # Windows
    # source venv/bin/activate  # Mac/Linux
    ```
3.  **Install Dependencies**
    ```powershell
    pip install -r requirements.txt
    ```

## Usage

### 1. Prepare Data
Organize the raw dataset into the required directory structure:
```powershell
python prepare_data.py
```

### 2. Train Models
Train the binary classification model (Custom CNN by default):
```powershell
python train.py --model custom --epochs 20
```
To train the Transfer Learning model:
```powershell
python train.py --model transfer --epochs 20
```

### 3. Evaluate
Generate classification reports and confusion matrices:
```powershell
python evaluate.py --model_path models/final_custom_model.keras
```

### 4. Run the App
Launch the Streamlit interface:
```powershell
streamlit run app.py
```

### 5. Object Detection (YOLOv8)
Train the YOLOv8 model:
```powershell
python train_yolo.py
```

## Results
Training history and evaluation metrics will be saved in the `results/` directory. Models are saved in `models/`.
