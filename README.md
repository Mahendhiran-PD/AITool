# A Local ML/DL Analytics and Multi-Class Evaluation Toolkit

This is a local ML/DL web tool built using HTML, CSS, JavaScript, Flask, Scikit-learn, XGBoost and TensorFlow/Keras.

## Features

- CSV dataset upload
- Automatic target column selection
- Label encoding
- Standard scaling
- SMOTE / class-weight option
- Random Forest, XGBoost and Dense Neural Network training
- 10-class confusion matrix
- Per-class precision, recall, F1-score
- Multi-class ROC/AUC
- Training loss graph
- Feature importance graph
- Single-sample prediction
- Top-3 probability output
- Model export as `.pkl` or `.h5`

## How to Run

```bash
cd local_ml_dl_toolkit
python -m venv venv
venv\Scripts\activate     # Windows
pip install -r requirements.txt
python app.py
```

Open:

```text
http://127.0.0.1:5000
```

## Note

This version supports CSV/tabular datasets. Image-folder CNN support can be added as a next extension.
