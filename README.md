# AI Medical Image Diagnosis (Flask App)

A Flask-based web application for classifying medical images (e.g., **Pneumonia vs Normal**). Users can upload an image and get a prediction.

## Features
- Flask web UI (upload + prediction pages)
- **Machine Learning (TensorFlow/Keras) inference** for medical image classification
- Image preprocessing + `model.predict(...)` based predictions
- Confidence thresholding

## Project Structure
- `app/app.py` - Flask server + prediction route
- `app/predict.py` - Helper prediction logic (separate script)
- `app/templates/` - HTML templates
- `app/static/` - CSS/JS/assets
- `requirements.txt` - Root dependencies
- `app/requirements.txt` - App dependencies

## Setup
### 1) Create and activate a virtual environment
```bash
python -m venv venv
venv\Scripts\activate
```

### 2) Install dependencies
```bash
pip install -r requirements.txt
```

## Running the App
```bash
python app/app.py
```

Open your browser at:
- `http://127.0.0.1:5000/`

## Configuration
`app/app.py` contains:
- `MODEL_PATH` (path to `pneumonia_model.h5`)
- `UPLOAD_FOLDER`
- `CONFIDENCE_THRESHOLD`

Update these if you move files to a different location.

## Notes
- This repository uses a `.gitignore` to avoid committing large files like datasets and model weights.
- For production use, avoid hardcoding absolute paths in `app/app.py`.

## License
Add your license here (e.g., MIT). 

