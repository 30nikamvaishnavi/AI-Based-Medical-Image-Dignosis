from flask import Flask, render_template, request
import os
import numpy as np
import cv2
from keras.models import load_model
from werkzeug.utils import secure_filename
from skimage.metrics import structural_similarity as ssim  # For similarity check

app = Flask(__name__)


MODEL_PATH = 'C:/Users/vaish/AI_Medical_Diagnosis/pneumonia_model.h5'


UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER


model = load_model(MODEL_PATH)

CONFIDENCE_THRESHOLD = 0.7
SIMILARITY_THRESHOLD = 0.5  

def calculate_image_similarity(img1, img2):
 
    img1_gray = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    img2_gray = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    score, _ = ssim(img1_gray, img2_gray, full=True)
    return score


def predict_image(img_path):
    img = cv2.imread(img_path) 
    
    
    if img is None:
        return "Invalid image "

    
    img_resized = cv2.resize(img, (150, 150))
    img_array = np.expand_dims(img_resized, axis=0)  
    img_array = img_array / 255.0  

    
    prediction = model.predict(img_array)
    
    if prediction[0] > CONFIDENCE_THRESHOLD:
        return "PNEUMONIA"
    elif prediction[0] < 1 - CONFIDENCE_THRESHOLD:
        return "NORMAL"
    else:
      
        reference_img = cv2.imread('path_to_reference_image.jpg')  
        similarity_score = calculate_image_similarity(img, reference_img)
        
        
        if similarity_score < SIMILARITY_THRESHOLD:
            return "Not a medical image"
        else:
            return "Prediction uncertain, check the image"

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/upload')
def upload():
    return render_template('upload.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return "No file part"
    file = request.files['file']
    if file.filename == '':
        return "No selected file"
    if file:
       
        filename = secure_filename(file.filename)
        img_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(img_path)
        
        
        result = predict_image(img_path)
        
        
        return render_template('predict.html', prediction=result)

if __name__ == '__main__':
    app.run(debug=True)
