import os
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from skimage.metrics import structural_similarity as ssim

# Load the trained model
model = load_model('C:/Users/vaish/AI_Medical_Diagnosis/pneumonia_model.h5')

# Set a confidence threshold (values between 0 and 1)
CONFIDENCE_THRESHOLD = 0.7

# Function to calculate image similarity (using SSIM)
def calculate_image_similarity(img1, img2):
    # Check if both images are successfully loaded
    if img1 is None or img2 is None:
        print("One or both images failed to load.")
        return 0  # Return 0 similarity if either image is invalid

    # Convert the images to grayscale
    img1_gray = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    img2_gray = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

   
    score, _ = ssim(img1_gray, img2_gray, full=True)
    return score


def predict_image(img_path):
    if not os.path.exists(img_path):
        return "File not found"

    img = cv2.imread(img_path)  
    
   
    if img is None:
        return "Invalid image"

   
    img_resized = cv2.resize(img, (150, 150))  
    img_array = np.expand_dims(img_resized, axis=0)  
    img_array = img_array / 255.0  

   
    prediction = model.predict(img_array)

    
    if prediction[0] > CONFIDENCE_THRESHOLD:
        return "PNEUMONIA"
    elif prediction[0] < 1 - CONFIDENCE_THRESHOLD:
        return "NORMAL"
    else:
        
        return "Not a medical image"

