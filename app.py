import os
import numpy as np
from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

app = Flask(__name__)

# --- CONFIGURATION ---
# Load the CNN model trained in train_model.py
# Ensure 'pneumonia_model.h5' is in the same folder as this script
MODEL_PATH = 'pneumonia_model.h5'
model = load_model(MODEL_PATH)

# Folder to store the uploaded chest X-rays temporarily
UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ---------------------------------------------------------
# STEP 1: PATIENT INTAKE (index.html)
# ---------------------------------------------------------
@app.route('/')
def index():
    """Renders the initial patient registration form."""
    return render_template('index.html')

# ---------------------------------------------------------
# STEP 2: IMAGING SUITE (upload.html)
# ---------------------------------------------------------
@app.route('/upload_page', methods=['POST'])
def upload_page():
    """Receives patient details and passes them to the upload screen."""
    patient_data = {
        'name': request.form.get('name'),
        'age': request.form.get('age'),
        'gender': request.form.get('gender'),
        'blood': request.form.get('blood')
    }
    return render_template('upload.html', data=patient_data)

# ---------------------------------------------------------
# STEP 3: AI ANALYSIS & REPORT (result.html)
# ---------------------------------------------------------
@app.route('/predict', methods=['POST'])
def predict():
    """Processes the image, runs the CNN, and generates the final report."""
    
    # 1. Capture patient info from hidden inputs to maintain persistence
    name = request.form.get('name')
    age = request.form.get('age')
    gender = request.form.get('gender')
    blood = request.form.get('blood')
    
    # 2. Handle the file upload
    file = request.files['file']
    if file:
        img_path = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(img_path)

        # 3. Preprocessing for the CNN (150x150 pixels)
        # This must match the target_size used in train_model.py
        img = image.load_img(img_path, target_size=(150, 150))
        img_array = image.img_to_array(img) / 255.0  # Normalize pixels
        img_array = np.expand_dims(img_array, axis=0) # Add batch dimension
        
        # 4. Neural Network Inference
        # prediction is a value between 0 (Normal) and 1 (Pneumonia)
        prediction = model.predict(img_array)[0][0]
        
        # 5. Logic for Result & Severity Stages
        if prediction > 0.5:
            result_text = "PNEUMONIA DETECTED"
            # Define stages based on the confidence level of the CNN
            if prediction < 0.7:
                stage = "Early Stage (Mild Consolidation)"
                color = "text-yellow-500"
                width = "33%"
            elif prediction < 0.85:
                stage = "Intermediate Stage (Moderate Spread)"
                color = "text-orange-500"
                width = "66%"
            else:
                stage = "Advanced Stage (Significant Infection)"
                color = "text-red-600"
                width = "100%"
        else:
            result_text = "NORMAL"
            stage = "No infection detected"
            color = "text-emerald-500"
            width = "0%"
        
        # 6. Render the final clinical report
        return render_template('result.html', 
                               name=name, age=age, gender=gender, 
                               blood=blood, result=result_text, 
                               stage=stage, stage_color=color, width=width)

if __name__ == '__main__':
    # Start the Flask development server
    app.run(debug=True)