"""
Cat vs Dog Image Classification Web Application
================================================
"""

from flask import Flask, render_template, request, jsonify
import os
import pickle
import numpy as np
from PIL import Image
import io
import base64

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Load configuration
print("[1] Loading configuration...")
try:
    with open('models/config.pkl', 'rb') as f:
        config = pickle.load(f)
        IMG_SIZE = config['IMG_SIZE']
    print("✓ Configuration loaded")
except Exception as e:
    print(f"✗ Error loading config: {e}")
    exit(1)

# Load all models
print("\n[2] Loading models...")
MODELS = {}

try:
    with open('models/svm_model.pkl', 'rb') as f:
        MODELS['svm'] = pickle.load(f)
    print("✓ SVM loaded")
except:
    print("✗ SVM not found")

try:
    with open('models/rf_model.pkl', 'rb') as f:
        MODELS['random_forest'] = pickle.load(f)
    print("✓ Random Forest loaded")
except:
    print("✗ Random Forest not found")

try:
    with open('models/lr_model.pkl', 'rb') as f:
        MODELS['logistic_regression'] = pickle.load(f)
    print("✓ Logistic Regression loaded")
except:
    print("✗ Logistic Regression not found")

if not MODELS:
    print("✗ Error: No models loaded!")
    exit(1)

print("\n✓ All available models loaded successfully!")

def preprocess_image(image_file):
    """Preprocess uploaded image for prediction"""
    try:
        img = Image.open(image_file).convert('RGB')
        img = img.resize((IMG_SIZE, IMG_SIZE))
        img_array = np.array(img) / 255.0
        return img_array
    except Exception as e:
        raise Exception(f"Image processing error: {e}")

def predict_with_model(img_array, model_name):
    """Make prediction using selected model"""
    if model_name not in MODELS:
        raise Exception(f"Model {model_name} not available")
    
    model = MODELS[model_name]
    
    # Flatten image for ML models
    img_flat = img_array.flatten().reshape(1, -1)
    
    # Make prediction
    pred_class = int(model.predict(img_flat)[0])
    
    # Get probability if available
    if hasattr(model, 'predict_proba'):
        proba = model.predict_proba(img_flat)[0]
        confidence = float(proba[pred_class]) * 100
    else:
        confidence = 80.0
    
    label = "Cat" if pred_class == 0 else "Dog"
    return label, confidence

@app.route('/')
def index():
    """Render the main page"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction request"""
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        model_name = request.form.get('model', 'svm')
        
        # Preprocess image
        img_array = preprocess_image(file)
        
        # Make prediction
        label, confidence = predict_with_model(img_array, model_name)
        
        # Convert image to base64 for display
        file.seek(0)
        img_bytes = file.read()
        img_base64 = base64.b64encode(img_bytes).decode('utf-8')
        
        return jsonify({
            'success': True,
            'prediction': label,
            'confidence': round(confidence, 2),
            'model': model_name.replace('_', ' ').title(),
            'image': img_base64
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/models')
def get_models():
    """Return available models"""
    available = []
    
    if 'svm' in MODELS:
        available.append({'value': 'svm', 'name': 'Support Vector Machine (SVM)'})
    if 'random_forest' in MODELS:
        available.append({'value': 'random_forest', 'name': 'Random Forest'})
    if 'logistic_regression' in MODELS:
        available.append({'value': 'logistic_regression', 'name': 'Logistic Regression'})
    
    return jsonify({'models': available})

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)