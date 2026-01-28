"""
Cat vs Dog Image Classification Web Application
All 4 ML Models: SVM, Random Forest, Logistic Regression, K-Means
"""

from flask import Flask, render_template, request, jsonify
import os
import pickle
import numpy as np
from PIL import Image
import base64

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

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

# Load all 4 models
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

try:
    with open('models/kmeans_model.pkl', 'rb') as f:
        MODELS['kmeans'] = pickle.load(f)
    print("✓ K-Means loaded")
except:
    print("✗ K-Means not found")

if not MODELS:
    print("✗ Error: No models loaded!")
    exit(1)

print(f"\n✓ Loaded {len(MODELS)} models successfully!\n")

def preprocess_image(image_file):
    """Preprocess uploaded image"""
    img = Image.open(image_file).convert('RGB')
    img = img.resize((IMG_SIZE, IMG_SIZE))
    return np.array(img) / 255.0

def predict_with_model(img_array, model_name):
    """Make prediction with selected model"""
    if model_name not in MODELS:
        raise Exception(f"Model {model_name} not available")
    
    img_flat = img_array.flatten().reshape(1, -1)
    
    if model_name == 'kmeans':
        # K-Means special handling
        kmeans_data = MODELS['kmeans']
        kmeans_model = kmeans_data['model']
        label_map = kmeans_data['label_map']
        pred = kmeans_model.predict(img_flat)[0]
        pred_class = label_map.get(pred, pred)
        confidence = 75.0
    else:
        # Standard ML models
        model = MODELS[model_name]
        pred_class = int(model.predict(img_flat)[0])
        
        if hasattr(model, 'predict_proba'):
            proba = model.predict_proba(img_flat)[0]
            confidence = float(proba[pred_class]) * 100
        else:
            confidence = 80.0
    
    label = "Cat" if pred_class == 0 else "Dog"
    return label, confidence

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Predict with single model"""
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        model_name = request.form.get('model', 'svm')
        img_array = preprocess_image(file)
        label, confidence = predict_with_model(img_array, model_name)
        
        file.seek(0)
        img_base64 = base64.b64encode(file.read()).decode('utf-8')
        
        return jsonify({
            'success': True,
            'prediction': label,
            'confidence': round(confidence, 2),
            'model': model_name.replace('_', ' ').title(),
            'image': img_base64
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/predict-all', methods=['POST'])
def predict_all():
    """Predict with ALL 4 models"""
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        img_array = preprocess_image(file)
        
        # Predict with all models
        predictions = {}
        for model_name in MODELS.keys():
            try:
                label, confidence = predict_with_model(img_array, model_name)
                predictions[model_name] = {
                    'prediction': label,
                    'confidence': round(confidence, 2),
                    'model': model_name.replace('_', ' ').title()
                }
            except Exception as e:
                predictions[model_name] = {'error': str(e)}
        
        file.seek(0)
        img_base64 = base64.b64encode(file.read()).decode('utf-8')
        
        return jsonify({
            'success': True,
            'predictions': predictions,
            'image': img_base64
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/models')
def get_models():
    """Return available models"""
    model_info = {
        'svm': 'Support Vector Machine (SVM)',
        'random_forest': 'Random Forest',
        'logistic_regression': 'Logistic Regression',
        'kmeans': 'K-Means Clustering'
    }
    
    available = []
    for key, name in model_info.items():
        if key in MODELS:
            available.append({'value': key, 'name': name})
    
    return jsonify({'models': available})

if __name__ == '__main__':
    print("=" * 60)
    print("Starting Flask Web App - Cat vs Dog Classifier")
    print("Open browser: http://localhost:5000")
    print("=" * 60)
    app.run(debug=True, host='0.0.0.0', port=5000)
