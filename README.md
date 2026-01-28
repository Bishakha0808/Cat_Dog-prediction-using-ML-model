# Cat vs Dog Image Classification Web Application

An interactive web application that classifies cat and dog images using multiple machine learning models including CNN, SVM, Random Forest, Logistic Regression, and K-Means Clustering.

## Features

- 🤖 **Multiple ML Models**: Choose from 5 different classification models
  - Convolutional Neural Network (CNN)
  - Support Vector Machine (SVM)
  - Random Forest
  - Logistic Regression
  - K-Means Clustering

- 🎨 **Interactive UI**: Beautiful, responsive web interface with drag-and-drop support
- 📊 **Real-time Results**: Instant classification with confidence scores
- 🖼️ **Image Preview**: View uploaded images before classification

## Project Structure

```
Cat Dog using ML/
├── dog-or-cat-image-classification-cnn-88.ipynb  # Training notebook
├── app.py                                          # Flask backend
├── requirements.txt                                # Python dependencies
├── models/                                         # Trained models (generated)
│   ├── cnn_model.h5
│   ├── svm_model.pkl
│   ├── rf_model.pkl
│   ├── lr_model.pkl
│   ├── kmeans_model.pkl
│   └── config.pkl
├── static/                                         # Frontend assets
│   ├── style.css
│   └── script.js
├── templates/                                      # HTML templates
│   └── index.html
├── training_set/                                   # Training images
└── test_set/                                       # Test images
```

## Setup Instructions

### Step 1: Install Dependencies

First, activate your virtual environment and install required packages:

```powershell
# Activate virtual environment (if using one)
.\env\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

### Step 2: Train the Models

Open and run all cells in the Jupyter notebook:

```powershell
jupyter notebook dog-or-cat-image-classification-cnn-88.ipynb
```

**Important**: Make sure to run all cells in order, especially:
- Cells 1-15: Data loading and CNN training
- Cells 16-20: Traditional ML models (SVM, Random Forest, Logistic Regression, K-Means)
- Cell 21: Save all models to the `models/` directory

This will create the `models/` folder with all trained models.

### Step 3: Run the Flask Application

Once models are trained and saved, start the Flask server:

```powershell
python app.py
```

The application will be available at: **http://localhost:5000**

## How to Use

1. **Open your browser** and navigate to `http://localhost:5000`
2. **Upload an image**:
   - Click the upload area or drag and drop an image
   - Supported formats: PNG, JPG, JPEG
   - Max size: 16MB
3. **Select a model** from the dropdown menu
4. **Click "Classify Image"** to get the prediction
5. **View results**:
   - See the prediction (Cat or Dog)
   - Check the confidence score
   - View which model was used

## Model Performance

After training, you can expect approximate accuracies:
- **CNN**: ~85-90%
- **SVM**: ~70-80%
- **Random Forest**: ~65-75%
- **Logistic Regression**: ~65-75%
- **K-Means**: ~55-65% (unsupervised method)

## Technologies Used

- **Backend**: Flask (Python web framework)
- **Deep Learning**: TensorFlow/Keras
- **Machine Learning**: Scikit-learn
- **Image Processing**: Pillow
- **Frontend**: HTML5, CSS3, JavaScript
- **Styling**: Custom CSS with gradient designs

## Troubleshooting

### Models not found error
- Make sure you've run all cells in the notebook to train and save models
- Check that the `models/` directory exists and contains all .pkl and .h5 files

### Port already in use
- Change the port in `app.py`: `app.run(debug=True, port=5001)`

### Image upload fails
- Ensure image is under 16MB
- Use supported formats: PNG, JPG, or JPEG

## Notes

- The notebook uses local paths (`/kaggle/input/...`). Update paths in cells 4-5 to match your local directory structure
- Training may take 10-30 minutes depending on your hardware
- The web app requires trained models to function - always run the notebook first

## Future Enhancements

- Add more ML models (e.g., XGBoost, Gradient Boosting)
- Implement model comparison feature
- Add batch processing for multiple images
- Include data augmentation visualization
- Deploy to cloud platforms (Heroku, AWS, Azure)

## License

This project is for educational purposes.
