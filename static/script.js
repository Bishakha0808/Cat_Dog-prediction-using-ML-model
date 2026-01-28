// DOM Elements
const uploadBox = document.getElementById('uploadBox');
const fileInput = document.getElementById('fileInput');
const previewBox = document.getElementById('previewBox');
const previewImage = document.getElementById('previewImage');
const changeBtn = document.getElementById('changeBtn');
const modelSelect = document.getElementById('modelSelect');
const predictBtn = document.getElementById('predictBtn');
const btnText = predictBtn.querySelector('.btn-text');
const loader = predictBtn.querySelector('.loader');
const resultSection = document.getElementById('resultSection');
const resultImage = document.getElementById('resultImage');
const predictionBadge = document.getElementById('predictionBadge');
const badgeIcon = document.getElementById('badgeIcon');
const badgeText = document.getElementById('badgeText');
const confidenceFill = document.getElementById('confidenceFill');
const confidenceValue = document.getElementById('confidenceValue');
const modelUsed = document.getElementById('modelUsed');

let selectedFile = null;

// Upload box click handler
uploadBox.addEventListener('click', () => {
    fileInput.click();
});

// File input change handler
fileInput.addEventListener('change', (e) => {
    handleFileSelect(e.target.files[0]);
});

// Drag and drop handlers
uploadBox.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadBox.classList.add('drag-over');
});

uploadBox.addEventListener('dragleave', () => {
    uploadBox.classList.remove('drag-over');
});

uploadBox.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadBox.classList.remove('drag-over');
    handleFileSelect(e.dataTransfer.files[0]);
});

// Change button handler
changeBtn.addEventListener('click', () => {
    fileInput.click();
});

// Handle file selection
function handleFileSelect(file) {
    if (!file) return;
    
    // Check file type
    if (!file.type.startsWith('image/')) {
        alert('Please select an image file');
        return;
    }
    
    // Check file size (16MB)
    if (file.size > 16 * 1024 * 1024) {
        alert('File size must be less than 16MB');
        return;
    }
    
    selectedFile = file;
    
    // Show preview
    const reader = new FileReader();
    reader.onload = (e) => {
        previewImage.src = e.target.result;
        uploadBox.style.display = 'none';
        previewBox.style.display = 'block';
        predictBtn.disabled = false;
        resultSection.style.display = 'none';
    };
    reader.readAsDataURL(file);
}

// Predict button handler
predictBtn.addEventListener('click', async () => {
    if (!selectedFile) return;
    
    // Show loading state
    predictBtn.disabled = true;
    btnText.textContent = 'Classifying...';
    loader.style.display = 'inline-block';
    
    // Create form data
    const formData = new FormData();
    formData.append('file', selectedFile);
    formData.append('model', modelSelect.value);
    
    try {
        const response = await fetch('/predict', {
            method: 'POST',
            body: formData
        });
        
        const data = await response.json();
        
        if (data.success) {
            displayResult(data);
        } else {
            alert('Error: ' + (data.error || 'Unknown error'));
        }
    } catch (error) {
        alert('Error: ' + error.message);
    } finally {
        // Reset button state
        predictBtn.disabled = false;
        btnText.textContent = 'Classify Image';
        loader.style.display = 'none';
    }
});

// Display result
function displayResult(data) {
    // Set result image
    resultImage.src = 'data:image/jpeg;base64,' + data.image;
    
    // Set prediction badge
    const isCat = data.prediction.toLowerCase() === 'cat';
    badgeIcon.textContent = isCat ? '🐱' : '🐶';
    badgeText.textContent = data.prediction;
    predictionBadge.style.background = isCat ? 
        'linear-gradient(135deg, #ffeaa7 0%, #fdcb6e 100%)' : 
        'linear-gradient(135deg, #74b9ff 0%, #0984e3 100%)';
    
    // Set confidence
    confidenceFill.style.width = data.confidence + '%';
    confidenceValue.textContent = data.confidence + '%';
    
    // Set model used
    modelUsed.textContent = data.model;
    
    // Show result section
    resultSection.style.display = 'block';
    
    // Scroll to result
    resultSection.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

// Initialize: Load models
async function loadModels() {
    try {
        const response = await fetch('/models');
        const data = await response.json();
        
        // Clear existing options
        modelSelect.innerHTML = '';
        
        // Add new options
        data.models.forEach(model => {
            const option = document.createElement('option');
            option.value = model.value;
            option.textContent = model.name;
            modelSelect.appendChild(option);
        });
    } catch (error) {
        console.error('Error loading models:', error);
    }
}

// Load models on page load
loadModels();
