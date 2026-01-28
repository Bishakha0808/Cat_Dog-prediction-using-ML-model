# Cat vs Dog Classifier - Quick Start Script
# This script helps you get started with the web application

Write-Host "=" * 60 -ForegroundColor Cyan
Write-Host "Cat vs Dog Image Classification Web App" -ForegroundColor Yellow
Write-Host "=" * 60 -ForegroundColor Cyan
Write-Host ""

# Check if models directory exists
if (-Not (Test-Path "models")) {
    Write-Host "[WARNING] Models directory not found!" -ForegroundColor Red
    Write-Host "Training models now. This will take 10-20 minutes..." -ForegroundColor Yellow
    Write-Host ""
    
    python train_models.py
    
    if ($LASTEXITCODE -ne 0) {
        Write-Host "`nTraining failed. Please check errors above." -ForegroundColor Red
        exit 1
    }
}

Write-Host ""
Write-Host "=" * 60 -ForegroundColor Cyan
Write-Host "Starting Flask Application..." -ForegroundColor Green
Write-Host "=" * 60 -ForegroundColor Cyan
Write-Host ""
Write-Host "The application will be available at:" -ForegroundColor Yellow
Write-Host "  http://localhost:5000" -ForegroundColor Cyan
Write-Host ""
Write-Host "Press Ctrl+C to stop the server" -ForegroundColor Yellow
Write-Host ""

# Start the Flask app
python app.py
