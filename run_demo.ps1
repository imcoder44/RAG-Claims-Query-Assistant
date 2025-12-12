# PowerShell script to run the complete demo pipeline
# Usage: .\run_demo.ps1

Write-Host "=" * 60 -ForegroundColor Cyan
Write-Host "RAG Claims Query Assistant - Demo Setup" -ForegroundColor Cyan
Write-Host "=" * 60 -ForegroundColor Cyan

# Check if virtual environment exists
if (-not (Test-Path "venv")) {
    Write-Host "`n[1/6] Creating virtual environment..." -ForegroundColor Yellow
    python -m venv venv
} else {
    Write-Host "`n[1/6] Virtual environment exists" -ForegroundColor Green
}

# Activate virtual environment
Write-Host "`n[2/6] Activating virtual environment..." -ForegroundColor Yellow
& .\venv\Scripts\Activate.ps1

# Install dependencies
Write-Host "`n[3/6] Installing dependencies..." -ForegroundColor Yellow
pip install -r requirements.txt --quiet

# Generate synthetic data
Write-Host "`n[4/6] Generating synthetic claims data (1000 rows)..." -ForegroundColor Yellow
python scripts/create_data.py --rows 1000

# Run ETL pipeline
Write-Host "`n[5/6] Running ETL pipeline..." -ForegroundColor Yellow
python etl/prepare_data.py

# Build vector index
Write-Host "`n[6/6] Building vector index..." -ForegroundColor Yellow
python index/build_index.py

Write-Host "`n" + "=" * 60 -ForegroundColor Cyan
Write-Host "Setup Complete!" -ForegroundColor Green
Write-Host "=" * 60 -ForegroundColor Cyan

Write-Host "`nTo start the application:" -ForegroundColor White
Write-Host "  1. Start backend:  uvicorn backend.app:app --host 0.0.0.0 --port 8000" -ForegroundColor Yellow
Write-Host "  2. Start UI:       streamlit run ui/app.py" -ForegroundColor Yellow
Write-Host "  3. Open browser:   http://localhost:8501" -ForegroundColor Yellow

Write-Host "`nQuick start (run in separate terminals):" -ForegroundColor White
Write-Host "  Terminal 1: .\venv\Scripts\Activate.ps1; uvicorn backend.app:app --port 8000" -ForegroundColor Cyan
Write-Host "  Terminal 2: .\venv\Scripts\Activate.ps1; streamlit run ui/app.py" -ForegroundColor Cyan

Write-Host "`nExample queries to try:" -ForegroundColor White
Write-Host "  - Show me denied claims for diabetes patients last quarter" -ForegroundColor Gray
Write-Host "  - Claims denied for missing pre-authorization in Cardiology" -ForegroundColor Gray
Write-Host "  - Any suspicious duplicate claims in the last month?" -ForegroundColor Gray
