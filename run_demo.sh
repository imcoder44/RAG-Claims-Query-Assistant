#!/bin/bash
# Bash script to run the complete demo pipeline
# Usage: chmod +x run_demo.sh && ./run_demo.sh

echo "============================================================"
echo "RAG Claims Query Assistant - Demo Setup"
echo "============================================================"

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo ""
    echo "[1/6] Creating virtual environment..."
    python3 -m venv venv
else
    echo ""
    echo "[1/6] Virtual environment exists"
fi

# Activate virtual environment
echo ""
echo "[2/6] Activating virtual environment..."
source venv/bin/activate

# Install dependencies
echo ""
echo "[3/6] Installing dependencies..."
pip install -r requirements.txt --quiet

# Generate synthetic data
echo ""
echo "[4/6] Generating synthetic claims data (1000 rows)..."
python scripts/create_data.py --rows 1000

# Run ETL pipeline
echo ""
echo "[5/6] Running ETL pipeline..."
python etl/prepare_data.py

# Build vector index
echo ""
echo "[6/6] Building vector index..."
python index/build_index.py

echo ""
echo "============================================================"
echo "Setup Complete!"
echo "============================================================"

echo ""
echo "To start the application:"
echo "  1. Start backend:  uvicorn backend.app:app --host 0.0.0.0 --port 8000"
echo "  2. Start UI:       streamlit run ui/app.py"
echo "  3. Open browser:   http://localhost:8501"

echo ""
echo "Quick start (run in separate terminals):"
echo "  Terminal 1: source venv/bin/activate && uvicorn backend.app:app --port 8000"
echo "  Terminal 2: source venv/bin/activate && streamlit run ui/app.py"

echo ""
echo "Example queries to try:"
echo "  - Show me denied claims for diabetes patients last quarter"
echo "  - Claims denied for missing pre-authorization in Cardiology"
echo "  - Any suspicious duplicate claims in the last month?"
