# RAG-Powered Claims Query Assistant

A hackathon-ready, CPU-only RAG (Retrieval-Augmented Generation) system for querying insurance claims data. Built entirely with free, open-source components optimized for machines without GPUs.

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        RAG Claims Query Assistant                            │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  ┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────────────────┐   │
│  │  DATA    │───▶│   ETL    │───▶│  INDEX   │───▶│      BACKEND         │   │
│  │ (CSV)    │    │(Prepare) │    │ (FAISS)  │    │     (FastAPI)        │   │
│  └──────────┘    └──────────┘    └──────────┘    │  ┌───────────────┐   │   │
│                                                   │  │Query Parser   │   │   │
│  scripts/        etl/            index/          │  │(dateparser+   │   │   │
│  create_data.py  prepare_data.py build_index.py  │  │regex filters) │   │   │
│                                                   │  ├───────────────┤   │   │
│                                                   │  │Vector Search  │   │   │
│  ┌──────────────────────────────────────────┐    │  │(FAISS+cosine) │   │   │
│  │           MODELS (CPU-Only)              │    │  ├───────────────┤   │   │
│  │  ┌─────────────────┐ ┌─────────────────┐ │    │  │Local LLM      │   │   │
│  │  │all-MiniLM-L6-v2 │ │ GPT4All/Llama   │ │    │  │(GPT4All)      │   │   │
│  │  │ (Embeddings)    │ │ (Generation)    │ │    │  ├───────────────┤   │   │
│  │  │ 384-dim, ~80MB  │ │ Quantized GGML  │ │    │  │Fraud Detector │   │   │
│  │  └─────────────────┘ └─────────────────┘ │    │  │(Rule-based)   │   │   │
│  └──────────────────────────────────────────┘    │  └───────────────┘   │   │
│                                                   └──────────┬───────────┘   │
│                                                              │               │
│                                                              ▼               │
│                                                   ┌──────────────────────┐   │
│                                                   │         UI           │   │
│                                                   │     (Streamlit)      │   │
│                                                   │  ┌────────────────┐  │   │
│                                                   │  │ Answer + Cites │  │   │
│                                                   │  │ Claims Table   │  │   │
│                                                   │  │ Denial Charts  │  │   │
│                                                   │  │ Fraud Flags    │  │   │
│                                                   │  └────────────────┘  │   │
│                                                   └──────────────────────┘   │
└─────────────────────────────────────────────────────────────────────────────┘
```

## 📋 Requirements

### Hardware (Minimum)
- **RAM**: 8GB minimum, **16GB recommended**
- **CPU**: Any modern x86_64 processor
- **Disk**: ~5GB free (for models + data)
- **GPU**: Not required! Everything runs on CPU

### Software
- Python 3.10+
- Windows/Linux/macOS

## 🚀 Quick Start

### 1. Clone/Create Project
```bash
cd "d:\7th sem\Abacus"
```

### 2. Create Virtual Environment
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 3. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 4. Download Models
Follow instructions in `models/download_models.md` or run:
```powershell
# Embedding model downloads automatically on first use
# For LLM, download GPT4All model:
python -c "from gpt4all import GPT4All; GPT4All('orca-mini-3b-gguf2-q4_0.gguf')"
```

### 5. Generate Synthetic Data
```powershell
python scripts/create_data.py --rows 1000
# Or for larger dataset:
python scripts/create_data.py --rows 5000
```

### 6. Run ETL Pipeline
```powershell
python etl/prepare_data.py
```

### 7. Build Vector Index
```powershell
python index/build_index.py
```

### 8. Start Backend Server
```powershell
# In one terminal:
uvicorn backend.app:app --host 0.0.0.0 --port 8000 --reload
```

### 9. Start Streamlit UI
```powershell
# In another terminal:
streamlit run ui/app.py
```

### 10. Open Browser
Navigate to `http://localhost:8501` for the UI

## 📁 Project Structure

```
Abacus/
├── README.md                 # This file
├── requirements.txt          # Python dependencies
├── .env.example             # Environment variables template
├── run_demo.ps1             # One-click demo script (Windows)
├── run_demo.sh              # One-click demo script (Linux/Mac)
│
├── data/                    # Data directory
│   ├── claims_1k.csv        # Generated: 1000 synthetic claims
│   ├── claims_5k.csv        # Generated: 5000 synthetic claims
│   └── claims_text.jsonl    # Processed: text records for embedding
│
├── scripts/
│   └── create_data.py       # Synthetic claims generator
│
├── etl/
│   └── prepare_data.py      # Data cleaning and text preparation
│
├── index/
│   ├── build_index.py       # FAISS index builder
│   ├── faiss.index          # Generated: vector index
│   └── metadata.json        # Generated: claim metadata
│
├── backend/
│   ├── app.py               # FastAPI server
│   └── __init__.py
│
├── ui/
│   └── app.py               # Streamlit frontend
│
├── models/
│   └── download_models.md   # Model download instructions
│
├── utils/
│   ├── __init__.py
│   ├── helpers.py           # Shared utilities
│   ├── query_parser.py      # Date/filter parsing
│   ├── fraud_detector.py    # Rule-based fraud detection
│   └── llm_handler.py       # Local LLM wrapper
│
└── tests/
    ├── test_api.py          # API tests
    └── test_query.ps1       # CLI query tests
```

## 🔍 Example Queries

Try these queries in the UI:

1. **"Show me denied claims for diabetes patients last quarter"**
2. **"List claims denied for missing pre-authorization in Cardiology in October 2024"**
3. **"Any suspicious duplicate claims in the last month?"**
4. **"What are the top denial reasons for patients over 60?"**
5. **"Show approved claims for cardiac procedures above $5000"**

## 🎯 Features

### Core RAG Pipeline
- ✅ Semantic search using sentence-transformers embeddings
- ✅ FAISS vector index for fast similarity search
- ✅ Local LLM (GPT4All) for answer generation
- ✅ Hybrid filtering (metadata + semantic)

### Explainability
- ✅ Citations with claim IDs for every answer
- ✅ Similarity scores for retrieved claims
- ✅ Supporting evidence snippets
- ✅ Denial reason aggregation

### Fraud Detection
- ✅ Duplicate claim ID detection
- ✅ Same patient+provider+date flagging
- ✅ Abnormal amount detection (>3σ from mean)
- ✅ Fraud score heuristic

### UI Features
- ✅ Natural language query input
- ✅ Answer with citations
- ✅ Claims data table with sorting
- ✅ Denial reasons bar chart
- ✅ Fraud flag indicators
- ✅ Raw JSON toggle

## ⚡ CPU Optimization Tips

1. **Embedding Batching**: Default batch size is 32. Reduce to 16 if memory issues:
   ```python
   # In index/build_index.py
   BATCH_SIZE = 16
   ```

2. **LLM Generation**: Reduce max_tokens for faster responses:
   ```python
   # In utils/llm_handler.py
   max_tokens = 256  # Reduce from 512
   ```

3. **Top-K Results**: Reduce retrieved documents:
   ```python
   # In API calls
   {"query": "...", "top_k": 3}  # Instead of 5
   ```

4. **Use Smaller LLM**: Orca Mini 3B is recommended. For even faster:
   - Try `orca-mini-3b-gguf2-q4_0.gguf` (~1.8GB)

## 🛠️ Troubleshooting

### "Out of memory" errors
- Reduce batch size in index building
- Use smaller top_k in queries
- Close other applications

### "Model not found" errors
- Ensure models are downloaded (see `models/download_models.md`)
- Check model path in `.env` file

### Slow responses
- First query is slow (model loading)
- Subsequent queries are faster
- Reduce max_tokens in LLM config

### Import errors
- Ensure virtual environment is activated
- Run `pip install -r requirements.txt`

## 📊 Performance Expectations

| Dataset Size | Index Build Time | Query Time (first) | Query Time (cached) |
|-------------|------------------|-------------------|---------------------|
| 1,000 rows  | ~30 seconds      | ~10-15 seconds    | ~3-5 seconds        |
| 5,000 rows  | ~2 minutes       | ~10-15 seconds    | ~3-5 seconds        |

*Times on Intel i5 with 16GB RAM*

## 📜 License

MIT License - Free for educational and hackathon use.

## 🙏 Acknowledgments

- [Sentence-Transformers](https://www.sbert.net/) for embeddings
- [GPT4All](https://gpt4all.io/) for local LLM
- [FAISS](https://github.com/facebookresearch/faiss) for vector search
- [FastAPI](https://fastapi.tiangolo.com/) for backend
- [Streamlit](https://streamlit.io/) for UI
