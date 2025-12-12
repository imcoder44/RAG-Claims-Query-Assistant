# 🏥 RAG-Powered Claims Query Assistant

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)
![FAISS](https://img.shields.io/badge/FAISS-CPU-orange.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

**A hackathon-ready, CPU-only RAG (Retrieval-Augmented Generation) system for intelligent insurance claims querying**

*Built entirely with free, open-source components — No GPU required, No paid APIs!*

[Features](#-features) • [Demo](#-demo) • [Installation](#-installation) • [Usage](#-usage) • [Architecture](#-architecture)

</div>

---

## 📸 Demo

### Query Interface
![Dashboard Query Interface](screenshots/dashboard_query.png)
*Natural language query interface with real-time search, supporting evidence, and fraud detection*

### Claims Analytics
![Claims Details Dashboard](screenshots/dashboard_claims.png)
*Interactive claims table with denial reason analytics and visual charts*

---

## ✨ Features

### 🔍 **Natural Language Querying**
- Ask questions in plain English: *"Show me denied claims for diabetes patients"*
- Smart query parsing with date extraction and filter detection
- Semantic search using state-of-the-art embeddings

### 🧠 **RAG Architecture**
- **Retrieval**: FAISS vector search with cosine similarity
- **Augmentation**: Context-aware response generation
- **Generation**: Local LLM support (GPT4All) or intelligent fallback

### 🚨 **Fraud Detection**
- Duplicate claim detection
- Billing anomaly identification
- High-value outlier flagging
- Real-time fraud alerts on query results

### 📊 **Rich Analytics Dashboard**
- Interactive Streamlit UI
- Plotly-powered visualizations
- Denial reason breakdowns
- Status distribution charts
- Detailed claims table with match scores

### 💰 **100% Free & Private**
- No OpenAI API keys required
- No cloud dependencies
- All data stays on your machine
- Runs on CPU-only hardware

---

## 🛠️ Tech Stack

| Component | Technology | Purpose |
|-----------|------------|---------|
| **Embeddings** | `sentence-transformers/all-MiniLM-L6-v2` | Convert text to 384-dim vectors (~80MB) |
| **Vector Store** | FAISS-CPU | Fast similarity search with IndexFlatIP |
| **Backend API** | FastAPI + Uvicorn | High-performance REST API |
| **Frontend UI** | Streamlit | Interactive web dashboard |
| **Visualizations** | Plotly | Interactive charts and graphs |
| **Local LLM** | GPT4All (optional) | Answer generation without cloud APIs |
| **Data Processing** | Pandas | ETL and data manipulation |

---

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

### Data Flow

```
User Query ──▶ Query Parser ──▶ Embedding Model ──▶ FAISS Search
                                                         │
                                                         ▼
              ◀── Response ◀── LLM/Fallback ◀── Top-K Claims
```

---

## 📋 Requirements

### Hardware (Minimum)
| Resource | Minimum | Recommended |
|----------|---------|-------------|
| **RAM** | 8 GB | 16 GB |
| **CPU** | Any modern x86_64 | Multi-core processor |
| **Disk** | 2 GB | 5 GB (with LLM) |
| **GPU** | ❌ Not required | ❌ Not required |

### Software
- Python 3.10+
- pip (Python package manager)
- Git

---

## 🚀 Installation

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/RAG-Claims-Query-Assistant.git
cd RAG-Claims-Query-Assistant
```

### 2. Create Virtual Environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/macOS
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Generate Sample Data (Optional)

If you want to regenerate the sample claims data:

```bash
python scripts/create_data.py
```

### 5. Run ETL Pipeline

Transform CSV data into searchable JSONL format:

```bash
python etl/prepare_data.py
```

### 6. Build FAISS Index

Create the vector search index:

```bash
python index/build_index.py
```

---

## 💻 Usage

### Option 1: Quick Start (PowerShell)

```powershell
# Run both backend and UI
.\run_demo.ps1
```

### Option 2: Manual Start

**Terminal 1 - Start Backend API:**
```bash
cd backend
uvicorn app:app --reload --port 8000
```

**Terminal 2 - Start Streamlit UI:**
```bash
streamlit run ui/app.py --server.port 8501
```

### 3. Access the Application

- **Streamlit UI**: http://localhost:8501
- **API Docs**: http://localhost:8000/docs
- **Health Check**: http://localhost:8000/health

---

## 🔎 Example Queries

Try these natural language queries in the UI:

| Query | What it does |
|-------|--------------|
| `show me denied claims` | Find all denied claims |
| `diabetes claims over $1000` | Filter by diagnosis and amount |
| `claims from last month` | Date-based filtering |
| `cardiology claims for patients over 60` | Specialty + age filter |
| `find duplicate billing` | Fraud detection query |
| `high value claims in orthopedics` | Amount outlier detection |

---

## 📁 Project Structure

```
RAG-Claims-Query-Assistant/
│
├── 📂 backend/              # FastAPI REST API
│   ├── __init__.py
│   └── app.py               # Main API endpoints (/query, /health, /stats)
│
├── 📂 data/                 # Data storage
│   ├── claims_1k.csv        # Raw claims data (1005 records)
│   └── claims_text.jsonl    # Processed text for embedding
│
├── 📂 etl/                  # Extract-Transform-Load
│   ├── __init__.py
│   └── prepare_data.py      # CSV → JSONL transformation
│
├── 📂 index/                # Vector search index
│   ├── __init__.py
│   ├── build_index.py       # FAISS index builder
│   ├── faiss.index          # Serialized FAISS index
│   ├── metadata.json        # Claim metadata for retrieval
│   └── id_mapping.json      # ID → index mapping
│
├── 📂 models/               # Local LLM models (optional)
│   └── download_models.md   # Instructions for LLM setup
│
├── 📂 scripts/              # Utility scripts
│   ├── __init__.py
│   └── create_data.py       # Synthetic data generator
│
├── 📂 screenshots/          # Dashboard images
│   ├── dashboard_query.png
│   └── dashboard_claims.png
│
├── 📂 tests/                # Test suite
│   ├── __init__.py
│   ├── test_api.py          # Python API tests
│   └── test_query.ps1       # PowerShell test script
│
├── 📂 ui/                   # Streamlit frontend
│   ├── __init__.py
│   └── app.py               # Main UI application
│
├── 📂 utils/                # Utility modules
│   ├── __init__.py
│   ├── fraud_detector.py    # Fraud detection rules
│   ├── helpers.py           # Helper functions
│   ├── llm_handler.py       # Local LLM integration
│   └── query_parser.py      # Natural language parsing
│
├── .env.example             # Environment variables template
├── .gitignore               # Git ignore rules
├── requirements.txt         # Python dependencies
├── run_demo.ps1             # Windows quick start
├── run_demo.sh              # Linux/macOS quick start
└── README.md                # This file
```

---

## 🔧 API Reference

### Endpoints

#### `POST /query`
Query the claims database using natural language.

**Request:**
```json
{
  "query": "show me denied claims for diabetes patients",
  "top_k": 5,
  "use_llm": true,
  "check_fraud": true
}
```

**Response:**
```json
{
  "answer": "Found 5 claims matching your query...",
  "claims": [...],
  "fraud_flags": [...],
  "processing_time": 0.245
}
```

#### `GET /health`
Check API health status.

**Response:**
```json
{
  "status": "healthy",
  "index_loaded": true,
  "total_claims": 1005
}
```

#### `GET /stats`
Get index statistics.

**Response:**
```json
{
  "total_claims": 1005,
  "index_dimensions": 384,
  "model": "all-MiniLM-L6-v2"
}
```

---

## 🧪 Testing

### Run Python Tests

```bash
python -m pytest tests/ -v
```

### Quick API Test

```bash
# Test the query endpoint
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "show me denied claims", "top_k": 5}'
```

### PowerShell Test

```powershell
.\tests\test_query.ps1
```

---

## 🎯 How It Works

### 1. Data Ingestion
```
CSV Claims Data → ETL Pipeline → JSONL Documents
```
Each claim is transformed into a natural language document combining all fields.

### 2. Indexing
```
JSONL Documents → Sentence Transformer → 384-dim Vectors → FAISS Index
```
Documents are embedded using `all-MiniLM-L6-v2` and stored in a FAISS flat index.

### 3. Query Processing
```
User Query → Query Parser → Extract Filters → Generate Embedding
```
Natural language queries are parsed to extract dates, amounts, and other filters.

### 4. Retrieval
```
Query Embedding → FAISS Similarity Search → Top-K Claims → Re-rank by Filters
```
Vector similarity finds semantically relevant claims, then filters refine results.

### 5. Generation
```
Retrieved Claims → LLM Context → Natural Language Answer
```
Claims are summarized using local LLM or intelligent fallback templates.

---

## 🚨 Fraud Detection Rules

The system includes rule-based fraud detection:

| Rule | Description | Flag |
|------|-------------|------|
| **Duplicate Detection** | Same patient, provider, date, amount | 🔴 High Risk |
| **Billing Anomaly** | Amount significantly above specialty average | 🟡 Medium Risk |
| **High-Value Outlier** | Claims exceeding $10,000 | 🟡 Review Needed |

---

## 🔮 Future Roadmap

- [ ] **Advanced LLM Integration**: Fine-tuned medical domain models
- [ ] **Real-time Streaming**: WebSocket-based live updates
- [ ] **Multi-modal Support**: Process claim documents and images
- [ ] **Audit Trail**: Complete query and action logging
- [ ] **Role-based Access**: User authentication and permissions
- [ ] **Export Features**: PDF reports and Excel downloads

---

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- [Sentence Transformers](https://www.sbert.net/) for embedding models
- [FAISS](https://github.com/facebookresearch/faiss) for vector search
- [FastAPI](https://fastapi.tiangolo.com/) for the API framework
- [Streamlit](https://streamlit.io/) for the UI framework
- [GPT4All](https://gpt4all.io/) for local LLM support

---

<div align="center">

**Built with ❤️ for Hackathon**

*No GPU? No Problem! 🚀*

</div>
