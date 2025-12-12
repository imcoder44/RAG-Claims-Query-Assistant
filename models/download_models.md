# Model Download Instructions
## CPU-Only Setup for Claims Query Assistant

This document provides instructions for downloading and setting up the models required for the Claims Query Assistant. All models are free, open-source, and optimized for CPU-only inference.

---

## 📋 Required Models

1. **Embedding Model**: `sentence-transformers/all-MiniLM-L6-v2`
   - Size: ~80MB
   - Used for: Converting text to vectors for semantic search
   - Downloads automatically on first use

2. **Local LLM**: GPT4All (recommended) or llama.cpp
   - Size: 1.8GB - 4GB depending on model
   - Used for: Generating natural language answers

---

## 🔧 Option A: GPT4All (Recommended - Easiest)

GPT4All is the recommended option for CPU-only inference. It's optimized for consumer hardware and includes easy model management.

### Installation

```bash
pip install gpt4all
```

### Download Model

The model will download automatically on first use, or you can pre-download:

```python
from gpt4all import GPT4All

# This downloads the model (~1.8GB) to the default cache
model = GPT4All("orca-mini-3b-gguf2-q4_0.gguf")
```

### Recommended Models (CPU-Friendly)

| Model | Size | RAM Needed | Speed | Quality |
|-------|------|------------|-------|---------|
| `orca-mini-3b-gguf2-q4_0.gguf` | 1.8GB | 4GB | Fast | Good |
| `mistral-7b-instruct-v0.1.Q4_0.gguf` | 4GB | 8GB | Medium | Better |
| `gpt4all-falcon-newbpe-q4_0.gguf` | 4GB | 8GB | Medium | Better |

### Test GPT4All

```python
from gpt4all import GPT4All

model = GPT4All("orca-mini-3b-gguf2-q4_0.gguf")
response = model.generate("What is insurance claim denial?", max_tokens=100)
print(response)
```

---

## 🔧 Option B: llama.cpp via llama-cpp-python

For more control or to use different GGUF models from Hugging Face.

### Installation

```bash
# CPU-only build
pip install llama-cpp-python

# Or with specific optimizations for your CPU
CMAKE_ARGS="-DLLAMA_BLAS=ON -DLLAMA_BLAS_VENDOR=OpenBLAS" pip install llama-cpp-python
```

### Download a GGUF Model

Find quantized models on Hugging Face. Recommended:

1. **TinyLlama** (smallest, fastest):
   - URL: https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF
   - File: `tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf` (~700MB)

2. **Phi-2** (good quality, small):
   - URL: https://huggingface.co/TheBloke/phi-2-GGUF
   - File: `phi-2.Q4_K_M.gguf` (~1.6GB)

3. **Mistral 7B Instruct** (best quality):
   - URL: https://huggingface.co/TheBloke/Mistral-7B-Instruct-v0.1-GGUF
   - File: `mistral-7b-instruct-v0.1.Q4_K_M.gguf` (~4.1GB)

### Download Command

```bash
# Create models directory
mkdir -p models

# Download using Hugging Face CLI (install with: pip install huggingface-hub)
huggingface-cli download TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf --local-dir ./models

# Or using wget
wget https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/main/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf -O models/tinyllama.gguf
```

### Test llama.cpp

```python
from llama_cpp import Llama

llm = Llama(model_path="./models/tinyllama.gguf", n_ctx=2048)
response = llm("What is insurance claim denial?", max_tokens=100)
print(response['choices'][0]['text'])
```

---

## 🔧 Embedding Model: all-MiniLM-L6-v2

The embedding model downloads automatically, but you can pre-download:

```python
from sentence_transformers import SentenceTransformer

# Downloads to ~/.cache/huggingface (~80MB)
model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

# Test
embeddings = model.encode(["test sentence"])
print(f"Embedding dimension: {len(embeddings[0])}")  # Should be 384
```

### Alternative Embedding Models (if needed)

| Model | Dimension | Size | Speed |
|-------|-----------|------|-------|
| `all-MiniLM-L6-v2` | 384 | 80MB | Fast |
| `all-MiniLM-L12-v2` | 384 | 120MB | Medium |
| `paraphrase-MiniLM-L3-v2` | 384 | 60MB | Fastest |

---

## 💾 Disk Space Requirements

| Component | Size |
|-----------|------|
| Embedding model | ~80MB |
| LLM (Orca Mini 3B) | ~1.8GB |
| LLM (Mistral 7B Q4) | ~4.1GB |
| FAISS index (5k claims) | ~10MB |
| Total (minimum) | ~2GB |
| Total (with Mistral) | ~4.5GB |

---

## 🧠 RAM Requirements

| Configuration | Minimum RAM | Recommended RAM |
|---------------|-------------|-----------------|
| Embedding only (no LLM) | 4GB | 8GB |
| With Orca Mini 3B | 8GB | 12GB |
| With Mistral 7B | 12GB | 16GB |

---

## ⚡ CPU Optimization Tips

1. **Reduce batch size** if running out of memory:
   ```python
   # In index/build_index.py
   BATCH_SIZE = 16  # Reduce from 32
   ```

2. **Reduce max tokens** for faster responses:
   ```python
   # In utils/llm_handler.py
   max_tokens = 256  # Reduce from 512
   ```

3. **Use smaller models** for faster inference:
   - Orca Mini 3B is 3x faster than Mistral 7B
   - TinyLlama is 5x faster than Mistral 7B

4. **Limit CPU threads** if system is unresponsive:
   ```python
   # When initializing llama.cpp
   llm = Llama(model_path="...", n_threads=4)  # Limit to 4 threads
   ```

---

## 🔍 Verifying Installation

Run this script to verify all models are working:

```python
#!/usr/bin/env python3
"""Verify model installation."""

print("=" * 50)
print("Model Verification Script")
print("=" * 50)

# Check sentence-transformers
print("\n1. Checking Embedding Model...")
try:
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    emb = model.encode(["test"])
    print(f"   ✅ Embedding model OK (dim={len(emb[0])})")
except Exception as e:
    print(f"   ❌ Embedding model error: {e}")

# Check FAISS
print("\n2. Checking FAISS...")
try:
    import faiss
    index = faiss.IndexFlatIP(384)
    print(f"   ✅ FAISS OK (version={faiss.__version__})")
except Exception as e:
    print(f"   ❌ FAISS error: {e}")

# Check GPT4All
print("\n3. Checking GPT4All...")
try:
    from gpt4all import GPT4All
    print("   ✅ GPT4All package installed")
    # Don't load model here - too slow for verification
except ImportError:
    print("   ⚠️  GPT4All not installed (optional)")

# Check llama-cpp-python
print("\n4. Checking llama-cpp-python...")
try:
    from llama_cpp import Llama
    print("   ✅ llama-cpp-python installed")
except ImportError:
    print("   ⚠️  llama-cpp-python not installed (optional)")

print("\n" + "=" * 50)
print("Verification complete!")
```

---

## 🆘 Troubleshooting

### "Out of memory" errors
- Use a smaller model (Orca Mini 3B or TinyLlama)
- Reduce batch size for embeddings
- Close other applications

### Slow model loading
- First load takes longer (caching)
- Subsequent loads are faster
- Consider SSD storage for models

### Model download fails
- Check internet connection
- Try manual download with wget/curl
- Check Hugging Face status page

### "Model not found" errors
- Verify model path in .env
- Check if model file exists
- Ensure correct model filename

---

## 📚 Resources

- [GPT4All Documentation](https://docs.gpt4all.io/)
- [Sentence Transformers](https://www.sbert.net/)
- [FAISS Documentation](https://faiss.ai/)
- [llama.cpp](https://github.com/ggerganov/llama.cpp)
- [Hugging Face Model Hub](https://huggingface.co/models)
- [TheBloke's Quantized Models](https://huggingface.co/TheBloke)
