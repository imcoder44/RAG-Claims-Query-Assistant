#!/usr/bin/env python3
"""
FAISS Index Builder
===================
Builds a vector index from claims text records using sentence-transformers.
Optimized for CPU with batch processing.

Usage:
    python index/build_index.py
    python index/build_index.py --input data/claims_text.jsonl --batch-size 32
"""

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm


# =============================================================================
# CONFIGURATION
# =============================================================================

# Embedding model - small, fast, CPU-friendly
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384  # Dimension for all-MiniLM-L6-v2

# CPU optimization defaults
DEFAULT_BATCH_SIZE = 32  # Reduce to 16 if memory issues
DEFAULT_SHOW_PROGRESS = True


# =============================================================================
# INDEX BUILDER CLASS
# =============================================================================

class ClaimsIndexBuilder:
    """
    Builds and manages FAISS index for claims search.
    Uses sentence-transformers for embedding and FAISS for vector search.
    """
    
    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        batch_size: int = DEFAULT_BATCH_SIZE,
        normalize_embeddings: bool = True,
    ):
        """
        Initialize the index builder.
        
        Args:
            model_name: Sentence-transformer model name or path
            batch_size: Batch size for embedding (reduce for less memory)
            normalize_embeddings: Normalize vectors for cosine similarity
        """
        self.model_name = model_name
        self.batch_size = batch_size
        self.normalize_embeddings = normalize_embeddings
        
        self.model: Optional[SentenceTransformer] = None
        self.index: Optional[faiss.Index] = None
        self.metadata: List[Dict] = []
        self.id_to_idx: Dict[str, int] = {}
    
    def load_model(self) -> None:
        """Load the sentence-transformer model."""
        print(f"[*] Loading embedding model: {self.model_name}")
        print("   (First run will download ~80MB model)")
        
        start = time.time()
        self.model = SentenceTransformer(self.model_name)
        elapsed = time.time() - start
        
        print(f"[OK] Model loaded in {elapsed:.1f}s")
        print(f"   Embedding dimension: {self.model.get_sentence_embedding_dimension()}")
    
    def embed_texts(
        self,
        texts: List[str],
        show_progress: bool = DEFAULT_SHOW_PROGRESS,
    ) -> np.ndarray:
        """
        Embed list of texts using the model.
        
        Args:
            texts: List of text strings to embed
            show_progress: Show progress bar
            
        Returns:
            Numpy array of embeddings (n_texts, embedding_dim)
        """
        if self.model is None:
            self.load_model()
        
        print(f"[*] Embedding {len(texts)} texts (batch_size={self.batch_size})...")
        
        start = time.time()
        
        # Encode with batching
        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
            normalize_embeddings=self.normalize_embeddings,
        )
        
        elapsed = time.time() - start
        rate = len(texts) / elapsed if elapsed > 0 else 0
        
        print(f"[OK] Embedded {len(texts)} texts in {elapsed:.1f}s ({rate:.0f} texts/sec)")
        
        return embeddings
    
    def build_index(
        self,
        embeddings: np.ndarray,
        use_flat: bool = True,
    ) -> faiss.Index:
        """
        Build FAISS index from embeddings.
        
        Args:
            embeddings: Numpy array of embeddings
            use_flat: Use flat (exact) index (recommended for <10k docs)
            
        Returns:
            FAISS index
        """
        n_vectors, dim = embeddings.shape
        print(f"[*] Building FAISS index: {n_vectors} vectors, {dim} dimensions")
        
        if use_flat:
            # IndexFlatIP: Inner product (equivalent to cosine for normalized vectors)
            # Best for small datasets (<10k) - exact search
            self.index = faiss.IndexFlatIP(dim)
        else:
            # For larger datasets, could use IVF index
            # But for 1k-5k, flat is fine and simpler
            nlist = min(100, n_vectors // 10)
            quantizer = faiss.IndexFlatIP(dim)
            self.index = faiss.IndexIVFFlat(quantizer, dim, nlist)
            self.index.train(embeddings)
        
        # Add vectors to index
        self.index.add(embeddings.astype('float32'))
        
        print(f"[OK] Index built with {self.index.ntotal} vectors")
        
        return self.index
    
    def build_from_records(
        self,
        records: List[Dict],
        text_field: str = "document_text",
        id_field: str = "claim_id",
    ) -> Tuple[faiss.Index, List[Dict]]:
        """
        Build index from list of record dictionaries.
        
        Args:
            records: List of claim records
            text_field: Field containing text to embed
            id_field: Field containing unique ID
            
        Returns:
            Tuple of (FAISS index, metadata list)
        """
        print(f"\n{'='*60}")
        print("[*] Building Claims Vector Index")
        print(f"{'='*60}")
        
        # Extract texts
        texts = [r.get(text_field, "") for r in records]
        
        # Build ID mapping
        self.metadata = records
        self.id_to_idx = {r.get(id_field, str(i)): i for i, r in enumerate(records)}
        
        # Embed texts
        embeddings = self.embed_texts(texts)
        
        # Build index
        self.build_index(embeddings)
        
        return self.index, self.metadata
    
    def save(self, index_dir: Path) -> None:
        """
        Save index and metadata to disk.
        
        Args:
            index_dir: Directory to save index files
        """
        index_dir = Path(index_dir)
        index_dir.mkdir(parents=True, exist_ok=True)
        
        index_path = index_dir / "faiss.index"
        metadata_path = index_dir / "metadata.json"
        id_map_path = index_dir / "id_mapping.json"
        
        # Save FAISS index
        print(f"[*] Saving index to: {index_path}")
        faiss.write_index(self.index, str(index_path))
        
        # Save metadata
        print(f"[*] Saving metadata to: {metadata_path}")
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(self.metadata, f, indent=2, ensure_ascii=False, default=str)
        
        # Save ID mapping
        with open(id_map_path, 'w', encoding='utf-8') as f:
            json.dump(self.id_to_idx, f, indent=2)
        
        print(f"[OK] Saved index ({self.index.ntotal} vectors) and metadata ({len(self.metadata)} records)")
    
    def load(self, index_dir: Path) -> None:
        """
        Load index and metadata from disk.
        
        Args:
            index_dir: Directory containing index files
        """
        index_dir = Path(index_dir)
        
        index_path = index_dir / "faiss.index"
        metadata_path = index_dir / "metadata.json"
        id_map_path = index_dir / "id_mapping.json"
        
        print(f"[*] Loading index from: {index_dir}")
        
        # Load FAISS index
        self.index = faiss.read_index(str(index_path))
        
        # Load metadata
        with open(metadata_path, 'r', encoding='utf-8') as f:
            self.metadata = json.load(f)
        
        # Load ID mapping
        if id_map_path.exists():
            with open(id_map_path, 'r', encoding='utf-8') as f:
                self.id_to_idx = json.load(f)
        else:
            self.id_to_idx = {r.get('claim_id', str(i)): i for i, r in enumerate(self.metadata)}
        
        print(f"[OK] Loaded index ({self.index.ntotal} vectors) and metadata ({len(self.metadata)} records)")
    
    def search(
        self,
        query: str,
        top_k: int = 5,
        filter_fn=None,
    ) -> List[Dict]:
        """
        Search for similar claims.
        
        Args:
            query: Query text
            top_k: Number of results to return
            filter_fn: Optional function to filter results (metadata) -> bool
            
        Returns:
            List of matching claim records with scores
        """
        if self.model is None:
            self.load_model()
        
        # Embed query
        query_embedding = self.model.encode(
            [query],
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
        ).astype('float32')
        
        # Search - get more results if filtering
        search_k = top_k * 3 if filter_fn else top_k
        
        scores, indices = self.index.search(query_embedding, search_k)
        
        # Build results
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:  # Invalid index
                continue
            
            record = self.metadata[idx].copy()
            record['similarity_score'] = float(score)
            
            # Apply filter if provided
            if filter_fn and not filter_fn(record):
                continue
            
            results.append(record)
            
            if len(results) >= top_k:
                break
        
        return results


# =============================================================================
# STANDALONE FUNCTIONS
# =============================================================================

def load_records(input_path: Path) -> List[Dict]:
    """Load records from JSONL file."""
    records = []
    with open(input_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def build_index_from_file(
    input_path: Path,
    output_dir: Path,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> ClaimsIndexBuilder:
    """
    Build index from JSONL file.
    
    Args:
        input_path: Path to claims_text.jsonl
        output_dir: Directory to save index
        batch_size: Embedding batch size
        
    Returns:
        Configured ClaimsIndexBuilder
    """
    # Load records
    print(f"[*] Loading records from: {input_path}")
    records = load_records(input_path)
    print(f"   Loaded {len(records)} records")
    
    # Build index
    builder = ClaimsIndexBuilder(batch_size=batch_size)
    builder.build_from_records(records)
    
    # Save
    builder.save(output_dir)
    
    return builder


# =============================================================================
# CLI ENTRY POINT
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Build FAISS vector index from claims text records"
    )
    parser.add_argument(
        "--input", "-i",
        type=str,
        default="data/claims_text.jsonl",
        help="Input JSONL file (default: data/claims_text.jsonl)"
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default="index",
        help="Output directory for index (default: index/)"
    )
    parser.add_argument(
        "--batch-size", "-b",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Embedding batch size (default: {DEFAULT_BATCH_SIZE})"
    )
    parser.add_argument(
        "--model", "-m",
        type=str,
        default=DEFAULT_MODEL,
        help=f"Sentence-transformer model (default: {DEFAULT_MODEL})"
    )
    
    args = parser.parse_args()
    
    input_path = Path(args.input)
    output_dir = Path(args.output)
    
    if not input_path.exists():
        print(f"[ERR] Error: Input file not found: {input_path}")
        print("   Run 'python etl/prepare_data.py' first")
        return
    
    # Build index
    builder = build_index_from_file(
        input_path=input_path,
        output_dir=output_dir,
        batch_size=args.batch_size,
    )
    
    # Test search
    print("\n" + "=" * 60)
    print("[*] Testing index with sample query...")
    print("=" * 60)
    
    test_query = "denied claims for diabetes"
    results = builder.search(test_query, top_k=3)
    
    print(f"\nQuery: '{test_query}'")
    print(f"Top {len(results)} results:")
    
    for i, r in enumerate(results, 1):
        print(f"\n{i}. [{r.get('claim_id', 'N/A')}] Score: {r.get('similarity_score', 0):.3f}")
        print(f"   Status: {r.get('status', 'N/A')} | Diagnosis: {r.get('diagnosis', 'N/A')}")
        if r.get('denial_reason'):
            print(f"   Denial: {r.get('denial_reason')}")
    
    print("\n[OK] Index build complete!")


if __name__ == "__main__":
    main()
