#!/usr/bin/env python3
"""
FastAPI Backend for RAG Claims Query Assistant
===============================================
Exposes REST endpoints for:
- Query processing with RAG (retrieval + generation)
- Claim search with filtering
- Fraud detection
- Health checks

Usage:
    uvicorn backend.app:app --host 0.0.0.0 --port 8000 --reload
"""

import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Add project root to path for imports
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.query_parser import parse_query, QueryFilters
from utils.fraud_detector import FraudDetector, FraudResult
from utils.llm_handler import LLMHandler, generate_fallback_answer, LLMResponse
from index.build_index import ClaimsIndexBuilder


# =============================================================================
# CONFIGURATION
# =============================================================================

INDEX_DIR = PROJECT_ROOT / "index"
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_TOP_K = 5


# =============================================================================
# PYDANTIC MODELS
# =============================================================================

class QueryRequest(BaseModel):
    """Request model for query endpoint."""
    query: str = Field(..., description="Natural language query")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of results")
    use_llm: bool = Field(default=True, description="Use LLM for answer generation")
    include_fraud_check: bool = Field(default=True, description="Include fraud analysis")


class ClaimResult(BaseModel):
    """A single claim result."""
    claim_id: str
    patient_name: Optional[str] = None
    patient_id: Optional[str] = None
    patient_age: Optional[int] = None
    diagnosis: Optional[str] = None
    diagnosis_code: Optional[str] = None
    specialty: Optional[str] = None
    provider_name: Optional[str] = None
    provider_id: Optional[str] = None
    service_date: Optional[str] = None
    amount: Optional[float] = None
    status: Optional[str] = None
    denial_reason: Optional[str] = None
    notes: Optional[str] = None
    similarity_score: Optional[float] = None
    fraud_result: Optional[Dict] = None


class Evidence(BaseModel):
    """Evidence item for answer."""
    claim_id: str
    reason: str


class QueryResponse(BaseModel):
    """Response model for query endpoint."""
    success: bool
    query: str
    answer: str
    evidence: List[Evidence]
    top_denial_reasons: List[str]
    claims: List[ClaimResult]
    filters_applied: Dict
    total_matches: int
    fraud_summary: Optional[Dict] = None
    processing_time_ms: float


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    index_loaded: bool
    index_size: int
    llm_available: bool
    timestamp: str


# =============================================================================
# APPLICATION SETUP
# =============================================================================

app = FastAPI(
    title="Claims Query Assistant API",
    description="RAG-powered API for querying insurance claims data",
    version="1.0.0",
)

# CORS middleware for Streamlit frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =============================================================================
# GLOBAL STATE
# =============================================================================

class AppState:
    """Application state container."""
    def __init__(self):
        self.index_builder: Optional[ClaimsIndexBuilder] = None
        self.llm_handler: Optional[LLMHandler] = None
        self.fraud_detector: Optional[FraudDetector] = None
        self.is_initialized: bool = False

state = AppState()


# =============================================================================
# INITIALIZATION
# =============================================================================

def initialize_app():
    """Initialize index, LLM, and fraud detector."""
    global state
    
    if state.is_initialized:
        return
    
    print("[*] Initializing Claims Query Assistant...")
    
    # Load index
    try:
        state.index_builder = ClaimsIndexBuilder()
        if (INDEX_DIR / "faiss.index").exists():
            state.index_builder.load(INDEX_DIR)
            print(f"[OK] Index loaded: {state.index_builder.index.ntotal} vectors")
        else:
            print("[WARN] Index not found. Run 'python index/build_index.py' first.")
    except Exception as e:
        print(f"[ERR] Failed to load index: {e}")
    
    # Initialize LLM handler
    try:
        state.llm_handler = LLMHandler()
        if state.llm_handler.is_available():
            print("[OK] LLM backend available")
        else:
            print("[WARN] LLM not available. Using fallback mode.")
    except Exception as e:
        print(f"[WARN] LLM initialization error: {e}")
    
    # Initialize fraud detector
    state.fraud_detector = FraudDetector()
    if state.index_builder and state.index_builder.metadata:
        state.fraud_detector.compute_statistics(state.index_builder.metadata)
        print(f"[OK] Fraud detector initialized with {len(state.index_builder.metadata)} claims")
    
    state.is_initialized = True
    print("[DONE] Initialization complete!")


@app.on_event("startup")
async def startup_event():
    """Initialize on startup."""
    initialize_app()


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def apply_metadata_filters(
    claims: List[Dict],
    filters: QueryFilters,
) -> List[Dict]:
    """
    Apply metadata filters to claims list.
    
    Args:
        claims: List of claim dictionaries
        filters: Parsed query filters
        
    Returns:
        Filtered claims list
    """
    filtered = claims
    
    # Filter by status
    if filters.status:
        filtered = [c for c in filtered if c.get('status', '').upper() == filters.status]
    
    # Filter by date range
    if filters.start_date or filters.end_date:
        date_filtered = []
        for c in filtered:
            try:
                date_str = c.get('service_date', '')
                if date_str:
                    claim_date = datetime.strptime(date_str[:10], '%Y-%m-%d')
                    
                    if filters.start_date and claim_date < filters.start_date:
                        continue
                    if filters.end_date and claim_date > filters.end_date:
                        continue
                    
                    date_filtered.append(c)
            except (ValueError, TypeError):
                # Include claims with unparseable dates
                date_filtered.append(c)
        filtered = date_filtered
    
    # Filter by specialty
    if filters.specialty:
        specialty_lower = filters.specialty.lower()
        filtered = [c for c in filtered if specialty_lower in c.get('specialty', '').lower()]
    
    # Filter by diagnosis
    if filters.diagnoses:
        diagnosis_filtered = []
        for c in filtered:
            claim_diagnosis = c.get('diagnosis', '').lower()
            if any(d.lower() in claim_diagnosis for d in filters.diagnoses):
                diagnosis_filtered.append(c)
        if diagnosis_filtered:  # Only apply if matches found
            filtered = diagnosis_filtered
    
    # Filter by amount
    if filters.min_amount is not None:
        filtered = [c for c in filtered if c.get('amount', 0) >= filters.min_amount]
    if filters.max_amount is not None:
        filtered = [c for c in filtered if c.get('amount', 0) <= filters.max_amount]
    
    # Filter by age
    if filters.min_age is not None:
        filtered = [c for c in filtered if c.get('patient_age', 0) >= filters.min_age]
    if filters.max_age is not None:
        filtered = [c for c in filtered if c.get('patient_age', 0) <= filters.max_age]
    
    return filtered


def format_claim_result(claim: Dict, fraud_result: Optional[FraudResult] = None) -> ClaimResult:
    """Convert claim dict to ClaimResult model."""
    return ClaimResult(
        claim_id=claim.get('claim_id', 'N/A'),
        patient_name=claim.get('patient_name'),
        patient_id=claim.get('patient_id'),
        patient_age=claim.get('patient_age'),
        diagnosis=claim.get('diagnosis'),
        diagnosis_code=claim.get('diagnosis_code'),
        specialty=claim.get('specialty'),
        provider_name=claim.get('provider_name'),
        provider_id=claim.get('provider_id'),
        service_date=claim.get('service_date'),
        amount=claim.get('amount'),
        status=claim.get('status'),
        denial_reason=claim.get('denial_reason'),
        notes=claim.get('notes'),
        similarity_score=claim.get('similarity_score'),
        fraud_result=fraud_result.to_dict() if fraud_result else None,
    )


# =============================================================================
# ENDPOINTS
# =============================================================================

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        index_loaded=state.index_builder is not None and state.index_builder.index is not None,
        index_size=state.index_builder.index.ntotal if state.index_builder and state.index_builder.index else 0,
        llm_available=state.llm_handler is not None and state.llm_handler.is_available(),
        timestamp=datetime.now().isoformat(),
    )


@app.post("/query", response_model=QueryResponse)
async def query_claims(request: QueryRequest):
    """
    Main RAG query endpoint.
    
    Process flow:
    1. Parse query to extract filters
    2. Apply metadata filters
    3. Vector search for semantic matches
    4. Fraud detection on results
    5. LLM answer generation
    6. Return structured response
    """
    start_time = datetime.now()
    
    # Check if index is loaded
    if not state.index_builder or not state.index_builder.index:
        raise HTTPException(status_code=503, detail="Index not loaded. Run build_index.py first.")
    
    try:
        # Step 1: Parse query
        filters = parse_query(request.query)
        
        # Step 2: Get all metadata for filtering
        all_claims = state.index_builder.metadata
        
        # Step 3: Apply metadata filters first (for efficiency)
        if filters.has_filters():
            candidate_claims = apply_metadata_filters(all_claims, filters)
        else:
            candidate_claims = all_claims
        
        # Step 4: Vector search
        # For hybrid search: search within filtered candidates
        if candidate_claims:
            # Create filter function based on candidate claim IDs
            candidate_ids = set(c.get('claim_id') for c in candidate_claims)
            filter_fn = lambda c: c.get('claim_id') in candidate_ids
            
            search_results = state.index_builder.search(
                query=request.query,
                top_k=request.top_k * 2,  # Get extra for re-ranking
                filter_fn=filter_fn if filters.has_filters() else None,
            )
        else:
            # No candidates after filtering - do direct search
            search_results = state.index_builder.search(
                query=request.query,
                top_k=request.top_k,
            )
        
        # Take top_k after filtering/re-ranking
        top_results = search_results[:request.top_k]
        
        # Step 5: Fraud detection
        fraud_results = {}
        fraud_summary = None
        
        if request.include_fraud_check and state.fraud_detector:
            for claim in top_results:
                fraud_result = state.fraud_detector.analyze_claim(claim)
                fraud_results[claim.get('claim_id')] = fraud_result
            
            # Summarize fraud findings
            suspicious_count = sum(1 for r in fraud_results.values() if r.is_suspicious)
            fraud_summary = {
                "total_checked": len(fraud_results),
                "suspicious_count": suspicious_count,
                "statistics": state.fraud_detector.get_statistics_summary(),
            }
        
        # Step 6: Generate answer
        if request.use_llm and state.llm_handler and state.llm_handler.is_available():
            llm_response = state.llm_handler.generate_rag_answer(
                question=request.query,
                snippets=top_results,
            )
        else:
            # Fallback answer
            llm_response = generate_fallback_answer(
                question=request.query,
                claims=top_results,
                filters_applied=filters.to_dict(),
            )
        
        # Format results
        claim_results = [
            format_claim_result(c, fraud_results.get(c.get('claim_id')))
            for c in top_results
        ]
        
        # Calculate processing time
        processing_time = (datetime.now() - start_time).total_seconds() * 1000
        
        return QueryResponse(
            success=True,
            query=request.query,
            answer=llm_response.answer,
            evidence=[Evidence(claim_id=e['claim_id'], reason=e['reason']) for e in llm_response.evidence],
            top_denial_reasons=llm_response.top_denial_reasons,
            claims=claim_results,
            filters_applied=filters.to_dict(),
            total_matches=len(top_results),
            fraud_summary=fraud_summary,
            processing_time_ms=processing_time,
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Query processing error: {str(e)}")


@app.get("/claims/{claim_id}")
async def get_claim(claim_id: str):
    """Get a specific claim by ID."""
    if not state.index_builder or not state.index_builder.metadata:
        raise HTTPException(status_code=503, detail="Index not loaded")
    
    for claim in state.index_builder.metadata:
        if claim.get('claim_id') == claim_id:
            fraud_result = None
            if state.fraud_detector:
                fraud_result = state.fraud_detector.analyze_claim(claim)
            return format_claim_result(claim, fraud_result)
    
    raise HTTPException(status_code=404, detail=f"Claim {claim_id} not found")


@app.get("/claims")
async def list_claims(
    skip: int = Query(0, ge=0),
    limit: int = Query(20, ge=1, le=100),
    status: Optional[str] = None,
    specialty: Optional[str] = None,
):
    """List claims with pagination and basic filtering."""
    if not state.index_builder or not state.index_builder.metadata:
        raise HTTPException(status_code=503, detail="Index not loaded")
    
    claims = state.index_builder.metadata
    
    # Apply filters
    if status:
        claims = [c for c in claims if c.get('status', '').upper() == status.upper()]
    if specialty:
        claims = [c for c in claims if specialty.lower() in c.get('specialty', '').lower()]
    
    # Paginate
    total = len(claims)
    claims = claims[skip:skip + limit]
    
    return {
        "total": total,
        "skip": skip,
        "limit": limit,
        "claims": [format_claim_result(c) for c in claims],
    }


@app.get("/stats")
async def get_statistics():
    """Get dataset statistics."""
    if not state.index_builder or not state.index_builder.metadata:
        raise HTTPException(status_code=503, detail="Index not loaded")
    
    claims = state.index_builder.metadata
    
    # Compute statistics
    status_counts = {}
    specialty_counts = {}
    diagnosis_counts = {}
    denial_reasons = {}
    amounts = []
    
    for claim in claims:
        status = claim.get('status', 'UNKNOWN')
        status_counts[status] = status_counts.get(status, 0) + 1
        
        specialty = claim.get('specialty', 'Unknown')
        specialty_counts[specialty] = specialty_counts.get(specialty, 0) + 1
        
        diagnosis = claim.get('diagnosis', 'Unknown')
        diagnosis_counts[diagnosis] = diagnosis_counts.get(diagnosis, 0) + 1
        
        if claim.get('denial_reason'):
            reason = claim['denial_reason']
            denial_reasons[reason] = denial_reasons.get(reason, 0) + 1
        
        if claim.get('amount'):
            amounts.append(claim['amount'])
    
    # Sort and limit
    top_specialties = dict(sorted(specialty_counts.items(), key=lambda x: x[1], reverse=True)[:10])
    top_diagnoses = dict(sorted(diagnosis_counts.items(), key=lambda x: x[1], reverse=True)[:10])
    top_denial_reasons = dict(sorted(denial_reasons.items(), key=lambda x: x[1], reverse=True)[:10])
    
    return {
        "total_claims": len(claims),
        "status_distribution": status_counts,
        "top_specialties": top_specialties,
        "top_diagnoses": top_diagnoses,
        "top_denial_reasons": top_denial_reasons,
        "amount_stats": {
            "min": min(amounts) if amounts else 0,
            "max": max(amounts) if amounts else 0,
            "mean": sum(amounts) / len(amounts) if amounts else 0,
        },
        "fraud_stats": state.fraud_detector.get_statistics_summary() if state.fraud_detector else None,
    }


@app.post("/reload")
async def reload_index():
    """Reload the index from disk."""
    global state
    state.is_initialized = False
    initialize_app()
    return {"status": "reloaded", "index_size": state.index_builder.index.ntotal if state.index_builder and state.index_builder.index else 0}


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "backend.app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )
