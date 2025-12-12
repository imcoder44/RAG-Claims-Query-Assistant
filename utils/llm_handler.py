#!/usr/bin/env python3
"""
Local LLM Handler
=================
Wrapper for local LLM inference using GPT4All or llama-cpp-python.
Provides a unified interface for generating answers from retrieved context.

CPU-optimized with configurable parameters for memory/speed tradeoffs.
"""

import json
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Union

# Try to import LLM libraries
GPT4ALL_AVAILABLE = False
LLAMACPP_AVAILABLE = False

try:
    from gpt4all import GPT4All
    GPT4ALL_AVAILABLE = True
except ImportError:
    pass

try:
    from llama_cpp import Llama
    LLAMACPP_AVAILABLE = True
except ImportError:
    pass


# =============================================================================
# CONFIGURATION
# =============================================================================

# Default model settings
DEFAULT_GPT4ALL_MODEL = "orca-mini-3b-gguf2-q4_0.gguf"  # Small, fast, CPU-friendly
DEFAULT_MAX_TOKENS = 512
DEFAULT_TEMPERATURE = 0.7
DEFAULT_TOP_P = 0.9
DEFAULT_N_THREADS = 0  # 0 = auto-detect


# =============================================================================
# PROMPT TEMPLATES
# =============================================================================

RAG_PROMPT_TEMPLATE = """You are a claims assistant. Use only the following claim snippets to answer the user's question. Each snippet is labeled with CLAIM_ID. Do not invent facts or claim content beyond these snippets. Answer briefly (2-4 sentences), then list the supporting claim_ids and the top denial reasons observed.

USER QUESTION: {question}

SNIPPETS:
{snippets}

Respond in this exact JSON format:
{{
  "answer": "Your 2-4 sentence answer here",
  "evidence": [
    {{"claim_id": "CLM001", "reason": "relevant denial reason or key fact"}},
    {{"claim_id": "CLM002", "reason": "relevant denial reason or key fact"}}
  ],
  "top_denial_reasons": ["reason1", "reason2"]
}}

JSON Response:"""


SIMPLE_ANSWER_TEMPLATE = """Based on the following insurance claims data, answer the question concisely.

Question: {question}

Claims Data:
{snippets}

Answer (2-4 sentences):"""


# =============================================================================
# RESPONSE PARSING
# =============================================================================

@dataclass
class LLMResponse:
    """Structured response from LLM."""
    answer: str
    evidence: List[Dict[str, str]]
    top_denial_reasons: List[str]
    raw_response: str
    success: bool
    error: Optional[str] = None
    
    def to_dict(self) -> Dict:
        return {
            "answer": self.answer,
            "evidence": self.evidence,
            "top_denial_reasons": self.top_denial_reasons,
            "raw_response": self.raw_response,
            "success": self.success,
            "error": self.error,
        }


def parse_llm_response(text: str) -> LLMResponse:
    """
    Parse LLM response, attempting to extract JSON structure.
    Falls back to treating entire response as answer if JSON parsing fails.
    
    Args:
        text: Raw LLM output
        
    Returns:
        Parsed LLMResponse
    """
    text = text.strip()
    
    # Try to extract JSON from response
    json_match = re.search(r'\{[\s\S]*\}', text)
    
    if json_match:
        try:
            data = json.loads(json_match.group())
            return LLMResponse(
                answer=data.get('answer', text),
                evidence=data.get('evidence', []),
                top_denial_reasons=data.get('top_denial_reasons', []),
                raw_response=text,
                success=True,
            )
        except json.JSONDecodeError:
            pass
    
    # Fallback: treat entire response as answer
    return LLMResponse(
        answer=text,
        evidence=[],
        top_denial_reasons=[],
        raw_response=text,
        success=True,
    )


# =============================================================================
# LLM HANDLER CLASS
# =============================================================================

class LLMHandler:
    """
    Unified handler for local LLM inference.
    Supports GPT4All and llama-cpp-python backends.
    """
    
    def __init__(
        self,
        model_name: str = None,
        backend: str = "auto",
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = DEFAULT_TEMPERATURE,
        top_p: float = DEFAULT_TOP_P,
        n_threads: int = DEFAULT_N_THREADS,
        model_path: str = None,
    ):
        """
        Initialize LLM handler.
        
        Args:
            model_name: Model name for GPT4All or filename for llama.cpp
            backend: "gpt4all", "llamacpp", or "auto"
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Top-p sampling parameter
            n_threads: CPU threads (0=auto)
            model_path: Full path to model file (for llama.cpp)
        """
        self.model_name = model_name or DEFAULT_GPT4ALL_MODEL
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.n_threads = n_threads
        self.model_path = model_path
        
        self.model = None
        self.backend = None
        self.is_loaded = False
        
        # Determine backend
        if backend == "auto":
            if GPT4ALL_AVAILABLE:
                self.backend = "gpt4all"
            elif LLAMACPP_AVAILABLE:
                self.backend = "llamacpp"
            else:
                self.backend = None
        else:
            self.backend = backend
    
    def is_available(self) -> bool:
        """Check if LLM backend is available."""
        if self.backend == "gpt4all":
            return GPT4ALL_AVAILABLE
        elif self.backend == "llamacpp":
            return LLAMACPP_AVAILABLE
        return False
    
    def load_model(self) -> bool:
        """
        Load the LLM model into memory.
        
        Returns:
            True if successful, False otherwise
        """
        if self.is_loaded:
            return True
        
        if not self.is_available():
            print("⚠️  No LLM backend available. Install gpt4all or llama-cpp-python.")
            return False
        
        try:
            if self.backend == "gpt4all":
                print(f"📥 Loading GPT4All model: {self.model_name}")
                print("   (This may take a moment on first run as model downloads...)")
                self.model = GPT4All(self.model_name, allow_download=True)
                self.is_loaded = True
                print("✅ Model loaded successfully!")
                return True
            
            elif self.backend == "llamacpp":
                path = self.model_path or self.model_name
                print(f"📥 Loading llama.cpp model: {path}")
                self.model = Llama(
                    model_path=path,
                    n_threads=self.n_threads if self.n_threads > 0 else None,
                    n_ctx=2048,
                    verbose=False,
                )
                self.is_loaded = True
                print("✅ Model loaded successfully!")
                return True
                
        except Exception as e:
            print(f"❌ Failed to load model: {e}")
            return False
        
        return False
    
    def generate(
        self,
        prompt: str,
        max_tokens: int = None,
        temperature: float = None,
    ) -> str:
        """
        Generate text from prompt.
        
        Args:
            prompt: Input prompt
            max_tokens: Override default max tokens
            temperature: Override default temperature
            
        Returns:
            Generated text
        """
        if not self.is_loaded:
            if not self.load_model():
                return ""
        
        max_tokens = max_tokens or self.max_tokens
        temperature = temperature or self.temperature
        
        try:
            if self.backend == "gpt4all":
                response = self.model.generate(
                    prompt,
                    max_tokens=max_tokens,
                    temp=temperature,
                    top_p=self.top_p,
                )
                return response
            
            elif self.backend == "llamacpp":
                response = self.model(
                    prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=self.top_p,
                )
                return response['choices'][0]['text']
                
        except Exception as e:
            print(f"❌ Generation error: {e}")
            return ""
        
        return ""
    
    def generate_rag_answer(
        self,
        question: str,
        snippets: List[Dict],
        use_simple_template: bool = False,
    ) -> LLMResponse:
        """
        Generate answer using RAG prompt template.
        
        Args:
            question: User's question
            snippets: List of claim snippets with claim_id and text
            use_simple_template: Use simpler non-JSON template
            
        Returns:
            Parsed LLMResponse
        """
        # Format snippets
        formatted_snippets = []
        for i, snippet in enumerate(snippets, 1):
            claim_id = snippet.get('claim_id', f'CLAIM_{i}')
            text = snippet.get('document_text', snippet.get('text', str(snippet)))
            formatted_snippets.append(f"{i}) [{claim_id}] {text}")
        
        snippets_text = "\n".join(formatted_snippets)
        
        # Choose template
        if use_simple_template:
            prompt = SIMPLE_ANSWER_TEMPLATE.format(
                question=question,
                snippets=snippets_text,
            )
        else:
            prompt = RAG_PROMPT_TEMPLATE.format(
                question=question,
                snippets=snippets_text,
            )
        
        # Generate response
        raw_response = self.generate(prompt)
        
        if not raw_response:
            return LLMResponse(
                answer="Unable to generate answer. Please check model configuration.",
                evidence=[],
                top_denial_reasons=[],
                raw_response="",
                success=False,
                error="Generation failed",
            )
        
        # Parse response
        return parse_llm_response(raw_response)


# =============================================================================
# FALLBACK ANSWER GENERATOR
# =============================================================================

def generate_fallback_answer(
    question: str,
    claims: List[Dict],
    filters_applied: Dict = None,
) -> LLMResponse:
    """
    Generate a structured answer without LLM when model is unavailable.
    Uses rule-based summarization.
    
    Args:
        question: User's question
        claims: Retrieved claims
        filters_applied: Filters that were applied to the query
        
    Returns:
        Fallback LLMResponse
    """
    if not claims:
        return LLMResponse(
            answer="No claims found matching your query.",
            evidence=[],
            top_denial_reasons=[],
            raw_response="[Fallback mode - no LLM]",
            success=True,
        )
    
    # Count statuses
    status_counts = {}
    denial_reasons = {}
    
    for claim in claims:
        status = claim.get('status', 'UNKNOWN')
        status_counts[status] = status_counts.get(status, 0) + 1
        
        reason = claim.get('denial_reason', '')
        if reason:
            denial_reasons[reason] = denial_reasons.get(reason, 0) + 1
    
    # Build answer
    total = len(claims)
    parts = [f"Found {total} claims matching your query."]
    
    if 'DENIED' in status_counts:
        parts.append(f"{status_counts['DENIED']} are denied.")
    if 'APPROVED' in status_counts:
        parts.append(f"{status_counts['APPROVED']} are approved.")
    if 'PENDING' in status_counts:
        parts.append(f"{status_counts['PENDING']} are pending.")
    
    # Top denial reasons
    sorted_reasons = sorted(denial_reasons.items(), key=lambda x: x[1], reverse=True)
    top_reasons = [r[0] for r in sorted_reasons[:3]]
    
    if top_reasons:
        parts.append(f"Top denial reasons: {', '.join(top_reasons)}.")
    
    # Evidence
    evidence = []
    for claim in claims[:5]:  # Top 5
        evidence.append({
            "claim_id": claim.get('claim_id', 'N/A'),
            "reason": claim.get('denial_reason', claim.get('status', 'N/A')),
        })
    
    return LLMResponse(
        answer=" ".join(parts),
        evidence=evidence,
        top_denial_reasons=top_reasons,
        raw_response="[Fallback mode - no LLM]",
        success=True,
    )


# =============================================================================
# SINGLETON INSTANCE
# =============================================================================

_llm_handler: Optional[LLMHandler] = None


def get_llm_handler(**kwargs) -> LLMHandler:
    """Get or create LLM handler singleton."""
    global _llm_handler
    if _llm_handler is None:
        _llm_handler = LLMHandler(**kwargs)
    return _llm_handler


# =============================================================================
# TEST
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("LLM Handler Test")
    print("=" * 60)
    
    print(f"\nGPT4All available: {GPT4ALL_AVAILABLE}")
    print(f"llama.cpp available: {LLAMACPP_AVAILABLE}")
    
    if not GPT4ALL_AVAILABLE and not LLAMACPP_AVAILABLE:
        print("\n⚠️  No LLM backend installed.")
        print("Install with: pip install gpt4all")
        print("\nTesting fallback mode...")
        
        test_claims = [
            {"claim_id": "CLM001", "status": "DENIED", "denial_reason": "Missing pre-authorization", "diagnosis": "Diabetes"},
            {"claim_id": "CLM002", "status": "DENIED", "denial_reason": "Missing pre-authorization", "diagnosis": "Hypertension"},
            {"claim_id": "CLM003", "status": "APPROVED", "denial_reason": "", "diagnosis": "Diabetes"},
        ]
        
        response = generate_fallback_answer("Show denied diabetes claims", test_claims)
        print(f"\nFallback Answer: {response.answer}")
        print(f"Evidence: {response.evidence}")
        print(f"Top Reasons: {response.top_denial_reasons}")
    else:
        print("\n✅ LLM backend available. Testing generation...")
        
        handler = LLMHandler()
        
        test_snippets = [
            {"claim_id": "CLM001", "document_text": "Claim CLM001 | Patient: John Doe | Diagnosis: Type 2 Diabetes | Status: DENIED | Reason: Missing pre-authorization"},
            {"claim_id": "CLM002", "document_text": "Claim CLM002 | Patient: Jane Smith | Diagnosis: Type 2 Diabetes | Status: DENIED | Reason: Service not covered"},
        ]
        
        response = handler.generate_rag_answer(
            "What are the denied diabetes claims?",
            test_snippets,
        )
        
        print(f"\nAnswer: {response.answer}")
        print(f"Evidence: {response.evidence}")
        print(f"Success: {response.success}")
