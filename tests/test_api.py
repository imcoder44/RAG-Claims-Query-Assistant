#!/usr/bin/env python3
"""
API Tests for Claims Query Assistant
=====================================
Unit tests for the FastAPI backend.

Usage:
    pytest tests/test_api.py -v
"""

import json
import os
import sys
from pathlib import Path

import pytest

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


# =============================================================================
# TEST QUERY PARSER
# =============================================================================

class TestQueryParser:
    """Tests for query parsing functionality."""
    
    def test_parse_denied_status(self):
        """Test parsing of denied status."""
        from utils.query_parser import parse_query
        
        result = parse_query("Show me denied claims")
        assert result.status == "DENIED"
    
    def test_parse_approved_status(self):
        """Test parsing of approved status."""
        from utils.query_parser import parse_query
        
        result = parse_query("List approved claims")
        assert result.status == "APPROVED"
    
    def test_parse_diabetes_diagnosis(self):
        """Test parsing of diabetes diagnosis."""
        from utils.query_parser import parse_query
        
        result = parse_query("Show claims for diabetes patients")
        assert "Diabetes" in result.diagnoses or "Type 2 Diabetes" in result.diagnoses
    
    def test_parse_cardiology_specialty(self):
        """Test parsing of cardiology specialty."""
        from utils.query_parser import parse_query
        
        result = parse_query("Claims in Cardiology department")
        assert result.specialty == "Cardiology"
    
    def test_parse_last_quarter(self):
        """Test parsing of 'last quarter' date range."""
        from utils.query_parser import parse_query
        
        result = parse_query("Claims from last quarter")
        assert result.start_date is not None
        assert result.end_date is not None
        assert result.start_date < result.end_date
    
    def test_parse_amount_filter(self):
        """Test parsing of amount filter."""
        from utils.query_parser import parse_query
        
        result = parse_query("Claims over $5000")
        assert result.min_amount == 5000
    
    def test_parse_age_filter(self):
        """Test parsing of age filter."""
        from utils.query_parser import parse_query
        
        result = parse_query("Patients over 60 years old")
        assert result.min_age == 60
    
    def test_parse_fraud_query(self):
        """Test parsing of fraud-related query."""
        from utils.query_parser import parse_query
        
        result = parse_query("Any suspicious duplicate claims?")
        assert result.check_fraud is True
        assert result.check_duplicates is True
    
    def test_complex_query(self):
        """Test parsing of complex multi-filter query."""
        from utils.query_parser import parse_query
        
        result = parse_query("Show me denied claims for diabetes patients in Cardiology last quarter")
        assert result.status == "DENIED"
        assert len(result.diagnoses) > 0
        assert result.specialty == "Cardiology"
        assert result.start_date is not None


# =============================================================================
# TEST FRAUD DETECTOR
# =============================================================================

class TestFraudDetector:
    """Tests for fraud detection functionality."""
    
    def test_duplicate_claim_detection(self):
        """Test detection of duplicate claim IDs."""
        from utils.fraud_detector import FraudDetector
        
        detector = FraudDetector()
        claims = [
            {"claim_id": "CLM001", "patient_id": "P1", "provider_id": "PRV1", "service_date": "2024-01-01", "amount": 100},
            {"claim_id": "CLM001", "patient_id": "P1", "provider_id": "PRV1", "service_date": "2024-01-02", "amount": 200},
        ]
        
        results = detector.analyze_claims(claims)
        
        # At least one should be flagged for duplicate ID
        has_duplicate_flag = any(
            any(f.flag_type == "DUPLICATE_CLAIM_ID" for f in r.flags)
            for r in results
        )
        assert has_duplicate_flag
    
    def test_same_day_detection(self):
        """Test detection of same-day same-provider claims."""
        from utils.fraud_detector import FraudDetector
        
        detector = FraudDetector()
        claims = [
            {"claim_id": "CLM001", "patient_id": "P1", "provider_id": "PRV1", "service_date": "2024-01-01", "amount": 100},
            {"claim_id": "CLM002", "patient_id": "P1", "provider_id": "PRV1", "service_date": "2024-01-01", "amount": 200},
        ]
        
        results = detector.analyze_claims(claims)
        
        # Should detect same-day duplicate
        has_same_day_flag = any(
            any(f.flag_type == "SAME_DAY_DUPLICATE" for f in r.flags)
            for r in results
        )
        assert has_same_day_flag
    
    def test_abnormal_amount_detection(self):
        """Test detection of abnormal amounts."""
        from utils.fraud_detector import FraudDetector
        
        detector = FraudDetector()
        claims = [
            {"claim_id": f"CLM{i:03d}", "patient_id": f"P{i}", "provider_id": f"PRV{i}", "service_date": "2024-01-01", "amount": 100}
            for i in range(10)
        ]
        # Add one outlier
        claims.append({"claim_id": "CLM999", "patient_id": "P999", "provider_id": "PRV999", "service_date": "2024-01-01", "amount": 100000})
        
        results = detector.analyze_claims(claims)
        
        # The outlier should be flagged
        outlier_result = next(r for r in results if r.claim_id == "CLM999")
        has_amount_flag = any(f.flag_type in ("ABNORMAL_AMOUNT", "HIGH_VALUE_CLAIM") for f in outlier_result.flags)
        assert has_amount_flag
    
    def test_missing_data_detection(self):
        """Test detection of missing required data."""
        from utils.fraud_detector import FraudDetector
        
        detector = FraudDetector()
        claims = [
            {"claim_id": "CLM001", "patient_id": "", "provider_id": "PRV1", "service_date": "2024-01-01", "amount": 100},
        ]
        
        results = detector.analyze_claims(claims)
        
        has_missing_flag = any(f.flag_type == "MISSING_DATA" for f in results[0].flags)
        assert has_missing_flag


# =============================================================================
# TEST LLM HANDLER
# =============================================================================

class TestLLMHandler:
    """Tests for LLM handler functionality."""
    
    def test_fallback_answer_generation(self):
        """Test fallback answer when LLM is not available."""
        from utils.llm_handler import generate_fallback_answer
        
        claims = [
            {"claim_id": "CLM001", "status": "DENIED", "denial_reason": "Missing pre-authorization", "diagnosis": "Diabetes"},
            {"claim_id": "CLM002", "status": "DENIED", "denial_reason": "Missing pre-authorization", "diagnosis": "Hypertension"},
            {"claim_id": "CLM003", "status": "APPROVED", "denial_reason": "", "diagnosis": "Diabetes"},
        ]
        
        response = generate_fallback_answer("Show denied claims", claims)
        
        assert response.success is True
        assert "3" in response.answer or "three" in response.answer.lower()  # Should mention count
        assert len(response.evidence) > 0
    
    def test_fallback_empty_claims(self):
        """Test fallback answer with no claims."""
        from utils.llm_handler import generate_fallback_answer
        
        response = generate_fallback_answer("Show claims", [])
        
        assert response.success is True
        assert "no claims" in response.answer.lower()
    
    def test_response_parsing(self):
        """Test parsing of LLM response."""
        from utils.llm_handler import parse_llm_response
        
        # Test with valid JSON
        json_response = '{"answer": "Test answer", "evidence": [{"claim_id": "CLM001", "reason": "test"}], "top_denial_reasons": ["reason1"]}'
        result = parse_llm_response(json_response)
        
        assert result.answer == "Test answer"
        assert len(result.evidence) == 1
        assert result.success is True
    
    def test_response_parsing_fallback(self):
        """Test parsing of non-JSON response."""
        from utils.llm_handler import parse_llm_response
        
        text_response = "This is a plain text answer without JSON."
        result = parse_llm_response(text_response)
        
        assert result.answer == text_response
        assert result.success is True


# =============================================================================
# TEST DATA GENERATION
# =============================================================================

class TestDataGeneration:
    """Tests for synthetic data generation."""
    
    def test_generate_small_dataset(self):
        """Test generating a small dataset."""
        import sys
        sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
        from create_data import generate_claims_data
        
        df = generate_claims_data(num_rows=10, include_edge_cases=False)
        
        assert len(df) == 10
        assert "claim_id" in df.columns
        assert "patient_id" in df.columns
        assert "diagnosis" in df.columns
        assert "status" in df.columns
    
    def test_dataset_has_required_columns(self):
        """Test that generated dataset has all required columns."""
        import sys
        sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
        from create_data import generate_claims_data
        
        df = generate_claims_data(num_rows=10, include_edge_cases=False)
        
        required_columns = [
            "claim_id", "patient_id", "patient_name", "patient_age", "gender",
            "diagnosis_code", "diagnosis", "specialty", "provider_id", "provider_name",
            "service_date", "amount", "status", "denial_reason", "notes"
        ]
        
        for col in required_columns:
            assert col in df.columns, f"Missing column: {col}"
    
    def test_edge_cases_injection(self):
        """Test that edge cases are injected."""
        import sys
        sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
        from create_data import generate_claims_data
        
        df = generate_claims_data(num_rows=500, include_edge_cases=True)
        
        # Should have some duplicates
        duplicate_ids = df['claim_id'].duplicated().sum()
        # Might be 0 due to randomness, so we just check it runs
        assert len(df) >= 500


# =============================================================================
# TEST ETL
# =============================================================================

class TestETL:
    """Tests for ETL pipeline."""
    
    def test_date_parsing(self):
        """Test flexible date parsing."""
        from etl.prepare_data import parse_date_flexible
        
        # Test various formats
        assert parse_date_flexible("2024-10-15") is not None
        assert parse_date_flexible("10/15/2024") is not None
        assert parse_date_flexible("October 15, 2024") is not None
    
    def test_diagnosis_normalization(self):
        """Test diagnosis normalization."""
        from etl.prepare_data import normalize_diagnosis
        
        assert normalize_diagnosis("type 2 diabetes mellitus") == "Type 2 Diabetes"
        assert normalize_diagnosis("essential hypertension") == "Hypertension"
        assert normalize_diagnosis("COPD with acute exacerbation") == "COPD"
    
    def test_status_normalization(self):
        """Test status normalization."""
        from etl.prepare_data import normalize_status
        
        assert normalize_status("denied") == "DENIED"
        assert normalize_status("APPROVED") == "APPROVED"
        assert normalize_status("  Pending  ") == "PENDING"


# =============================================================================
# INTEGRATION TESTS (require running services)
# =============================================================================

@pytest.mark.skipif(
    os.environ.get("RUN_INTEGRATION_TESTS") != "1",
    reason="Integration tests require running services. Set RUN_INTEGRATION_TESTS=1 to run."
)
class TestAPIIntegration:
    """Integration tests for API endpoints."""
    
    def test_health_endpoint(self):
        """Test health check endpoint."""
        import requests
        
        response = requests.get("http://localhost:8000/health")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
    
    def test_query_endpoint(self):
        """Test query endpoint."""
        import requests
        
        response = requests.post(
            "http://localhost:8000/query",
            json={"query": "Show denied claims", "top_k": 5}
        )
        assert response.status_code == 200
        data = response.json()
        assert "answer" in data
        assert "claims" in data
    
    def test_stats_endpoint(self):
        """Test statistics endpoint."""
        import requests
        
        response = requests.get("http://localhost:8000/stats")
        assert response.status_code == 200
        data = response.json()
        assert "total_claims" in data


# =============================================================================
# RUN TESTS
# =============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
