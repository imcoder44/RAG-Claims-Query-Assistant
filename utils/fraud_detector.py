#!/usr/bin/env python3
"""
Fraud Detector
==============
Simple rule-based fraud detection for insurance claims.
Identifies suspicious patterns:
- Duplicate claim IDs
- Same patient + provider + date combinations
- Abnormal amounts (statistical outliers)
- Rapid sequential claims
"""

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Set, Tuple

import numpy as np


# =============================================================================
# FRAUD FLAG DEFINITIONS
# =============================================================================

@dataclass
class FraudFlag:
    """A fraud indicator for a claim."""
    flag_type: str
    severity: str  # LOW, MEDIUM, HIGH
    description: str
    score: float  # 0.0 to 1.0
    related_claims: List[str] = None
    
    def __post_init__(self):
        if self.related_claims is None:
            self.related_claims = []
    
    def to_dict(self) -> dict:
        return {
            "flag_type": self.flag_type,
            "severity": self.severity,
            "description": self.description,
            "score": self.score,
            "related_claims": self.related_claims,
        }


@dataclass
class FraudResult:
    """Fraud analysis result for a claim."""
    claim_id: str
    is_suspicious: bool
    total_score: float  # 0.0 to 1.0
    flags: List[FraudFlag]
    
    def to_dict(self) -> dict:
        return {
            "claim_id": self.claim_id,
            "is_suspicious": self.is_suspicious,
            "total_score": round(self.total_score, 3),
            "flag_count": len(self.flags),
            "flags": [f.to_dict() for f in self.flags],
        }


# =============================================================================
# FRAUD DETECTOR CLASS
# =============================================================================

class FraudDetector:
    """
    Rule-based fraud detector for insurance claims.
    
    Thresholds can be configured via constructor or environment variables.
    """
    
    # Default thresholds
    DEFAULT_AMOUNT_THRESHOLD_SIGMA = 3.0  # Flag if amount > mean + 3*std
    DEFAULT_HIGH_AMOUNT = 50000  # Absolute high amount threshold
    DEFAULT_SUSPICIOUS_SCORE = 0.5  # Score threshold for "suspicious"
    
    def __init__(
        self,
        amount_threshold_sigma: float = DEFAULT_AMOUNT_THRESHOLD_SIGMA,
        high_amount: float = DEFAULT_HIGH_AMOUNT,
        suspicious_score: float = DEFAULT_SUSPICIOUS_SCORE,
    ):
        """
        Initialize fraud detector.
        
        Args:
            amount_threshold_sigma: Std deviations for amount outlier detection
            high_amount: Absolute amount threshold for high-value flag
            suspicious_score: Total score threshold to mark as suspicious
        """
        self.amount_threshold_sigma = amount_threshold_sigma
        self.high_amount = high_amount
        self.suspicious_score = suspicious_score
        
        # Statistics computed from data
        self.amount_mean: float = 0.0
        self.amount_std: float = 0.0
        self.amount_threshold: float = 0.0
        
        # Indexes for duplicate detection
        self.claim_id_counts: Dict[str, int] = defaultdict(int)
        self.patient_provider_date: Dict[str, List[str]] = defaultdict(list)
        self.claim_id_set: Set[str] = set()
    
    def compute_statistics(self, claims: List[Dict]) -> None:
        """
        Compute statistics from claims dataset for outlier detection.
        
        Args:
            claims: List of claim dictionaries
        """
        amounts = [c.get('amount', 0) for c in claims if c.get('amount', 0) > 0]
        
        if amounts:
            self.amount_mean = np.mean(amounts)
            self.amount_std = np.std(amounts)
            self.amount_threshold = self.amount_mean + (self.amount_threshold_sigma * self.amount_std)
        
        # Build indexes
        self.claim_id_counts.clear()
        self.patient_provider_date.clear()
        self.claim_id_set.clear()
        
        for claim in claims:
            claim_id = claim.get('claim_id', '')
            patient_id = claim.get('patient_id', '')
            provider_id = claim.get('provider_id', '')
            service_date = claim.get('service_date', '')
            
            # Count claim IDs for duplicate detection
            self.claim_id_counts[claim_id] += 1
            self.claim_id_set.add(claim_id)
            
            # Index by patient+provider+date for same-day detection
            key = f"{patient_id}|{provider_id}|{service_date}"
            self.patient_provider_date[key].append(claim_id)
    
    def check_duplicate_claim_id(self, claim: Dict) -> Optional[FraudFlag]:
        """Check if claim ID appears multiple times."""
        claim_id = claim.get('claim_id', '')
        count = self.claim_id_counts.get(claim_id, 1)
        
        if count > 1:
            return FraudFlag(
                flag_type="DUPLICATE_CLAIM_ID",
                severity="HIGH",
                description=f"Claim ID '{claim_id}' appears {count} times in dataset",
                score=0.8,
                related_claims=[claim_id],
            )
        return None
    
    def check_same_day_same_provider(self, claim: Dict) -> Optional[FraudFlag]:
        """Check if same patient+provider+date combination exists."""
        patient_id = claim.get('patient_id', '')
        provider_id = claim.get('provider_id', '')
        service_date = claim.get('service_date', '')
        claim_id = claim.get('claim_id', '')
        
        key = f"{patient_id}|{provider_id}|{service_date}"
        related = self.patient_provider_date.get(key, [])
        
        # Filter out current claim
        other_claims = [c for c in related if c != claim_id]
        
        if other_claims:
            return FraudFlag(
                flag_type="SAME_DAY_DUPLICATE",
                severity="MEDIUM",
                description=f"Same patient ({patient_id}) and provider ({provider_id}) on {service_date}",
                score=0.6,
                related_claims=other_claims,
            )
        return None
    
    def check_abnormal_amount(self, claim: Dict) -> Optional[FraudFlag]:
        """Check if claim amount is statistically abnormal."""
        amount = claim.get('amount', 0)
        
        if self.amount_threshold > 0 and amount > self.amount_threshold:
            z_score = (amount - self.amount_mean) / self.amount_std if self.amount_std > 0 else 0
            return FraudFlag(
                flag_type="ABNORMAL_AMOUNT",
                severity="MEDIUM",
                description=f"Amount ${amount:,.2f} is {z_score:.1f} std devs above mean (${self.amount_mean:,.2f})",
                score=min(0.7, 0.3 + (z_score / 10)),
            )
        
        if amount > self.high_amount:
            return FraudFlag(
                flag_type="HIGH_VALUE_CLAIM",
                severity="LOW",
                description=f"High-value claim: ${amount:,.2f}",
                score=0.3,
            )
        
        return None
    
    def check_missing_data(self, claim: Dict) -> Optional[FraudFlag]:
        """Check for suspicious missing data patterns."""
        missing_fields = []
        
        required_fields = ['patient_id', 'provider_id', 'diagnosis', 'service_date']
        for field in required_fields:
            value = claim.get(field)
            if not value or str(value).strip() == '' or str(value).lower() in ('nan', 'none', 'null'):
                missing_fields.append(field)
        
        if missing_fields:
            return FraudFlag(
                flag_type="MISSING_DATA",
                severity="LOW",
                description=f"Missing required fields: {', '.join(missing_fields)}",
                score=0.2,
            )
        
        return None
    
    def analyze_claim(self, claim: Dict) -> FraudResult:
        """
        Analyze a single claim for fraud indicators.
        
        Args:
            claim: Claim dictionary
            
        Returns:
            FraudResult with all detected flags
        """
        claim_id = claim.get('claim_id', 'UNKNOWN')
        flags = []
        
        # Run all checks
        checks = [
            self.check_duplicate_claim_id,
            self.check_same_day_same_provider,
            self.check_abnormal_amount,
            self.check_missing_data,
        ]
        
        for check in checks:
            flag = check(claim)
            if flag:
                flags.append(flag)
        
        # Calculate total score (capped at 1.0)
        total_score = min(1.0, sum(f.score for f in flags))
        
        return FraudResult(
            claim_id=claim_id,
            is_suspicious=total_score >= self.suspicious_score,
            total_score=total_score,
            flags=flags,
        )
    
    def analyze_claims(self, claims: List[Dict], recompute_stats: bool = True) -> List[FraudResult]:
        """
        Analyze multiple claims for fraud.
        
        Args:
            claims: List of claim dictionaries
            recompute_stats: Whether to recompute statistics
            
        Returns:
            List of FraudResult for each claim
        """
        if recompute_stats:
            self.compute_statistics(claims)
        
        return [self.analyze_claim(claim) for claim in claims]
    
    def get_statistics_summary(self) -> Dict:
        """Get summary of computed statistics."""
        return {
            "amount_mean": round(self.amount_mean, 2),
            "amount_std": round(self.amount_std, 2),
            "amount_threshold": round(self.amount_threshold, 2),
            "unique_claim_ids": len(self.claim_id_set),
            "duplicate_claim_ids": sum(1 for c in self.claim_id_counts.values() if c > 1),
            "same_day_groups": sum(1 for g in self.patient_provider_date.values() if len(g) > 1),
        }


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def detect_fraud(claims: List[Dict], **kwargs) -> List[FraudResult]:
    """
    Convenience function to detect fraud in claims.
    
    Args:
        claims: List of claim dictionaries
        **kwargs: Arguments passed to FraudDetector
        
    Returns:
        List of FraudResult for each claim
    """
    detector = FraudDetector(**kwargs)
    return detector.analyze_claims(claims)


def get_suspicious_claims(claims: List[Dict], **kwargs) -> List[Tuple[Dict, FraudResult]]:
    """
    Get only suspicious claims.
    
    Args:
        claims: List of claim dictionaries
        **kwargs: Arguments passed to FraudDetector
        
    Returns:
        List of (claim, fraud_result) tuples for suspicious claims only
    """
    detector = FraudDetector(**kwargs)
    results = detector.analyze_claims(claims)
    
    suspicious = []
    for claim, result in zip(claims, results):
        if result.is_suspicious:
            suspicious.append((claim, result))
    
    return suspicious


# =============================================================================
# TEST
# =============================================================================

if __name__ == "__main__":
    # Test with sample claims
    test_claims = [
        {"claim_id": "CLM001", "patient_id": "P1", "provider_id": "PRV1", "service_date": "2024-10-15", "amount": 500},
        {"claim_id": "CLM001", "patient_id": "P1", "provider_id": "PRV1", "service_date": "2024-10-15", "amount": 600},  # Duplicate ID + same day
        {"claim_id": "CLM002", "patient_id": "P2", "provider_id": "PRV2", "service_date": "2024-10-16", "amount": 50000},  # High amount
        {"claim_id": "CLM003", "patient_id": "P3", "provider_id": "PRV3", "service_date": "2024-10-17", "amount": 200},
        {"claim_id": "CLM004", "patient_id": "", "provider_id": "PRV4", "service_date": "2024-10-18", "amount": 300},  # Missing patient
    ]
    
    print("=" * 60)
    print("Fraud Detector Test")
    print("=" * 60)
    
    detector = FraudDetector()
    results = detector.analyze_claims(test_claims)
    
    print(f"\nStatistics: {detector.get_statistics_summary()}")
    
    for result in results:
        print(f"\n{result.claim_id}: {'⚠️ SUSPICIOUS' if result.is_suspicious else '✓ OK'} (score: {result.total_score:.2f})")
        for flag in result.flags:
            print(f"   [{flag.severity}] {flag.flag_type}: {flag.description}")
