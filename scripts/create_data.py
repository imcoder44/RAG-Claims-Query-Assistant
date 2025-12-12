#!/usr/bin/env python3
"""
Synthetic Claims Data Generator
===============================
Generates realistic insurance claims data for testing the RAG system.
Includes controlled edge cases for fraud detection testing.

Usage:
    python scripts/create_data.py --rows 1000
    python scripts/create_data.py --rows 5000 --output data/claims_5k.csv
"""

import argparse
import random
import string
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional
import pandas as pd
from faker import Faker

# Initialize Faker with seed for reproducibility
fake = Faker()
Faker.seed(42)
random.seed(42)

# =============================================================================
# DOMAIN-SPECIFIC DATA
# =============================================================================

# ICD-10-like diagnosis codes and descriptions
DIAGNOSES = [
    ("E11.9", "Type 2 Diabetes Mellitus"),
    ("E11.65", "Type 2 Diabetes with Hyperglycemia"),
    ("I10", "Essential Hypertension"),
    ("I25.10", "Coronary Artery Disease"),
    ("I50.9", "Heart Failure"),
    ("J44.1", "COPD with Acute Exacerbation"),
    ("J18.9", "Pneumonia"),
    ("M54.5", "Low Back Pain"),
    ("M17.11", "Osteoarthritis of Knee"),
    ("K21.0", "GERD with Esophagitis"),
    ("F32.1", "Major Depressive Disorder"),
    ("F41.1", "Generalized Anxiety Disorder"),
    ("G43.909", "Migraine"),
    ("N18.3", "Chronic Kidney Disease Stage 3"),
    ("C50.919", "Breast Cancer"),
    ("Z96.1", "Presence of Cardiac Pacemaker"),
    ("R10.9", "Abdominal Pain"),
    ("E78.5", "Hyperlipidemia"),
    ("J06.9", "Upper Respiratory Infection"),
    ("L40.0", "Psoriasis"),
]

# Medical specialties
SPECIALTIES = [
    "Cardiology",
    "Endocrinology", 
    "Pulmonology",
    "Orthopedics",
    "Gastroenterology",
    "Psychiatry",
    "Neurology",
    "Nephrology",
    "Oncology",
    "Primary Care",
    "Emergency Medicine",
    "Dermatology",
    "Rheumatology",
    "Internal Medicine",
]

# Claim statuses
STATUSES = ["APPROVED", "DENIED", "PENDING"]
STATUS_WEIGHTS = [0.55, 0.35, 0.10]  # Weighted distribution

# Denial reasons
DENIAL_REASONS = [
    "Missing pre-authorization",
    "Service not covered under plan",
    "Out-of-network provider",
    "Maximum benefit limit reached",
    "Duplicate claim submission",
    "Incomplete documentation",
    "Non-covered diagnosis",
    "Timely filing limit exceeded",
    "Member not eligible on date of service",
    "Experimental or investigational treatment",
    "Coordination of benefits issue",
    "Medical necessity not established",
    "Prior authorization expired",
    "Incorrect procedure code",
    "Service bundled with another procedure",
]

# Notes templates for realistic claim notes
NOTES_TEMPLATES = [
    "Patient presented with {symptom}. {treatment} administered.",
    "Follow-up visit for {diagnosis}. Condition {status}.",
    "Emergency visit - {symptom}. {treatment} performed.",
    "Routine check-up. Labs ordered for {diagnosis} monitoring.",
    "Specialist referral from PCP. Evaluated for {symptom}.",
    "Pre-operative evaluation for {treatment}.",
    "Post-surgical follow-up. Recovery {status}.",
    "Medication adjustment for {diagnosis}. Patient reports {symptom}.",
    "Annual wellness visit. Screening for {diagnosis}.",
    "Urgent care visit. {symptom} resolved with {treatment}.",
]

SYMPTOMS = [
    "chest pain", "shortness of breath", "fatigue", "dizziness",
    "joint pain", "headache", "nausea", "abdominal pain",
    "fever", "cough", "weight loss", "swelling",
]

TREATMENTS = [
    "medication prescribed", "physical therapy recommended",
    "blood work", "imaging studies", "surgical consultation",
    "IV fluids", "observation", "biopsy", "injection therapy",
]

CONDITION_STATUS = [
    "stable", "improving", "worsening", "unchanged", "resolved",
]


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def generate_claim_id(index: int, include_duplicates: bool = False) -> str:
    """Generate unique claim ID with optional duplicates for testing."""
    if include_duplicates and random.random() < 0.02:  # 2% duplicate rate
        # Return a previous claim ID to simulate duplicates
        dup_index = random.randint(max(0, index - 100), max(0, index - 1))
        return f"CLM{dup_index:06d}"
    return f"CLM{index:06d}"


def generate_patient_id() -> str:
    """Generate patient ID."""
    return f"PAT{random.randint(10000, 99999)}"


def generate_provider_id() -> str:
    """Generate provider ID."""
    return f"PRV{random.randint(1000, 9999)}"


def generate_service_date(start_date: datetime, end_date: datetime) -> str:
    """Generate random service date with occasional format inconsistencies."""
    date = fake.date_between(start_date=start_date, end_date=end_date)
    
    # Introduce format variations (10% of the time) for ETL testing
    if random.random() < 0.10:
        formats = [
            "%m/%d/%Y",      # 12/25/2024
            "%d-%m-%Y",      # 25-12-2024
            "%Y/%m/%d",      # 2024/12/25
            "%B %d, %Y",     # December 25, 2024
        ]
        return date.strftime(random.choice(formats))
    
    return date.strftime("%Y-%m-%d")  # Standard ISO format


def generate_amount(diagnosis_code: str) -> float:
    """Generate realistic claim amount based on diagnosis type."""
    # Base amounts by category
    if diagnosis_code.startswith("C"):  # Cancer
        base = random.uniform(5000, 50000)
    elif diagnosis_code.startswith("I"):  # Cardiovascular
        base = random.uniform(1000, 25000)
    elif diagnosis_code.startswith("Z"):  # Procedures
        base = random.uniform(500, 15000)
    elif diagnosis_code.startswith("E"):  # Endocrine/Metabolic
        base = random.uniform(100, 2000)
    else:
        base = random.uniform(75, 3000)
    
    # Add some random variation
    amount = base * random.uniform(0.8, 1.2)
    
    # Inject abnormal amounts (1% of claims) for fraud testing
    if random.random() < 0.01:
        amount *= random.uniform(5, 20)  # Abnormally high
    
    return round(amount, 2)


def generate_notes(diagnosis_desc: str) -> str:
    """Generate realistic clinical notes."""
    template = random.choice(NOTES_TEMPLATES)
    return template.format(
        diagnosis=diagnosis_desc,
        symptom=random.choice(SYMPTOMS),
        treatment=random.choice(TREATMENTS),
        status=random.choice(CONDITION_STATUS),
    )


def generate_zip_code() -> Optional[str]:
    """Generate ZIP code with occasional missing values."""
    if random.random() < 0.03:  # 3% missing
        return None
    return fake.zipcode()


# =============================================================================
# MAIN DATA GENERATOR
# =============================================================================

def generate_claims_data(
    num_rows: int,
    start_date: Optional[datetime] = None,
    end_date: Optional[datetime] = None,
    include_edge_cases: bool = True,
) -> pd.DataFrame:
    """
    Generate synthetic insurance claims dataset.
    
    Args:
        num_rows: Number of claim records to generate
        start_date: Earliest service date (default: 1 year ago)
        end_date: Latest service date (default: today)
        include_edge_cases: Whether to inject edge cases for testing
    
    Returns:
        DataFrame with synthetic claims data
    """
    if start_date is None:
        start_date = datetime.now() - timedelta(days=365)
    if end_date is None:
        end_date = datetime.now()
    
    print(f"🏥 Generating {num_rows} synthetic insurance claims...")
    print(f"📅 Date range: {start_date.date()} to {end_date.date()}")
    
    claims = []
    
    # Track for creating same-day duplicates (fraud testing)
    same_day_pairs = []
    
    for i in range(num_rows):
        # Basic identifiers
        claim_id = generate_claim_id(i, include_duplicates=include_edge_cases)
        patient_id = generate_patient_id()
        provider_id = generate_provider_id()
        
        # Patient demographics
        patient_name = fake.name()
        patient_age = random.randint(18, 95)
        gender = random.choice(["M", "F", "Other"])
        zip_code = generate_zip_code()
        
        # Clinical information
        diagnosis_code, diagnosis_desc = random.choice(DIAGNOSES)
        specialty = random.choice(SPECIALTIES)
        
        # Match specialty to diagnosis for realism (sometimes)
        if "Diabetes" in diagnosis_desc and random.random() < 0.7:
            specialty = "Endocrinology"
        elif "Heart" in diagnosis_desc or "Coronary" in diagnosis_desc:
            if random.random() < 0.7:
                specialty = "Cardiology"
        elif "COPD" in diagnosis_desc or "Pneumonia" in diagnosis_desc:
            if random.random() < 0.7:
                specialty = "Pulmonology"
        
        # Service details
        service_date = generate_service_date(start_date, end_date)
        amount = generate_amount(diagnosis_code)
        
        # Claim status and denial reason
        status = random.choices(STATUSES, weights=STATUS_WEIGHTS)[0]
        denial_reason = ""
        if status == "DENIED":
            denial_reason = random.choice(DENIAL_REASONS)
        
        # Clinical notes
        notes = generate_notes(diagnosis_desc)
        
        # Provider name
        provider_name = f"Dr. {fake.last_name()}"
        
        claim = {
            "claim_id": claim_id,
            "patient_id": patient_id,
            "patient_name": patient_name,
            "patient_age": patient_age,
            "gender": gender,
            "zip_code": zip_code,
            "diagnosis_code": diagnosis_code,
            "diagnosis": diagnosis_desc,
            "specialty": specialty,
            "provider_id": provider_id,
            "provider_name": provider_name,
            "service_date": service_date,
            "amount": amount,
            "status": status,
            "denial_reason": denial_reason,
            "notes": notes,
        }
        
        claims.append(claim)
        
        # Create same-day same-provider-patient duplicates (fraud testing)
        if include_edge_cases and random.random() < 0.015:  # 1.5% rate
            same_day_pairs.append((patient_id, provider_id, service_date, i))
    
    # Inject same-day duplicates
    if include_edge_cases and same_day_pairs:
        for patient_id, provider_id, service_date, orig_idx in same_day_pairs[:5]:
            # Create a duplicate claim with same patient/provider/date
            dup_claim = claims[orig_idx].copy()
            dup_claim["claim_id"] = f"CLM{num_rows + len(same_day_pairs):06d}"
            dup_claim["amount"] = generate_amount(dup_claim["diagnosis_code"])
            dup_claim["notes"] = generate_notes(dup_claim["diagnosis"])
            claims.append(dup_claim)
    
    df = pd.DataFrame(claims)
    
    # Print statistics
    print(f"\n📊 Dataset Statistics:")
    print(f"   Total claims: {len(df)}")
    print(f"   Unique patients: {df['patient_id'].nunique()}")
    print(f"   Unique providers: {df['provider_id'].nunique()}")
    print(f"\n📈 Status Distribution:")
    print(df['status'].value_counts().to_string())
    print(f"\n🏥 Top 5 Specialties:")
    print(df['specialty'].value_counts().head().to_string())
    print(f"\n💰 Amount Statistics:")
    print(f"   Mean: ${df['amount'].mean():,.2f}")
    print(f"   Median: ${df['amount'].median():,.2f}")
    print(f"   Max: ${df['amount'].max():,.2f}")
    
    if include_edge_cases:
        # Count edge cases
        dup_ids = df['claim_id'].duplicated().sum()
        missing_zips = df['zip_code'].isna().sum()
        print(f"\n⚠️  Edge Cases Injected:")
        print(f"   Duplicate claim IDs: {dup_ids}")
        print(f"   Missing ZIP codes: {missing_zips}")
        print(f"   Same-day duplicates: {len(same_day_pairs)}")
    
    return df


# =============================================================================
# CLI ENTRY POINT
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Generate synthetic insurance claims data for RAG testing"
    )
    parser.add_argument(
        "--rows", "-r",
        type=int,
        default=1000,
        help="Number of claim rows to generate (default: 1000)"
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default=None,
        help="Output CSV file path (default: data/claims_{rows}.csv)"
    )
    parser.add_argument(
        "--start-date",
        type=str,
        default=None,
        help="Start date for service dates (YYYY-MM-DD)"
    )
    parser.add_argument(
        "--end-date",
        type=str,
        default=None,
        help="End date for service dates (YYYY-MM-DD)"
    )
    parser.add_argument(
        "--no-edge-cases",
        action="store_true",
        help="Disable injection of edge cases (duplicates, missing data)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)"
    )
    
    args = parser.parse_args()
    
    # Set seeds for reproducibility
    Faker.seed(args.seed)
    random.seed(args.seed)
    
    # Parse dates
    start_date = None
    end_date = None
    if args.start_date:
        start_date = datetime.strptime(args.start_date, "%Y-%m-%d")
    if args.end_date:
        end_date = datetime.strptime(args.end_date, "%Y-%m-%d")
    
    # Generate data
    df = generate_claims_data(
        num_rows=args.rows,
        start_date=start_date,
        end_date=end_date,
        include_edge_cases=not args.no_edge_cases,
    )
    
    # Determine output path
    if args.output:
        output_path = Path(args.output)
    else:
        output_path = Path("data") / f"claims_{args.rows // 1000}k.csv"
    
    # Create directory if needed
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Save to CSV
    df.to_csv(output_path, index=False)
    print(f"\n✅ Saved {len(df)} claims to: {output_path}")
    
    return df


if __name__ == "__main__":
    main()
