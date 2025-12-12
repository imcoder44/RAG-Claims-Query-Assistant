#!/usr/bin/env python3
"""
ETL Pipeline for Claims Data
=============================
Loads raw claims CSV, cleans/normalizes data, and creates text records
suitable for embedding and RAG retrieval.

Usage:
    python etl/prepare_data.py
    python etl/prepare_data.py --input data/claims_5k.csv --output data/claims_text.jsonl
"""

import argparse
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
from dateutil import parser as date_parser


# =============================================================================
# DIAGNOSIS SYNONYM MAPPING
# =============================================================================

# Map various ways to refer to diagnoses to standard terms
DIAGNOSIS_SYNONYMS = {
    # Diabetes variations
    "type 2 diabetes mellitus": "Type 2 Diabetes",
    "type 2 diabetes": "Type 2 Diabetes",
    "diabetes mellitus type 2": "Type 2 Diabetes",
    "dm2": "Type 2 Diabetes",
    "t2dm": "Type 2 Diabetes",
    "type 2 diabetes with hyperglycemia": "Type 2 Diabetes",
    
    # Hypertension variations
    "essential hypertension": "Hypertension",
    "high blood pressure": "Hypertension",
    "htn": "Hypertension",
    
    # Cardiovascular variations
    "coronary artery disease": "Coronary Artery Disease",
    "cad": "Coronary Artery Disease",
    "ischemic heart disease": "Coronary Artery Disease",
    "heart failure": "Heart Failure",
    "chf": "Heart Failure",
    "congestive heart failure": "Heart Failure",
    
    # Respiratory variations
    "copd with acute exacerbation": "COPD",
    "chronic obstructive pulmonary disease": "COPD",
    "pneumonia": "Pneumonia",
    
    # Pain conditions
    "low back pain": "Low Back Pain",
    "lbp": "Low Back Pain",
    "lumbar pain": "Low Back Pain",
    "osteoarthritis of knee": "Knee Osteoarthritis",
    "knee oa": "Knee Osteoarthritis",
    
    # Mental health
    "major depressive disorder": "Depression",
    "mdd": "Depression",
    "depression": "Depression",
    "generalized anxiety disorder": "Anxiety",
    "gad": "Anxiety",
    "anxiety": "Anxiety",
    
    # Other common conditions
    "gerd with esophagitis": "GERD",
    "gastroesophageal reflux disease": "GERD",
    "migraine": "Migraine",
    "chronic kidney disease stage 3": "Chronic Kidney Disease",
    "ckd stage 3": "Chronic Kidney Disease",
    "ckd": "Chronic Kidney Disease",
    "breast cancer": "Breast Cancer",
    "hyperlipidemia": "Hyperlipidemia",
    "high cholesterol": "Hyperlipidemia",
    "upper respiratory infection": "Upper Respiratory Infection",
    "uri": "Upper Respiratory Infection",
    "common cold": "Upper Respiratory Infection",
    "psoriasis": "Psoriasis",
}


# =============================================================================
# DATE PARSING UTILITIES
# =============================================================================

def parse_date_flexible(date_str: str) -> Optional[datetime]:
    """
    Parse date string with multiple format support.
    Handles inconsistent formats from raw data.
    
    Args:
        date_str: Date string in various formats
        
    Returns:
        Parsed datetime object or None if parsing fails
    """
    if pd.isna(date_str) or not date_str:
        return None
    
    date_str = str(date_str).strip()
    
    # Try standard ISO format first (fastest)
    try:
        return datetime.strptime(date_str, "%Y-%m-%d")
    except ValueError:
        pass
    
    # Try common US formats
    formats_to_try = [
        "%m/%d/%Y",
        "%d/%m/%Y",
        "%m-%d-%Y",
        "%d-%m-%Y",
        "%Y/%m/%d",
        "%B %d, %Y",
        "%b %d, %Y",
        "%d %B %Y",
        "%d %b %Y",
    ]
    
    for fmt in formats_to_try:
        try:
            return datetime.strptime(date_str, fmt)
        except ValueError:
            continue
    
    # Fallback to dateutil parser (handles more edge cases)
    try:
        return date_parser.parse(date_str, fuzzy=True)
    except (ValueError, TypeError):
        return None


def standardize_date(date_str: str) -> str:
    """
    Convert any date format to ISO standard (YYYY-MM-DD).
    
    Args:
        date_str: Date string in various formats
        
    Returns:
        Standardized date string or original if parsing fails
    """
    parsed = parse_date_flexible(date_str)
    if parsed:
        return parsed.strftime("%Y-%m-%d")
    return str(date_str)


# =============================================================================
# TEXT NORMALIZATION
# =============================================================================

def normalize_text(text: str) -> str:
    """
    Normalize text for consistent processing.
    - Lowercase
    - Remove extra whitespace
    - Clean special characters
    """
    if pd.isna(text):
        return ""
    
    text = str(text).lower().strip()
    # Remove multiple spaces
    text = re.sub(r'\s+', ' ', text)
    return text


def normalize_diagnosis(diagnosis: str) -> str:
    """
    Normalize diagnosis to standard term using synonym mapping.
    
    Args:
        diagnosis: Raw diagnosis string
        
    Returns:
        Standardized diagnosis term
    """
    if pd.isna(diagnosis):
        return "Unknown"
    
    normalized = normalize_text(diagnosis)
    
    # Check synonym mapping
    if normalized in DIAGNOSIS_SYNONYMS:
        return DIAGNOSIS_SYNONYMS[normalized]
    
    # Return original with title case if not in mapping
    return str(diagnosis).strip().title()


def normalize_status(status: str) -> str:
    """Normalize claim status to uppercase standard."""
    if pd.isna(status):
        return "UNKNOWN"
    return str(status).strip().upper()


def normalize_specialty(specialty: str) -> str:
    """Normalize specialty to title case."""
    if pd.isna(specialty):
        return "Unknown"
    return str(specialty).strip().title()


def format_amount(amount: float) -> str:
    """Format amount as currency string."""
    if pd.isna(amount):
        return "$0.00"
    return f"${amount:,.2f}"


# =============================================================================
# DOCUMENT TEXT CREATION
# =============================================================================

def safe_str(value, default: str = '') -> str:
    """Safely convert value to string, handling NA/None/NaN."""
    if value is None or pd.isna(value):
        return default
    return str(value).strip()


def create_document_text(row: pd.Series) -> str:
    """
    Create a rich text representation of a claim for embedding.
    Concatenates key fields into an informative sentence.
    
    This is the core text that will be embedded and searched.
    Include all relevant fields for semantic matching.
    
    Args:
        row: DataFrame row with claim data
        
    Returns:
        Formatted document text string
    """
    # Extract and format fields - use safe_str to handle NA values
    claim_id = safe_str(row.get('claim_id'), 'N/A')
    patient_name = safe_str(row.get('patient_name'), 'Unknown Patient')
    patient_id = safe_str(row.get('patient_id'), 'N/A')
    patient_age = safe_str(row.get('patient_age'), 'N/A')
    gender = safe_str(row.get('gender'), 'N/A')
    
    diagnosis = safe_str(row.get('diagnosis_normalized', row.get('diagnosis')), 'Unknown')
    diagnosis_code = safe_str(row.get('diagnosis_code'), '')
    specialty = safe_str(row.get('specialty_normalized', row.get('specialty')), 'Unknown')
    
    provider_name = safe_str(row.get('provider_name'), 'Unknown Provider')
    provider_id = safe_str(row.get('provider_id'), 'N/A')
    
    service_date = safe_str(row.get('service_date_normalized', row.get('service_date')), 'N/A')
    amount = row.get('amount', 0)
    if pd.isna(amount):
        amount = 0
    amount_str = format_amount(amount)
    
    status = safe_str(row.get('status_normalized', row.get('status')), 'UNKNOWN')
    denial_reason = safe_str(row.get('denial_reason'), '')
    notes = safe_str(row.get('notes'), '')
    
    # Build document text - structured for good embedding
    doc_parts = [
        f"Claim ID: {claim_id}",
        f"Patient: {patient_name} (ID: {patient_id}, Age: {patient_age}, Gender: {gender})",
        f"Diagnosis: {diagnosis} ({diagnosis_code})",
        f"Specialty: {specialty}",
        f"Provider: {provider_name} (ID: {provider_id})",
        f"Service Date: {service_date}",
        f"Amount: {amount_str}",
        f"Status: {status}",
    ]
    
    if denial_reason:
        doc_parts.append(f"Denial Reason: {denial_reason}")
    
    if notes:
        # Truncate notes if too long
        notes_truncated = notes[:200]
        doc_parts.append(f"Notes: {notes_truncated}")
    
    return " | ".join(doc_parts)


def create_search_text(row: pd.Series) -> str:
    """
    Create a shorter search-optimized text for faster matching.
    Focuses on key searchable terms.
    """
    parts = [
        str(row.get('diagnosis_normalized', '')),
        str(row.get('specialty_normalized', '')),
        str(row.get('status_normalized', '')),
        str(row.get('denial_reason', '')),
    ]
    return " ".join(filter(None, parts)).lower()


# =============================================================================
# MAIN ETL PIPELINE
# =============================================================================

def load_and_clean_data(input_path: Path) -> pd.DataFrame:
    """
    Load CSV and perform initial cleaning.
    
    Args:
        input_path: Path to input CSV file
        
    Returns:
        Cleaned DataFrame
    """
    print(f"📂 Loading data from: {input_path}")
    
    df = pd.read_csv(input_path)
    original_count = len(df)
    
    print(f"   Loaded {original_count} rows, {len(df.columns)} columns")
    
    # Basic cleaning
    # Remove completely empty rows
    df = df.dropna(how='all')
    
    # Strip whitespace from string columns
    for col in df.select_dtypes(include=['object']).columns:
        df[col] = df[col].astype(str).str.strip()
        df[col] = df[col].replace('nan', pd.NA)
    
    cleaned_count = len(df)
    if cleaned_count < original_count:
        print(f"   Removed {original_count - cleaned_count} empty rows")
    
    return df


def normalize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply all normalization transforms to DataFrame.
    
    Args:
        df: Input DataFrame
        
    Returns:
        DataFrame with normalized columns
    """
    print("🔧 Normalizing data fields...")
    
    # Normalize dates
    if 'service_date' in df.columns:
        df['service_date_normalized'] = df['service_date'].apply(standardize_date)
        invalid_dates = df['service_date_normalized'].isna().sum()
        if invalid_dates > 0:
            print(f"   ⚠️  {invalid_dates} dates could not be parsed")
    
    # Normalize diagnosis
    if 'diagnosis' in df.columns:
        df['diagnosis_normalized'] = df['diagnosis'].apply(normalize_diagnosis)
        unique_before = df['diagnosis'].nunique()
        unique_after = df['diagnosis_normalized'].nunique()
        print(f"   Diagnoses: {unique_before} unique → {unique_after} normalized")
    
    # Normalize status
    if 'status' in df.columns:
        df['status_normalized'] = df['status'].apply(normalize_status)
    
    # Normalize specialty
    if 'specialty' in df.columns:
        df['specialty_normalized'] = df['specialty'].apply(normalize_specialty)
    
    # Ensure amount is numeric
    if 'amount' in df.columns:
        df['amount'] = pd.to_numeric(df['amount'], errors='coerce').fillna(0)
    
    # Ensure age is numeric
    if 'patient_age' in df.columns:
        df['patient_age'] = pd.to_numeric(df['patient_age'], errors='coerce').fillna(0).astype(int)
    
    return df


def create_text_records(df: pd.DataFrame) -> List[Dict]:
    """
    Create text records for each claim for embedding.
    
    Args:
        df: Normalized DataFrame
        
    Returns:
        List of dictionaries with text and metadata
    """
    print("📝 Creating text records for embedding...")
    
    records = []
    
    for idx, row in df.iterrows():
        # Create document text for embedding
        doc_text = create_document_text(row)
        search_text = create_search_text(row)
        
        # Create metadata record - use safe_str for all string fields
        record = {
            "id": int(idx) if not pd.isna(idx) else 0,
            "claim_id": safe_str(row.get('claim_id'), f'UNK_{idx}'),
            "document_text": doc_text,
            "search_text": search_text,
            
            # Metadata for filtering
            "patient_id": safe_str(row.get('patient_id'), ''),
            "patient_name": safe_str(row.get('patient_name'), ''),
            "patient_age": int(row.get('patient_age', 0)) if not pd.isna(row.get('patient_age')) else 0,
            "gender": safe_str(row.get('gender'), ''),
            
            "diagnosis": safe_str(row.get('diagnosis_normalized', row.get('diagnosis')), ''),
            "diagnosis_code": safe_str(row.get('diagnosis_code'), ''),
            "specialty": safe_str(row.get('specialty_normalized', row.get('specialty')), ''),
            
            "provider_id": safe_str(row.get('provider_id'), ''),
            "provider_name": safe_str(row.get('provider_name'), ''),
            
            "service_date": safe_str(row.get('service_date_normalized', row.get('service_date')), ''),
            "amount": float(row.get('amount', 0)) if not pd.isna(row.get('amount')) else 0.0,
            
            "status": safe_str(row.get('status_normalized', row.get('status')), ''),
            "denial_reason": safe_str(row.get('denial_reason'), ''),
            "notes": safe_str(row.get('notes'), ''),
        }
        
        records.append(record)
    
    print(f"   Created {len(records)} text records")
    
    return records


def save_records(records: List[Dict], output_path: Path) -> None:
    """
    Save records to JSONL format (one JSON object per line).
    
    Args:
        records: List of record dictionaries
        output_path: Path to output JSONL file
    """
    print(f"💾 Saving records to: {output_path}")
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        for record in records:
            json_line = json.dumps(record, ensure_ascii=False)
            f.write(json_line + '\n')
    
    print(f"   Saved {len(records)} records")


def print_sample_records(records: List[Dict], n: int = 3) -> None:
    """Print sample records for verification."""
    print(f"\n📋 Sample Records (first {n}):")
    print("-" * 80)
    
    for i, record in enumerate(records[:n]):
        print(f"\nRecord {i+1}:")
        print(f"  Claim ID: {record['claim_id']}")
        print(f"  Document Text: {record['document_text'][:150]}...")
        print(f"  Status: {record['status']}")
        if record['denial_reason']:
            print(f"  Denial Reason: {record['denial_reason']}")


def run_etl_pipeline(input_path: Path, output_path: Path) -> Tuple[pd.DataFrame, List[Dict]]:
    """
    Run the complete ETL pipeline.
    
    Args:
        input_path: Path to input CSV
        output_path: Path to output JSONL
        
    Returns:
        Tuple of (normalized DataFrame, text records)
    """
    print("=" * 60)
    print("🚀 Claims ETL Pipeline")
    print("=" * 60)
    
    # Step 1: Load and clean
    df = load_and_clean_data(input_path)
    
    # Step 2: Normalize
    df = normalize_dataframe(df)
    
    # Step 3: Create text records
    records = create_text_records(df)
    
    # Step 4: Save
    save_records(records, output_path)
    
    # Step 5: Print samples
    print_sample_records(records)
    
    # Statistics
    print("\n📊 Final Statistics:")
    print(f"   Total records: {len(records)}")
    print(f"   Status distribution:")
    status_counts = df['status_normalized'].value_counts()
    for status, count in status_counts.items():
        pct = count / len(df) * 100
        print(f"      {status}: {count} ({pct:.1f}%)")
    
    if 'denial_reason' in df.columns:
        denied = df[df['status_normalized'] == 'DENIED']
        if len(denied) > 0:
            print(f"\n   Top denial reasons:")
            reason_counts = denied['denial_reason'].value_counts().head(5)
            for reason, count in reason_counts.items():
                print(f"      {reason}: {count}")
    
    print("\n✅ ETL Pipeline Complete!")
    print("=" * 60)
    
    return df, records


# =============================================================================
# CLI ENTRY POINT
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="ETL pipeline for claims data - clean, normalize, create text records"
    )
    parser.add_argument(
        "--input", "-i",
        type=str,
        default="data/claims_1k.csv",
        help="Input CSV file path (default: data/claims_1k.csv)"
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default="data/claims_text.jsonl",
        help="Output JSONL file path (default: data/claims_text.jsonl)"
    )
    
    args = parser.parse_args()
    
    input_path = Path(args.input)
    output_path = Path(args.output)
    
    if not input_path.exists():
        print(f"❌ Error: Input file not found: {input_path}")
        print("   Run 'python scripts/create_data.py' first to generate data")
        return None
    
    df, records = run_etl_pipeline(input_path, output_path)
    
    return records


if __name__ == "__main__":
    main()
