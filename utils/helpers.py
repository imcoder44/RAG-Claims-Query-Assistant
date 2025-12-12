#!/usr/bin/env python3
"""
Shared Helper Utilities
=======================
Common functions used across the RAG Claims Assistant.
"""

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

# =============================================================================
# PATH UTILITIES
# =============================================================================

def get_project_root() -> Path:
    """Get the project root directory."""
    # Navigate up from utils/ to project root
    return Path(__file__).parent.parent


def get_data_dir() -> Path:
    """Get the data directory."""
    return get_project_root() / "data"


def get_index_dir() -> Path:
    """Get the index directory."""
    return get_project_root() / "index"


def ensure_dir(path: Path) -> Path:
    """Ensure directory exists, create if not."""
    path.mkdir(parents=True, exist_ok=True)
    return path


# =============================================================================
# FILE I/O UTILITIES
# =============================================================================

def load_jsonl(path: Path) -> List[Dict]:
    """
    Load JSONL file (one JSON object per line).
    
    Args:
        path: Path to JSONL file
        
    Returns:
        List of dictionaries
    """
    records = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def save_jsonl(records: List[Dict], path: Path) -> None:
    """
    Save list of dicts to JSONL file.
    
    Args:
        records: List of dictionaries
        path: Output path
    """
    ensure_dir(path.parent)
    with open(path, 'w', encoding='utf-8') as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')


def load_json(path: Path) -> Dict:
    """Load JSON file."""
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def save_json(data: Any, path: Path) -> None:
    """Save data to JSON file."""
    ensure_dir(path.parent)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=str)


# =============================================================================
# TEXT UTILITIES
# =============================================================================

def truncate_text(text: str, max_length: int = 200, suffix: str = "...") -> str:
    """Truncate text to max length with suffix."""
    if len(text) <= max_length:
        return text
    return text[:max_length - len(suffix)] + suffix


def clean_whitespace(text: str) -> str:
    """Remove extra whitespace from text."""
    import re
    return re.sub(r'\s+', ' ', text).strip()


# =============================================================================
# NUMERIC UTILITIES
# =============================================================================

def safe_float(value: Any, default: float = 0.0) -> float:
    """Safely convert value to float."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return default
    try:
        return float(value)
    except (ValueError, TypeError):
        return default


def safe_int(value: Any, default: int = 0) -> int:
    """Safely convert value to int."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return default
    try:
        return int(float(value))
    except (ValueError, TypeError):
        return default


# =============================================================================
# DATE UTILITIES
# =============================================================================

def format_date(date_obj: datetime, fmt: str = "%Y-%m-%d") -> str:
    """Format datetime to string."""
    if date_obj is None:
        return ""
    return date_obj.strftime(fmt)


def get_quarter_dates(reference_date: Optional[datetime] = None) -> tuple:
    """
    Get start and end dates of the previous quarter.
    
    Args:
        reference_date: Reference date (default: today)
        
    Returns:
        Tuple of (start_date, end_date) for previous quarter
    """
    if reference_date is None:
        reference_date = datetime.now()
    
    # Current quarter
    current_quarter = (reference_date.month - 1) // 3 + 1
    current_year = reference_date.year
    
    # Previous quarter
    if current_quarter == 1:
        prev_quarter = 4
        prev_year = current_year - 1
    else:
        prev_quarter = current_quarter - 1
        prev_year = current_year
    
    # Quarter start months: Q1=1, Q2=4, Q3=7, Q4=10
    start_month = (prev_quarter - 1) * 3 + 1
    end_month = start_month + 2
    
    # Get last day of end month
    if end_month == 12:
        end_day = 31
    elif end_month in [4, 6, 9, 11]:
        end_day = 30
    elif end_month == 2:
        # Leap year check
        if prev_year % 4 == 0 and (prev_year % 100 != 0 or prev_year % 400 == 0):
            end_day = 29
        else:
            end_day = 28
    else:
        end_day = 31
    
    start_date = datetime(prev_year, start_month, 1)
    end_date = datetime(prev_year, end_month, end_day)
    
    return start_date, end_date


def get_last_month_dates(reference_date: Optional[datetime] = None) -> tuple:
    """
    Get start and end dates of the previous month.
    
    Args:
        reference_date: Reference date (default: today)
        
    Returns:
        Tuple of (start_date, end_date) for previous month
    """
    if reference_date is None:
        reference_date = datetime.now()
    
    # First day of current month
    first_of_current = reference_date.replace(day=1)
    
    # Last day of previous month
    end_date = first_of_current - timedelta(days=1)
    
    # First day of previous month
    start_date = end_date.replace(day=1)
    
    return start_date, end_date


from datetime import timedelta


# =============================================================================
# EMBEDDING UTILITIES
# =============================================================================

def normalize_vector(vector: np.ndarray) -> np.ndarray:
    """
    Normalize vector to unit length for cosine similarity.
    
    Args:
        vector: Input vector
        
    Returns:
        Normalized vector
    """
    norm = np.linalg.norm(vector)
    if norm == 0:
        return vector
    return vector / norm


def batch_normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    """
    Normalize batch of vectors to unit length.
    
    Args:
        vectors: 2D array of shape (n_vectors, dim)
        
    Returns:
        Normalized vectors
    """
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1  # Avoid division by zero
    return vectors / norms


# =============================================================================
# ENVIRONMENT UTILITIES
# =============================================================================

def get_env(key: str, default: Any = None) -> Any:
    """Get environment variable with default."""
    return os.environ.get(key, default)


def get_env_int(key: str, default: int = 0) -> int:
    """Get environment variable as integer."""
    value = os.environ.get(key)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        return default


def get_env_float(key: str, default: float = 0.0) -> float:
    """Get environment variable as float."""
    value = os.environ.get(key)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError:
        return default


def get_env_bool(key: str, default: bool = False) -> bool:
    """Get environment variable as boolean."""
    value = os.environ.get(key)
    if value is None:
        return default
    return value.lower() in ('true', '1', 'yes', 'on')
