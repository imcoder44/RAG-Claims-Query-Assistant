#!/usr/bin/env python3
"""
Query Parser
============
Parses natural language queries to extract filters like:
- Date ranges ("last quarter", "October 2024", "last month")
- Status filters ("denied", "approved", "pending")
- Diagnosis/disease terms
- Specialty filters
- Amount thresholds

Uses dateparser for flexible date parsing and regex for pattern matching.
"""

import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import List, Optional, Tuple

import dateparser


# =============================================================================
# FILTER DATA STRUCTURES
# =============================================================================

@dataclass
class QueryFilters:
    """Extracted filters from a natural language query."""
    
    # Original query
    raw_query: str = ""
    
    # Semantic search text (query with filters removed)
    search_text: str = ""
    
    # Date filters
    start_date: Optional[datetime] = None
    end_date: Optional[datetime] = None
    date_description: str = ""
    
    # Status filter
    status: Optional[str] = None  # APPROVED, DENIED, PENDING
    
    # Diagnosis/disease terms
    diagnoses: List[str] = field(default_factory=list)
    
    # Specialty filter
    specialty: Optional[str] = None
    
    # Amount filters
    min_amount: Optional[float] = None
    max_amount: Optional[float] = None
    
    # Age filters
    min_age: Optional[int] = None
    max_age: Optional[int] = None
    
    # Special flags
    check_duplicates: bool = False
    check_fraud: bool = False
    
    def has_filters(self) -> bool:
        """Check if any filters are set."""
        return any([
            self.start_date is not None,
            self.end_date is not None,
            self.status is not None,
            len(self.diagnoses) > 0,
            self.specialty is not None,
            self.min_amount is not None,
            self.max_amount is not None,
            self.min_age is not None,
            self.max_age is not None,
        ])
    
    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "raw_query": self.raw_query,
            "search_text": self.search_text,
            "start_date": self.start_date.isoformat() if self.start_date else None,
            "end_date": self.end_date.isoformat() if self.end_date else None,
            "date_description": self.date_description,
            "status": self.status,
            "diagnoses": self.diagnoses,
            "specialty": self.specialty,
            "min_amount": self.min_amount,
            "max_amount": self.max_amount,
            "min_age": self.min_age,
            "max_age": self.max_age,
            "check_duplicates": self.check_duplicates,
            "check_fraud": self.check_fraud,
        }


# =============================================================================
# PATTERN DEFINITIONS
# =============================================================================

# Status patterns
STATUS_PATTERNS = {
    r'\bdenied\b': 'DENIED',
    r'\brejected\b': 'DENIED',
    r'\bdeclined\b': 'DENIED',
    r'\bapproved\b': 'APPROVED',
    r'\baccepted\b': 'APPROVED',
    r'\bpaid\b': 'APPROVED',
    r'\bpending\b': 'PENDING',
    r'\bin review\b': 'PENDING',
    r'\bunder review\b': 'PENDING',
}

# Specialty patterns
SPECIALTY_PATTERNS = {
    r'\bcardio\w*\b': 'Cardiology',
    r'\bheart\b': 'Cardiology',
    r'\bcardiac\b': 'Cardiology',
    r'\bdiabet\w*\b': 'Endocrinology',
    r'\bendocrin\w*\b': 'Endocrinology',
    r'\bpulmon\w*\b': 'Pulmonology',
    r'\blung\b': 'Pulmonology',
    r'\brespiratory\b': 'Pulmonology',
    r'\bortho\w*\b': 'Orthopedics',
    r'\bbone\b': 'Orthopedics',
    r'\bjoint\b': 'Orthopedics',
    r'\bgastro\w*\b': 'Gastroenterology',
    r'\bdigestive\b': 'Gastroenterology',
    r'\bpsych\w*\b': 'Psychiatry',
    r'\bmental\b': 'Psychiatry',
    r'\bneuro\w*\b': 'Neurology',
    r'\bbrain\b': 'Neurology',
    r'\bnephro\w*\b': 'Nephrology',
    r'\bkidney\b': 'Nephrology',
    r'\bonco\w*\b': 'Oncology',
    r'\bcancer\b': 'Oncology',
    r'\bprimary care\b': 'Primary Care',
    r'\bgeneral\b': 'Primary Care',
    r'\bemergency\b': 'Emergency Medicine',
    r'\ber\b': 'Emergency Medicine',
    r'\bderm\w*\b': 'Dermatology',
    r'\bskin\b': 'Dermatology',
}

# Disease/diagnosis patterns
DIAGNOSIS_PATTERNS = {
    r'\bdiabet\w*\b': ['Diabetes', 'Type 2 Diabetes'],
    r'\bhypertens\w*\b': ['Hypertension'],
    r'\bhigh blood pressure\b': ['Hypertension'],
    r'\bheart failure\b': ['Heart Failure'],
    r'\bchf\b': ['Heart Failure'],
    r'\bcoronary\b': ['Coronary Artery Disease'],
    r'\bcad\b': ['Coronary Artery Disease'],
    r'\bcopd\b': ['COPD'],
    r'\bpneumonia\b': ['Pneumonia'],
    r'\bback pain\b': ['Low Back Pain'],
    r'\bosteoarthritis\b': ['Knee Osteoarthritis'],
    r'\bknee\b': ['Knee Osteoarthritis'],
    r'\bdepression\b': ['Depression'],
    r'\banxiety\b': ['Anxiety'],
    r'\bmigraine\b': ['Migraine'],
    r'\bkidney disease\b': ['Chronic Kidney Disease'],
    r'\bckd\b': ['Chronic Kidney Disease'],
    r'\bcancer\b': ['Breast Cancer'],
    r'\bhyperlipidemia\b': ['Hyperlipidemia'],
    r'\bcholesterol\b': ['Hyperlipidemia'],
    r'\buri\b': ['Upper Respiratory Infection'],
    r'\bcold\b': ['Upper Respiratory Infection'],
    r'\bpsoriasis\b': ['Psoriasis'],
}

# Date range patterns
DATE_RANGE_PATTERNS = [
    (r'last\s+quarter', 'last_quarter'),
    (r'previous\s+quarter', 'last_quarter'),
    (r'last\s+month', 'last_month'),
    (r'previous\s+month', 'last_month'),
    (r'this\s+month', 'this_month'),
    (r'this\s+quarter', 'this_quarter'),
    (r'last\s+week', 'last_week'),
    (r'this\s+week', 'this_week'),
    (r'last\s+year', 'last_year'),
    (r'this\s+year', 'this_year'),
    (r'last\s+(\d+)\s+days?', 'last_n_days'),
    (r'past\s+(\d+)\s+days?', 'last_n_days'),
]

# Amount patterns
AMOUNT_PATTERNS = [
    (r'(?:above|over|greater than|more than|>\s*)\$?(\d+(?:,\d{3})*(?:\.\d{2})?)', 'min'),
    (r'(?:below|under|less than|<\s*)\$?(\d+(?:,\d{3})*(?:\.\d{2})?)', 'max'),
    (r'\$(\d+(?:,\d{3})*(?:\.\d{2})?)\s*(?:or more|and above|\+)', 'min'),
    (r'\$(\d+(?:,\d{3})*(?:\.\d{2})?)\s*(?:or less|and below)', 'max'),
]

# Age patterns
AGE_PATTERNS = [
    (r'(?:age|aged?)\s*(?:above|over|greater than|older than|>\s*)(\d+)', 'min'),
    (r'(?:age|aged?)\s*(?:below|under|less than|younger than|<\s*)(\d+)', 'max'),
    (r'patients?\s+(?:over|above)\s+(\d+)', 'min'),
    (r'patients?\s+(?:under|below)\s+(\d+)', 'max'),
    (r'(?:over|above)\s+(\d+)\s*(?:years?|y\.?o\.?)', 'min'),
    (r'(?:under|below)\s+(\d+)\s*(?:years?|y\.?o\.?)', 'max'),
]

# Fraud/duplicate check patterns
FRAUD_PATTERNS = [
    r'\bduplicate\w*\b',
    r'\bfraud\w*\b',
    r'\bsuspicious\b',
    r'\banomal\w*\b',
    r'\bunusual\b',
]


# =============================================================================
# DATE PARSING FUNCTIONS
# =============================================================================

def parse_relative_date_range(pattern_type: str, match: re.Match = None) -> Tuple[datetime, datetime, str]:
    """
    Convert relative date pattern to concrete date range.
    
    Args:
        pattern_type: Type of date pattern matched
        match: Regex match object (for patterns with groups)
        
    Returns:
        Tuple of (start_date, end_date, description)
    """
    today = datetime.now()
    
    if pattern_type == 'last_quarter':
        # Previous quarter
        current_quarter = (today.month - 1) // 3 + 1
        if current_quarter == 1:
            start = datetime(today.year - 1, 10, 1)
            end = datetime(today.year - 1, 12, 31)
            desc = f"Q4 {today.year - 1}"
        elif current_quarter == 2:
            start = datetime(today.year, 1, 1)
            end = datetime(today.year, 3, 31)
            desc = f"Q1 {today.year}"
        elif current_quarter == 3:
            start = datetime(today.year, 4, 1)
            end = datetime(today.year, 6, 30)
            desc = f"Q2 {today.year}"
        else:
            start = datetime(today.year, 7, 1)
            end = datetime(today.year, 9, 30)
            desc = f"Q3 {today.year}"
        return start, end, desc
    
    elif pattern_type == 'this_quarter':
        current_quarter = (today.month - 1) // 3 + 1
        start_month = (current_quarter - 1) * 3 + 1
        start = datetime(today.year, start_month, 1)
        return start, today, f"Q{current_quarter} {today.year} (to date)"
    
    elif pattern_type == 'last_month':
        first_of_month = today.replace(day=1)
        end = first_of_month - timedelta(days=1)
        start = end.replace(day=1)
        return start, end, end.strftime("%B %Y")
    
    elif pattern_type == 'this_month':
        start = today.replace(day=1)
        return start, today, today.strftime("%B %Y (to date)")
    
    elif pattern_type == 'last_week':
        # Last 7 days
        start = today - timedelta(days=7)
        return start, today, "last 7 days"
    
    elif pattern_type == 'this_week':
        # Start of current week (Monday)
        start = today - timedelta(days=today.weekday())
        return start, today, "this week"
    
    elif pattern_type == 'last_year':
        start = datetime(today.year - 1, 1, 1)
        end = datetime(today.year - 1, 12, 31)
        return start, end, str(today.year - 1)
    
    elif pattern_type == 'this_year':
        start = datetime(today.year, 1, 1)
        return start, today, f"{today.year} (to date)"
    
    elif pattern_type == 'last_n_days' and match:
        days = int(match.group(1))
        start = today - timedelta(days=days)
        return start, today, f"last {days} days"
    
    # Default: last 30 days
    return today - timedelta(days=30), today, "last 30 days"


def parse_specific_date(text: str) -> Optional[Tuple[datetime, datetime, str]]:
    """
    Parse specific date references like "October 2024" or "Oct 2024".
    
    Args:
        text: Text containing date reference
        
    Returns:
        Tuple of (start_date, end_date, description) or None
    """
    # Try to find month + year patterns
    month_year_pattern = r'\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s*(\d{4})\b'
    
    match = re.search(month_year_pattern, text, re.IGNORECASE)
    if match:
        date_str = f"{match.group(1)} {match.group(2)}"
        parsed = dateparser.parse(date_str, settings={'PREFER_DAY_OF_MONTH': 'first'})
        
        if parsed:
            # Get first and last day of month
            start = parsed.replace(day=1)
            if parsed.month == 12:
                end = datetime(parsed.year + 1, 1, 1) - timedelta(days=1)
            else:
                end = datetime(parsed.year, parsed.month + 1, 1) - timedelta(days=1)
            
            return start, end, parsed.strftime("%B %Y")
    
    return None


# =============================================================================
# MAIN PARSER
# =============================================================================

def parse_query(query: str) -> QueryFilters:
    """
    Parse a natural language query to extract structured filters.
    
    Args:
        query: Natural language query string
        
    Returns:
        QueryFilters object with extracted filters
    """
    filters = QueryFilters(raw_query=query)
    query_lower = query.lower()
    search_text = query_lower
    
    # ==========================================================================
    # 1. Parse status filters
    # ==========================================================================
    for pattern, status in STATUS_PATTERNS.items():
        if re.search(pattern, query_lower):
            filters.status = status
            break
    
    # ==========================================================================
    # 2. Parse date ranges
    # ==========================================================================
    
    # First check for relative date patterns
    for pattern, pattern_type in DATE_RANGE_PATTERNS:
        match = re.search(pattern, query_lower)
        if match:
            start, end, desc = parse_relative_date_range(pattern_type, match)
            filters.start_date = start
            filters.end_date = end
            filters.date_description = desc
            # Remove matched text from search
            search_text = re.sub(pattern, '', search_text)
            break
    
    # If no relative pattern, try specific date (e.g., "October 2024")
    if filters.start_date is None:
        result = parse_specific_date(query)
        if result:
            filters.start_date, filters.end_date, filters.date_description = result
    
    # ==========================================================================
    # 3. Parse specialty filters
    # ==========================================================================
    for pattern, specialty in SPECIALTY_PATTERNS.items():
        if re.search(pattern, query_lower):
            filters.specialty = specialty
            break
    
    # ==========================================================================
    # 4. Parse diagnosis/disease terms
    # ==========================================================================
    for pattern, diagnoses in DIAGNOSIS_PATTERNS.items():
        if re.search(pattern, query_lower):
            filters.diagnoses.extend(diagnoses)
    
    # Remove duplicates while preserving order
    filters.diagnoses = list(dict.fromkeys(filters.diagnoses))
    
    # ==========================================================================
    # 5. Parse amount filters
    # ==========================================================================
    for pattern, amount_type in AMOUNT_PATTERNS:
        match = re.search(pattern, query_lower)
        if match:
            amount_str = match.group(1).replace(',', '')
            try:
                amount = float(amount_str)
                if amount_type == 'min':
                    filters.min_amount = amount
                else:
                    filters.max_amount = amount
            except ValueError:
                pass
    
    # ==========================================================================
    # 6. Parse age filters
    # ==========================================================================
    for pattern, age_type in AGE_PATTERNS:
        match = re.search(pattern, query_lower)
        if match:
            try:
                age = int(match.group(1))
                if age_type == 'min':
                    filters.min_age = age
                else:
                    filters.max_age = age
            except ValueError:
                pass
    
    # ==========================================================================
    # 7. Check for fraud/duplicate queries
    # ==========================================================================
    for pattern in FRAUD_PATTERNS:
        if re.search(pattern, query_lower):
            filters.check_duplicates = True
            filters.check_fraud = True
            break
    
    # ==========================================================================
    # 8. Create clean search text
    # ==========================================================================
    # Remove common filter words to keep semantic content
    filter_words = [
        'show me', 'list', 'find', 'get', 'display',
        'claims', 'claim', 'patients', 'patient',
        'for', 'with', 'the', 'any', 'all',
        'in', 'on', 'at', 'of', 'to', 'and', 'or',
    ]
    
    for word in filter_words:
        search_text = re.sub(rf'\b{word}\b', '', search_text)
    
    # Clean up extra spaces
    search_text = ' '.join(search_text.split())
    filters.search_text = search_text if search_text else query
    
    return filters


# =============================================================================
# TEST EXAMPLES
# =============================================================================

if __name__ == "__main__":
    # Test queries
    test_queries = [
        "Show me denied claims for diabetes patients last quarter",
        "List claims denied for missing pre-authorization in Cardiology in October 2024",
        "Any suspicious duplicate claims in the last month?",
        "Find approved claims over $5000 for patients over 60",
        "Show heart failure claims from last week",
        "Claims pending review in oncology",
    ]
    
    print("=" * 70)
    print("Query Parser Test")
    print("=" * 70)
    
    for query in test_queries:
        print(f"\n📝 Query: {query}")
        print("-" * 50)
        
        filters = parse_query(query)
        
        print(f"   Status: {filters.status}")
        print(f"   Date Range: {filters.date_description}")
        if filters.start_date:
            print(f"      From: {filters.start_date.date()}")
            print(f"      To: {filters.end_date.date()}")
        print(f"   Specialty: {filters.specialty}")
        print(f"   Diagnoses: {filters.diagnoses}")
        print(f"   Amount: min={filters.min_amount}, max={filters.max_amount}")
        print(f"   Age: min={filters.min_age}, max={filters.max_age}")
        print(f"   Check Fraud: {filters.check_fraud}")
        print(f"   Search Text: '{filters.search_text}'")
