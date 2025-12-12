#!/usr/bin/env python3
"""
Streamlit UI for Claims Query Assistant
=======================================
Interactive frontend for querying insurance claims using RAG.

Features:
- Natural language query input
- Answer display with citations
- Claims data table
- Denial reasons chart
- Fraud indicators
- Raw JSON toggle

Usage:
    streamlit run ui/app.py
"""

import json
import os
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

# =============================================================================
# CONFIGURATION
# =============================================================================

API_URL = os.environ.get("API_URL", "http://localhost:8000")
PAGE_TITLE = "Claims Query Assistant"
PAGE_ICON = "🏥"


# =============================================================================
# PAGE SETUP
# =============================================================================

st.set_page_config(
    page_title=PAGE_TITLE,
    page_icon=PAGE_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1E88E5;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1rem;
        color: #666;
        margin-bottom: 2rem;
    }
    .answer-box {
        background-color: #0000000A;
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
        border-left: 4px solid #1E88E5;
    }
    .fraud-warning {
        background-color: #0000000A;
        padding: 1rem;
        border-radius: 5px;
        border-left: 4px solid #E53935;
    }
    .evidence-box {
        background-color: #00000005;
        padding: 1rem;
        border-radius: 5px;
        margin: 0.5rem 0;
    }
    .metric-card {
        background-color: #0000000A;
        padding: 1rem;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def check_api_health() -> dict:
    """Check if the API is available."""
    try:
        response = requests.get(f"{API_URL}/health", timeout=5)
        return response.json()
    except Exception as e:
        return {"status": "unavailable", "error": str(e)}


def query_api(query: str, top_k: int = 5, use_llm: bool = True, include_fraud: bool = True) -> dict:
    """Send query to the API."""
    try:
        response = requests.post(
            f"{API_URL}/query",
            json={
                "query": query,
                "top_k": top_k,
                "use_llm": use_llm,
                "include_fraud_check": include_fraud,
            },
            timeout=60,  # LLM can be slow
        )
        return response.json()
    except Exception as e:
        return {"success": False, "error": str(e)}


def get_statistics() -> dict:
    """Get dataset statistics from API."""
    try:
        response = requests.get(f"{API_URL}/stats", timeout=10)
        return response.json()
    except Exception as e:
        return {"error": str(e)}


def format_amount(amount: float) -> str:
    """Format amount as currency."""
    if amount is None:
        return "N/A"
    return f"${amount:,.2f}"


def create_denial_chart(claims: list) -> go.Figure:
    """Create bar chart of denial reasons."""
    denial_reasons = {}
    for claim in claims:
        reason = claim.get("denial_reason")
        if reason:
            denial_reasons[reason] = denial_reasons.get(reason, 0) + 1
    
    if not denial_reasons:
        return None
    
    df = pd.DataFrame([
        {"Reason": reason, "Count": count}
        for reason, count in sorted(denial_reasons.items(), key=lambda x: x[1], reverse=True)
    ])
    
    fig = px.bar(
        df,
        x="Count",
        y="Reason",
        orientation="h",
        title="Denial Reasons Distribution",
        color="Count",
        color_continuous_scale="Blues",
    )
    fig.update_layout(
        height=300,
        margin=dict(l=20, r=20, t=40, b=20),
        showlegend=False,
    )
    return fig


def create_status_pie(claims: list) -> go.Figure:
    """Create pie chart of claim statuses."""
    status_counts = {}
    for claim in claims:
        status = claim.get("status", "UNKNOWN")
        status_counts[status] = status_counts.get(status, 0) + 1
    
    if not status_counts:
        return None
    
    colors = {
        "APPROVED": "#4CAF50",
        "DENIED": "#F44336",
        "PENDING": "#FFC107",
        "UNKNOWN": "#9E9E9E",
    }
    
    fig = go.Figure(data=[go.Pie(
        labels=list(status_counts.keys()),
        values=list(status_counts.values()),
        marker_colors=[colors.get(s, "#9E9E9E") for s in status_counts.keys()],
        hole=0.4,
    )])
    fig.update_layout(
        title="Status Distribution",
        height=300,
        margin=dict(l=20, r=20, t=40, b=20),
    )
    return fig


# =============================================================================
# SIDEBAR
# =============================================================================

with st.sidebar:
    st.image("https://img.icons8.com/color/96/000000/hospital-room.png", width=80)
    st.markdown("## ⚙️ Settings")
    
    # API Status
    health = check_api_health()
    if health.get("status") == "healthy":
        st.success(f"✅ API Connected")
        st.caption(f"Index: {health.get('index_size', 0)} claims")
        st.caption(f"LLM: {'Available' if health.get('llm_available') else 'Fallback mode'}")
    else:
        st.error("❌ API Unavailable")
        st.caption("Start with: uvicorn backend.app:app")
    
    st.markdown("---")
    
    # Query settings
    st.markdown("### Query Options")
    top_k = st.slider("Number of results", 1, 10, 5)
    use_llm = st.checkbox("Use LLM for answers", value=True)
    include_fraud = st.checkbox("Check for fraud", value=True)
    
    st.markdown("---")
    
    # Example queries
    st.markdown("### 📝 Example Queries")
    example_queries = [
        "Show me denied claims for diabetes patients last quarter",
        "Claims denied for missing pre-authorization in Cardiology",
        "Any suspicious duplicate claims in the last month?",
        "Approved claims over $5000 for patients over 60",
        "What are the top denial reasons for heart failure?",
    ]
    
    for q in example_queries:
        if st.button(q, key=f"example_{hash(q)}", use_container_width=True):
            st.session_state.query = q
    
    st.markdown("---")
    st.caption("Built with ❤️ for hackathons")
    st.caption("CPU-only • No paid APIs")


# =============================================================================
# MAIN CONTENT
# =============================================================================

# Header
st.markdown('<p class="main-header">🏥 Claims Query Assistant</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Ask questions about insurance claims using natural language</p>', unsafe_allow_html=True)

# Query input
col1, col2 = st.columns([5, 1])
with col1:
    query = st.text_input(
        "Enter your query",
        value=st.session_state.get("query", ""),
        placeholder="e.g., Show me denied claims for diabetes patients last quarter",
        key="query_input",
    )
with col2:
    st.markdown("<br>", unsafe_allow_html=True)
    search_clicked = st.button("🔍 Search", type="primary", use_container_width=True)

# Process query
if search_clicked and query:
    with st.spinner("Processing query..."):
        result = query_api(query, top_k, use_llm, include_fraud)
    
    if result.get("success"):
        # Answer section
        st.markdown("---")
        st.markdown("### 💬 Answer")
        st.markdown(f'<div class="answer-box">{result.get("answer", "No answer generated.")}</div>', unsafe_allow_html=True)
        
        # Evidence and citations
        evidence = result.get("evidence", [])
        if evidence:
            with st.expander("📎 Supporting Evidence", expanded=True):
                for ev in evidence:
                    st.markdown(f'<div class="evidence-box"><strong>[{ev.get("claim_id")}]</strong>: {ev.get("reason")}</div>', unsafe_allow_html=True)
        
        # Top denial reasons
        denial_reasons = result.get("top_denial_reasons", [])
        if denial_reasons:
            st.markdown("**Top Denial Reasons:** " + ", ".join(denial_reasons))
        
        # Metrics row
        st.markdown("---")
        col1, col2, col3, col4 = st.columns(4)
        
        claims = result.get("claims", [])
        with col1:
            st.metric("Total Matches", len(claims))
        with col2:
            denied = sum(1 for c in claims if c.get("status") == "DENIED")
            st.metric("Denied Claims", denied)
        with col3:
            total_amount = sum(c.get("amount", 0) or 0 for c in claims)
            st.metric("Total Amount", format_amount(total_amount))
        with col4:
            st.metric("Processing Time", f"{result.get('processing_time_ms', 0):.0f}ms")
        
        # Fraud summary
        fraud_summary = result.get("fraud_summary")
        if fraud_summary and fraud_summary.get("suspicious_count", 0) > 0:
            st.markdown("---")
            st.markdown("### ⚠️ Fraud Alerts")
            st.markdown(f'<div class="fraud-warning">Found <strong>{fraud_summary["suspicious_count"]}</strong> suspicious claims out of {fraud_summary["total_checked"]} checked.</div>', unsafe_allow_html=True)
        
        # Charts
        st.markdown("---")
        st.markdown("### 📊 Visualizations")
        
        chart_col1, chart_col2 = st.columns(2)
        
        with chart_col1:
            denial_chart = create_denial_chart(claims)
            if denial_chart:
                st.plotly_chart(denial_chart, use_container_width=True)
            else:
                st.info("No denial reasons to display")
        
        with chart_col2:
            status_pie = create_status_pie(claims)
            if status_pie:
                st.plotly_chart(status_pie, use_container_width=True)
        
        # Claims table
        st.markdown("---")
        st.markdown("### 📋 Claims Details")
        
        if claims:
            # Convert to dataframe
            df = pd.DataFrame(claims)
            
            # Select and rename columns
            display_cols = {
                "claim_id": "Claim ID",
                "patient_name": "Patient",
                "patient_age": "Age",
                "diagnosis": "Diagnosis",
                "specialty": "Specialty",
                "service_date": "Date",
                "amount": "Amount",
                "status": "Status",
                "denial_reason": "Denial Reason",
                "similarity_score": "Match Score",
            }
            
            available_cols = [c for c in display_cols.keys() if c in df.columns]
            df_display = df[available_cols].rename(columns={c: display_cols[c] for c in available_cols})
            
            # Format amount
            if "Amount" in df_display.columns:
                df_display["Amount"] = df_display["Amount"].apply(lambda x: format_amount(x) if x else "N/A")
            
            # Format score
            if "Match Score" in df_display.columns:
                df_display["Match Score"] = df_display["Match Score"].apply(lambda x: f"{x:.3f}" if x else "N/A")
            
            # Add fraud flags
            fraud_flags = []
            for claim in claims:
                fraud = claim.get("fraud_result")
                if fraud and fraud.get("is_suspicious"):
                    fraud_flags.append("⚠️ " + ", ".join([f["flag_type"] for f in fraud.get("flags", [])]))
                else:
                    fraud_flags.append("")
            df_display["Fraud Flags"] = fraud_flags
            
            # Display with styling
            st.dataframe(
                df_display,
                use_container_width=True,
                height=400,
            )
        else:
            st.info("No claims found matching your query.")
        
        # Filters applied
        filters = result.get("filters_applied", {})
        with st.expander("🔧 Filters Applied"):
            st.json(filters)
        
        # Raw JSON toggle
        with st.expander("📄 Raw API Response"):
            st.json(result)
    
    else:
        st.error(f"Query failed: {result.get('error', 'Unknown error')}")

elif not query and search_clicked:
    st.warning("Please enter a query to search.")


# =============================================================================
# STATISTICS TAB
# =============================================================================

st.markdown("---")

with st.expander("📈 Dataset Statistics"):
    stats = get_statistics()
    
    if "error" not in stats:
        stat_col1, stat_col2, stat_col3 = st.columns(3)
        
        with stat_col1:
            st.metric("Total Claims", stats.get("total_claims", 0))
        
        with stat_col2:
            amount_stats = stats.get("amount_stats", {})
            st.metric("Avg Claim Amount", format_amount(amount_stats.get("mean", 0)))
        
        with stat_col3:
            fraud_stats = stats.get("fraud_stats", {})
            st.metric("Duplicate IDs", fraud_stats.get("duplicate_claim_ids", 0))
        
        # Status distribution
        st.markdown("#### Status Distribution")
        status_dist = stats.get("status_distribution", {})
        if status_dist:
            df_status = pd.DataFrame([
                {"Status": k, "Count": v}
                for k, v in status_dist.items()
            ])
            st.bar_chart(df_status.set_index("Status"))
        
        # Top denial reasons
        st.markdown("#### Top Denial Reasons")
        denial_reasons = stats.get("top_denial_reasons", {})
        if denial_reasons:
            for reason, count in list(denial_reasons.items())[:5]:
                st.write(f"• **{reason}**: {count} claims")
    else:
        st.info("Statistics unavailable. Make sure the API is running.")


# =============================================================================
# FOOTER
# =============================================================================

st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #888; font-size: 0.8rem;">
    <p>🏥 RAG-Powered Claims Query Assistant | Built for Hackathons</p>
    <p>Uses local LLM (GPT4All) + Sentence Transformers + FAISS | No paid APIs required</p>
</div>
""", unsafe_allow_html=True)
