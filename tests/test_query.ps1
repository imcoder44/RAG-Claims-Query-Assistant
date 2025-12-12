# PowerShell script to test the API with example queries
# Usage: .\tests\test_query.ps1

$API_URL = "http://localhost:8000"

Write-Host "=" * 60 -ForegroundColor Cyan
Write-Host "Claims Query Assistant - API Tests" -ForegroundColor Cyan
Write-Host "=" * 60 -ForegroundColor Cyan

# Check if API is running
Write-Host "`nChecking API health..." -ForegroundColor Yellow
try {
    $health = Invoke-RestMethod -Uri "$API_URL/health" -Method Get
    Write-Host "API Status: $($health.status)" -ForegroundColor Green
    Write-Host "Index Size: $($health.index_size) claims" -ForegroundColor Green
    Write-Host "LLM Available: $($health.llm_available)" -ForegroundColor Green
} catch {
    Write-Host "ERROR: API is not running. Start with: uvicorn backend.app:app --port 8000" -ForegroundColor Red
    exit 1
}

# Test queries
$queries = @(
    "Show me denied claims for diabetes patients last quarter",
    "Claims denied for missing pre-authorization in Cardiology",
    "Any suspicious duplicate claims in the last month?",
    "Approved claims over $5000",
    "What are the top denial reasons?"
)

foreach ($query in $queries) {
    Write-Host "`n" + "-" * 60 -ForegroundColor Gray
    Write-Host "Query: $query" -ForegroundColor White
    Write-Host "-" * 60 -ForegroundColor Gray
    
    try {
        $body = @{
            query = $query
            top_k = 3
            use_llm = $true
            include_fraud_check = $true
        } | ConvertTo-Json
        
        $response = Invoke-RestMethod -Uri "$API_URL/query" -Method Post -Body $body -ContentType "application/json"
        
        Write-Host "`nAnswer:" -ForegroundColor Green
        Write-Host $response.answer
        
        Write-Host "`nMatches: $($response.total_matches)" -ForegroundColor Yellow
        Write-Host "Processing Time: $($response.processing_time_ms)ms" -ForegroundColor Yellow
        
        if ($response.claims.Count -gt 0) {
            Write-Host "`nTop Claims:" -ForegroundColor Cyan
            foreach ($claim in $response.claims[0..2]) {
                Write-Host "  [$($claim.claim_id)] $($claim.status) - $($claim.diagnosis) - $($claim.denial_reason)"
            }
        }
        
        if ($response.fraud_summary.suspicious_count -gt 0) {
            Write-Host "`n⚠️  Fraud Alert: $($response.fraud_summary.suspicious_count) suspicious claims found!" -ForegroundColor Red
        }
        
    } catch {
        Write-Host "ERROR: $($_.Exception.Message)" -ForegroundColor Red
    }
}

Write-Host "`n" + "=" * 60 -ForegroundColor Cyan
Write-Host "Tests Complete!" -ForegroundColor Green
Write-Host "=" * 60 -ForegroundColor Cyan
