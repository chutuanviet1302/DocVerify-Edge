# Start DocVerify-Edge locally (FastAPI + Web Demo on :8000, Streamlit HITL UI on :8501)
Write-Host "Starting DocVerify-Edge API & Web Demo at http://localhost:8000 ..." -ForegroundColor Cyan
$apiProc = Start-Process -FilePath "python" -ArgumentList "-m", "uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000" -PassThru

Start-Sleep -Seconds 3
Write-Host "Starting Streamlit HITL Console at http://localhost:8501 ..." -ForegroundColor Green
$uiProc = Start-Process -FilePath "python" -ArgumentList "-m", "streamlit", "run", "ui/hitl_app.py", "--server.port", "8501", "--server.headless", "true" -PassThru

Write-Host ""
Write-Host "DocVerify-Edge is running!" -ForegroundColor Yellow
Write-Host "  - Web Demo & REST API : http://localhost:8000"
Write-Host "  - Swagger OpenAPI Docs: http://localhost:8000/docs"
Write-Host "  - Streamlit HITL UI   : http://localhost:8501"
Write-Host ""
Write-Host "Press Enter to stop both services..."
Read-Host | Out-Null

Stop-Process -Id $apiProc.Id, $uiProc.Id -ErrorAction SilentlyContinue
