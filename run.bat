# ==========================================
# run.bat - Start RAG System (Windows)
# ==========================================

@echo off
echo ========================================
echo     Starting RAG System Components
echo ========================================

REM Check if virtual environment exists
if not exist venv (
    echo Creating virtual environment...
    python -m venv venv
)

REM Activate virtual environment
call venv\Scripts\activate.bat

REM Check if dependencies are installed
python -c "import fastapi" 2>nul
if errorlevel 1 (
    echo Installing dependencies...
    pip install -r requirements.txt
)

REM Start Elasticsearch with Docker
echo Starting Elasticsearch...
docker-compose up -d elasticsearch

REM Wait for Elasticsearch to be ready
echo Waiting for Elasticsearch to be ready...
set count=0
:wait_loop
set /a count+=1
if %count% gtr 30 goto wait_done
curl -s http://localhost:9200 >nul 2>&1
if %errorlevel%==0 goto wait_done
timeout /t 2 /nobreak >nul
echo .
goto wait_loop
:wait_done
echo Elasticsearch is ready!

REM Start FastAPI in new window
echo Starting FastAPI server...
start "FastAPI Server" cmd /k python api\main.py

REM Wait a moment for API to start
timeout /t 3 /nobreak >nul

REM Start Streamlit
echo Starting Streamlit UI...
echo ========================================
echo System is starting at:
echo   API: http://localhost:8000
echo   UI:  http://localhost:8501
echo ========================================
echo Close this window to stop all services

streamlit run ui\streamlit_app.py

REM Cleanup
echo Shutting down services...
docker-compose down