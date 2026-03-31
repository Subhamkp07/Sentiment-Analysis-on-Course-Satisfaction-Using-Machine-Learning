@echo off
title Sentiment Analysis Dashboard
color 0B

echo ============================================
echo   Sentiment Analysis - Course Satisfaction
echo   NLP ^& Machine Learning Dashboard
echo ============================================
echo.

:: Navigate to project directory
cd /d "%~dp0"

:: Check if virtual environment exists
if not exist ".venv\Scripts\activate.bat" (
    echo [!] Virtual environment not found. Creating one...
    python -m venv .venv
    echo [+] Virtual environment created.
    echo.
)

:: Activate virtual environment
echo [*] Activating virtual environment...
call .venv\Scripts\activate.bat
echo [+] Virtual environment activated.
echo.

:: Install dependencies
echo [*] Checking dependencies...
pip install -r requirements.txt --quiet
echo [+] Dependencies are ready.
echo.

:: Check if analysis has been run
if not exist "output\final_analysis_data.csv" (
    echo [!] Analysis data not found. Running main.py first...
    echo     This may take a few minutes on the first run.
    echo.
    python main.py
    echo.
    echo [+] Analysis complete.
    echo.
)

:: Start the Flask dashboard
echo ============================================
echo   Starting Dashboard Server...
echo   Open: http://localhost:5000
echo   Press Ctrl+C to stop the server
echo ============================================
echo.
python app.py

:: Keep window open if app crashes
echo.
echo [!] Server stopped.
pause
