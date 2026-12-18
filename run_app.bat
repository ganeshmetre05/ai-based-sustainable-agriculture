@echo off
title AI-Based Sustainable Agriculture and Disease Detection
cd /d "%~dp0"
echo Starting Streamlit app...
start "" http://localhost:8501
".venv\Scripts\streamlit.exe" run app.py --server.port 8501
pause
