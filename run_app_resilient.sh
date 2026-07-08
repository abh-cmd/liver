#!/bin/bash
cd "C:/Users/ASUS/Downloads/liver_streamlit_app"
while true; do
    echo "=== Starting Streamlit server: $(date) ===" >> streamlit.log
    python -m streamlit run app.py --server.headless true --server.port 8501 >> streamlit.log 2>&1
    echo "=== Server exited (code $?), restarting in 2s: $(date) ===" >> streamlit.log
    sleep 2
done
