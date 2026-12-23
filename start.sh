#!/bin/bash
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 &
sleep 3
python -m streamlit run frontend.py --server.port 7860 --server.address 0.0.0.0