#!/bin/bash
cd /repo
pip install uvicorn[standard]
pip install fastapi
uvicorn app:app --host 0.0.0.0 --port 8501
