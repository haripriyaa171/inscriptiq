@echo off
REM run once:  pip install -r requirements.txt
python tests\test_smoke.py
streamlit run app.py
