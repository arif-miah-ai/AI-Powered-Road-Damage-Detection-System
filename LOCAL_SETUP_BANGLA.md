# Beta local setup
1. Extract the beta ZIP into a new location; keep V1 and Drive training backup.
2. Anaconda Prompt থেকে beta roadvision-ai folder ওপেন করুন।
3. conda activate roadvision-ai
4. python -m pip install -r requirements-test.txt
5. python -m unittest discover -s tests -v
6. python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
7. আলাদা prompt থেকে conda activate roadvision-ai এবং একই project folder-এ python -m streamlit run app.py
8. http://localhost:8501 এ real prediction ও model status যাচাই করুন।
9. README অনুসারে GitHub, Render এবং Streamlit deploy করুন।
10. Training complete হলে final checkpoint + metrics একসঙ্গে update করুন।
এটি beta: 28 epoch completed, checkpoint 27, final test pending. Existing V1 backup মুছবেন না।
