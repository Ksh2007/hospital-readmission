# Deploy and publish

## 1. Test on your computer
Follow "Run locally" in the README, then open http://localhost:8501.

## 2. Push to GitHub
Create an empty public repo named `hospital-readmission` (no README), then, inside this folder:

    git init
    git add .
    git commit -m "Readmission risk model, API and app"
    git branch -M main
    git remote add origin https://github.com/YOUR_USERNAME/hospital-readmission.git
    git push -u origin main

Check that `models/readmission_model.joblib` is on GitHub and no patient CSV is.

## 3. Deploy the API on Render
1. Sign in at render.com with GitHub, choose New > Web Service, and pick the repo.
2. Language: Python 3. Branch: main.
3. Build command: `pip install -r requirements.txt`
4. Start command: `uvicorn api.main:app --host 0.0.0.0 --port $PORT`
5. Instance type: Free. Create the service.
6. Open `https://YOUR-SERVICE.onrender.com/docs` and try `/predict`.

## 4. Deploy the app on Streamlit Community Cloud
1. Sign in at share.streamlit.io with GitHub and create an app from the repo.
2. Branch `main`, main file path `app/streamlit_app.py`.
3. Advanced settings: Python 3.14. In Secrets, paste:

       API_URL = "https://YOUR-SERVICE.onrender.com"

4. Deploy, then test both tabs.

## 5. Finish
- Replace the two ADD_ links in README.md, then commit and push.
- Take a screenshot of the live `/docs` page, save it as `assets/api_docs.png`, and add `![API](assets/api_docs.png)` under "App".
- Add a repo description, topics (machine-learning, fastapi, streamlit, xgboost, healthcare) and the app link.
- Pin the repo on your GitHub profile.
- Post on LinkedIn: the problem, one finding, one limitation, the app link and a short screen recording.

## Problems
- First request is slow: the free Render service sleeps after 15 idle minutes and takes about a minute to wake. Open the API link before a demo.
- Model fails to load: package versions differ from training. Keep the pinned versions, or retrain and commit the new model.
- App cannot reach the API: check the API_URL secret.
