# CodeAlpha_CreditScoring

End-to-end Credit Scoring Machine Learning web application built with **Flask**, **Scikit-learn**, **Joblib**, and **Gunicorn**, ready for **Render** deployment.

## Project Structure
```text
CodeAlpha_CreditScoring/
├── app.py                  # Flask API + Web UI (auto-trains if model.pkl is missing)
├── train.py                # Standalone script to train & save models/model.pkl
├── templates/
│   └── index.html          # Dark-theme prediction dashboard
├── models/
│   └── .gitkeep            # Place your trained model.pkl here
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
│   └── CodeAlpha_Credit_Scoring.ipynb
├── screenshots/
├── model_metadata.json
├── requirements.txt
├── Procfile
├── render.yaml
└── .gitignore
```

## Deploy to Render
1. Push this folder to a GitHub repository named `CodeAlpha_CreditScoring`.
2. Go to [Render](https://render.com) → **New +** → **Web Service** → connect your GitHub repo.
3. Configure:
   - **Runtime:** Python
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `gunicorn app:app`
4. Click **Deploy Web Service**.

*Note:* If you run `notebooks/CodeAlpha_Credit_Scoring.ipynb` in Google Colab, place the generated `models/model.pkl` into `models/` before pushing. If `models/model.pkl` is not present on first request, `app.py` automatically downloads the UCI German Credit dataset, trains the pipeline, and saves `models/model.pkl`.

## Endpoints
- `GET /` — Interactive HTML prediction form
- `POST /predict` — Form or JSON prediction endpoint
- `GET /health` — Health check endpoint
