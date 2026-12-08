# CrimeIQ: AI-Powered Crime Intelligence, Forecasting and Analytics Platform

B.Tech capstone project (University of Calcutta, 2026), built by Titas Sarangi and Arco Das.

CrimeIQ analyses NCRB crime data for 19 Indian metropolitan cities and 10 crime types (2014-2023, 1,900 records) and combines forecasting, clustering, semantic search and a natural-language assistant.

## Features
- **Forecasting:** Facebook Prophet time-series forecasts per city and crime type, with confidence intervals.
- **Risk clustering:** K-Means (k=4) groups cities into LOW / MEDIUM / HIGH / CRITICAL risk tiers.
- **Semantic search:** Sentence Transformers (`all-MiniLM-L6-v2`) embeddings stored in PostgreSQL with pgvector.
- **AI assistant:** a LangGraph multi-agent workflow. Llama 3.1 8B (Groq) routes the intent and Llama 3.3 70B (Groq) writes the analysis.
- **Reports and dashboard:** FastAPI backend, Streamlit frontend, PDF report generation.

## Results
| Evaluation | Result |
|---|---|
| Forecasting (Prophet, walk-forward, train 2014-2020, test 2021-2023, 190 series) | Mean MAE 306.1, median MAPE 39.4% |
| Random-split baselines (for comparison only) | XGBoost RMSE 300.4, Random Forest 332.7, Gradient Boosting 976.7, Linear Regression 1798.4 |
| City clustering | Silhouette score 0.51 |
| Semantic vs keyword search (8 queries) | P@1 1.00 vs 0.38 |
| Intent routing (30 queries) | 93.3% |

Prophet was chosen over the random-split models because random splits leak time order, while walk-forward validation respects it and Prophet also gives confidence intervals.

## Project structure
- `app/`: FastAPI backend (agents, routes, services, tools, workflows)
- `frontend/`: Streamlit dashboard
- `scripts/`: database setup, ingestion, chunk generation, model training
- `notebooks/`: model comparison, Prophet evaluation and search evaluation (with outputs)

## Setup
1. Install PostgreSQL with the pgvector extension and create a database.
2. `pip install -r requirements.txt`
3. Copy `.env.example` to `.env` and fill in `DATABASE_URL` and `GROQ_API_KEY`.
4. Put the NCRB dataset in `data/raw/` and `data/processed/` (see `app/config.py` for the expected file names). The dataset is not included in this repository.
5. Run `python scripts/setup_db.py`, then `python scripts/ingest_dataset.py`, `python scripts/generate_chunks.py` and `python scripts/train_models.py`.
6. Start the backend: `uvicorn app.main:app --port 8000`
7. Start the dashboard: `streamlit run frontend/streamlit_app.py`

## Note
The notebooks are included as exported markdown with their outputs in `notebooks/Notebook_results.md`.
