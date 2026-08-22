# SuperKart-Deployment

Deployment scaffolding for the **SuperKart** sales-prediction model. Ships a Flask
inference API and a Streamlit UI, each in its own container.

## About this project

Showcase project: end-to-end path from a trained ML model to a deployable service.
The model itself is built in the accompanying notebook —
[`notebook/Full_Code_SuperKart_Model_Deployment_Notebook.ipynb`](notebook/Full_Code_SuperKart_Model_Deployment_Notebook.ipynb)
(HTML export also in `notebook/`). This repo takes the serialized pipeline from
that notebook and wraps it in an API + UI to demonstrate a realistic deployment
pattern.

## How the model was built

Summary of the notebook that produced `backend/superkart_model.joblib`:

- **Dataset** — 8,763 rows × 11 columns. No missing values, no duplicates.
  Columns: `Product_Weight`, `Product_Sugar_Content`, `Product_Allocated_Area`,
  `Product_Type`, `Product_MRP`, `Store_Id`, `Store_Establishment_Year`,
  `Store_Size`, `Store_Location_City_Type`, `Store_Type`,
  `Product_Store_Sales_Total`.
- **Problem** — regression. Target = `Product_Store_Sales_Total`
  (total revenue per product per store).
- **Feature engineering**
  - Normalized `Product_Sugar_Content` values (`reg` → `Regular`).
  - Extracted `Product_Id_char` (first two chars of `Product_Id`: `FD` / `DR` / `NC`).
  - Derived `Store_Age_Years` from `Store_Establishment_Year`.
  - Bucketed `Product_Type` into `Product_Type_Category`
    (`Perishables` vs `Non Perishables`).
  - Dropped `Product_Id`, `Product_Type`, `Store_Id`, `Store_Establishment_Year`
    after deriving from them.
- **Preprocessing** — `ColumnTransformer` with `OneHotEncoder` on all categoricals
  and `remainder='passthrough'` for numerics. No scaling (tree models are
  scale-invariant).
- **Split** — 80 / 20, `random_state=42` (7,010 train / 1,753 test).
- **Models compared** — Decision Tree Regressor and XGBoost Regressor, each as
  a base model and a tuned version via `GridSearchCV` (3-fold, `scoring='r2'`).
- **Winner — tuned XGBoost.** Hyperparameter grid covered `n_estimators`,
  `subsample`, `gamma`, `colsample_bytree`, `colsample_bylevel`.

| Model | RMSE | MAE | R² | MAPE |
|---|---:|---:|---:|---:|
| Tuned Decision Tree | 397.32 | 138.67 | 0.8617 | 4.91% |
| **Tuned XGBoost**   | **296.76** | **133.30** | **0.9228** | **4.78%** |

- **Serialization** — the fitted `Pipeline(ColumnTransformer → XGBRegressor)` is
  dumped with `joblib.dump()`. The Flask API loads that artifact at startup and
  passes a single-row DataFrame straight through the pipeline — no repeat
  encoding needed in the app.

## Architecture

```
┌────────────────────┐        HTTP JSON        ┌────────────────────┐
│  Streamlit (UI)    │  ────────────────────▶  │  Flask API         │
│  frontend/  :8501  │                         │  backend/   :7860  │
└────────────────────┘                         │  superkart_model   │
                                               │  .joblib (XGBoost) │
                                               └────────────────────┘
```

The frontend calls the backend at `http://backend:7860` — the hostname assumes
both containers run on a shared Docker network (see below).

## Project layout

```
backend/
  app.py                    # Flask API (single + batch predict)
  superkart_model.joblib    # Trained pipeline (loaded at startup)
  requirements.txt
  Dockerfile                # gunicorn -w 4 -b 0.0.0.0:7860
frontend/
  app.py                    # Streamlit UI
  requirements.txt
  Dockerfile                # streamlit run on :8501
```

## Run with Docker

Build and run both services on a shared network so the frontend can resolve
`backend` by name:

```bash
docker network create superkart

# Backend
docker build -t superkart-backend ./backend
docker run -d --name backend --network superkart -p 7860:7860 superkart-backend

# Frontend
docker build -t superkart-frontend ./frontend
docker run -d --name frontend --network superkart -p 8501:8501 superkart-frontend
```

Then open <http://localhost:8501>.

## Run locally (no Docker)

```bash
# Backend
cd backend
pip install -r requirements.txt
gunicorn -w 4 -b 0.0.0.0:7860 app:superkart_api

# Frontend (in a second shell) — point it at the local backend
cd frontend
pip install -r requirements.txt
BACKEND_URL=http://localhost:7860 streamlit run app.py
```

Note: `frontend/app.py` currently hard-codes `BACKEND_URL = "http://backend:7860"`.
For non-Docker use, edit that constant or refactor it to read from an env var.

## API

### `GET /`
Health check. Returns a plain-text welcome string.

### `POST /v1/predict`
Predict sales for a single product.

Request body:
```json
{
  "Product_Weight": 12.66,
  "Product_Sugar_Content": "Low Sugar",
  "Product_Allocated_Area": 0.027,
  "Product_MRP": 117.08,
  "Store_Size": "Medium",
  "Store_Location_City_Type": "Tier 2",
  "Store_Type": "Supermarket Type1",
  "Product_Id_char": "FD",
  "Store_Age_Years": 16,
  "Product_Type_Category": "Perishables"
}
```

Response:
```json
{ "Sales": 3421.87 }
```

Example:
```bash
curl -X POST http://localhost:7860/v1/predict \
  -H 'Content-Type: application/json' \
  -d @sample.json
```

### `POST /v1/predictbatch`
Predict sales for many rows via a CSV upload. The CSV must contain the same
columns as the single-predict payload.

Response: `{ "0": 3421.87, "1": 2894.10, ... }`

Example:
```bash
curl -X POST http://localhost:7860/v1/predictbatch \
  -F 'file=@products.csv'
```

## Input schema

| Field | Type | Example / allowed values |
|---|---|---|
| `Product_Weight` | float | `12.66` |
| `Product_Sugar_Content` | string | `Low Sugar`, `Regular`, `No Sugar` |
| `Product_Allocated_Area` | float | `0.027` |
| `Product_MRP` | float | `117.08` |
| `Store_Size` | string | `Small`, `Medium`, `High` |
| `Store_Location_City_Type` | string | `Tier 1`, `Tier 2`, `Tier 3` |
| `Store_Type` | string | `Supermarket Type1/2/3`, `Departmental Store`, `Food Mart` |
| `Product_Id_char` | string | `FD`, `DR`, `NC` |
| `Store_Age_Years` | int | `16` |
| `Product_Type_Category` | string | `Perishables`, `Non Perishables` |
