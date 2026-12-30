# FinSight AI (MVP)
Financial analytics, cash-flow forecasting, late-payment prediction, expense anomaly detection, health score and insights.
**All data is SYNTHETIC DEMO DATA**, generated on first start (5,600+ transactions, 1,600 invoices, 36 months).

## Run
```
pip install -r requirements.txt
uvicorn app:app --port 8000
```
Open http://localhost:8000 (first load of Forecast / Payment Prediction trains models, a few seconds). API docs: /docs

## Stack and notes
- Backend: FastAPI, pandas, scikit-learn, XGBoost (optional), statsmodels (ARIMA), SQLite (`data/finsight.db`).
- Frontend: a single static page (vanilla JS + Chart.js from a CDN), not React/TypeScript.
- Deep learning uses scikit-learn MLPs (ANN classifier, autoencoder). No TensorFlow, no LSTM in this build.
- Forecasts: chronological 6-month hold-out, recursive multi-step, no shuffling. Only ARIMA gives confidence intervals.
- Payment features never include status, payment date or days-to-payment; customer history only uses invoices already paid at the invoice date.
- Anomalies are statistical outliers, not confirmed fraud. Health score is an indicative weighted formula.
