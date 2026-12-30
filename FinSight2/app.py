"""FinSight AI backend. All data is SYNTHETIC DEMO DATA generated locally."""
import os, io, json, time, uuid, sqlite3, threading, warnings
from typing import Optional
import numpy as np, pandas as pd, joblib
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse, FileResponse
from pydantic import BaseModel, Field
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, IsolationForest
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score, accuracy_score, precision_score,
                             recall_score, f1_score, roc_auc_score, confusion_matrix, silhouette_score)
from statsmodels.tsa.arima.model import ARIMA
try:
    from xgboost import XGBRegressor, XGBClassifier
except Exception:  # xgboost optional
    XGBRegressor = XGBClassifier = None
warnings.filterwarnings("ignore")

BASE = os.path.dirname(os.path.abspath(__file__))
DB = os.path.join(BASE, "data", "finsight.db"); os.makedirs(os.path.dirname(DB), exist_ok=True)
MODELS = os.path.join(BASE, "models"); os.makedirs(MODELS, exist_ok=True)
CACHE, JOBS, LOCK = {}, {}, threading.Lock()
SEGS = ["Startup", "SMB", "Enterprise", "Agency"]
SERV = ["Web Development", "Consulting", "Design", "Marketing", "Data Analytics"]
SIZES = ["Small", "Medium", "Large"]
DEFAULTS = {"currency": "INR", "reserve": "500000", "horizon": "6", "model": "auto"}

# ---------------------------------------------------------------- data generation
def generate():
    rng = np.random.default_rng(42)
    months = pd.date_range("2023-11-01", periods=36, freq="MS"); end = pd.Timestamp("2026-10-31")
    nc = 40
    cust = pd.DataFrame({"customer_id": [f"C{i:03d}" for i in range(nc)],
                         "segment": rng.choice(SEGS, nc, p=[.25, .35, .2, .2]), "delay": rng.normal(0, .7, nc)})
    w = np.array([(1 + .015 * k) * (1 + .2 * np.sin(2 * np.pi * mo.month / 12)) for k, mo in enumerate(months)])
    seg_eff = {"Startup": .5, "SMB": .2, "Enterprise": -.1, "Agency": .3}
    mu = {"Small": 10.3, "Medium": 11.3, "Large": 12.2}
    inv = []
    for k in range(1600):
        mo = months[rng.choice(36, p=w / w.sum())]; d = mo + pd.Timedelta(days=int(rng.integers(0, 28)))
        c = cust.iloc[int(rng.integers(nc))]; size = rng.choice(SIZES, p=[.5, .35, .15])
        amt = round(float(rng.lognormal(mu[size], .4) * (1.5 if c.segment == "Enterprise" else 1)), 2)
        terms = int(rng.choice([15, 30, 45, 60], p=[.15, .5, .25, .1]))
        z = (-1.0 + c.delay + seg_eff[c.segment] + .5 * (amt > 150000) - .2 * (terms == 15) + .3 * (terms >= 45)
             + .4 * (d.month in (3, 12)))
        late = rng.random() < 1 / (1 + np.exp(-z))
        days = terms + int(rng.integers(1, 45)) if late else terms - int(rng.integers(0, min(terms, 12)))
        pay = d + pd.Timedelta(days=days); due = d + pd.Timedelta(days=terms)
        if pay > end:
            pay, days = pd.NaT, np.nan
            status, label = ("Overdue", "Late") if due <= end else ("Pending", "Pending")
        else:
            status, label = ("Paid Late", "Late") if late else ("Paid On Time", "On Time")
        inv.append([f"INV{k+1:05d}", c.customer_id, c.segment, rng.choice(SERV), size, amt, d, due, pay, terms,
                    status, days, label])
    inv = pd.DataFrame(inv, columns=["invoice_id", "customer_id", "segment", "service", "size", "amount",
                                     "invoice_date", "due_date", "payment_date", "terms", "status",
                                     "days_to_payment", "label"])
    tx = []
    def add(date, typ, cat, party, amt):
        tx.append([date, typ, cat, f"{cat} - {party}", round(float(amt), 2), party,
                   rng.choice(["Bank Transfer", "UPI", "Card", "Cheque"])])
    for r in inv[inv.payment_date.notna()].itertuples():
        add(r.payment_date, "Income", "Project Revenue" if r.amount >= 100000 else "Client Payments", r.customer_id, r.amount)
    for t, mo in enumerate(months):
        g = 1 + .01 * t; dim = mo.days_in_month
        day = lambda: mo + pd.Timedelta(days=int(rng.integers(0, dim)))
        for _ in range(20): add(day(), "Income", "Client Payments", cust.customer_id[int(rng.integers(nc))], rng.uniform(3000, 15000))
        for _ in range(6): add(mo + pd.Timedelta(days=dim - 1), "Expense", "Salaries", f"V{int(rng.integers(1,7)):03d}", rng.uniform(45000, 90000) * g)
        add(mo, "Expense", "Rent", "V100", 120000)
        for _ in range(3): add(day(), "Expense", "Utilities", f"V{int(rng.integers(101,104))}", rng.uniform(8000, 15000))
        for _ in range(8): add(day(), "Expense", "Software Subscriptions", f"V{int(rng.integers(110,120))}", rng.uniform(2000, 25000))
        for _ in range(15): add(day(), "Expense", "Marketing", f"V{int(rng.integers(120,130))}", rng.uniform(5000, 40000) * (1.4 if mo.month in (10, 11) else 1))
        for _ in range(40): add(day(), "Expense", "Contractor Payments", f"V{int(rng.integers(130,170))}", rng.uniform(10000, 60000) * g)
        for _ in range(20): add(day(), "Expense", "Travel & Misc", f"V{int(rng.integers(170,190))}", rng.uniform(1000, 15000))
    t = pd.DataFrame(tx, columns=["date", "type", "category", "description", "amount", "party_id", "payment_method"])
    t = t[t.date <= end]
    exp_idx = t.index[t.type == "Expense"]
    for ix in rng.choice(exp_idx, 25, replace=False): t.loc[ix, "amount"] = round(t.loc[ix, "amount"] * rng.uniform(5, 10), 2)
    t = t.sort_values("date").reset_index(drop=True); t.insert(0, "transaction_id", [f"TXN{k+1:06d}" for k in range(len(t))])
    m = t.assign(month=t.date.dt.to_period("M").dt.to_timestamp()).pivot_table(index="month", columns="type", values="amount", aggfunc="sum", fill_value=0)
    m = pd.DataFrame({"month": m.index, "income": m["Income"].values, "expenses": m["Expense"].values}).reset_index(drop=True)
    m["net_cash_flow"] = m.income - m.expenses
    with sqlite3.connect(DB) as c:
        t.to_sql("transactions", c, if_exists="replace", index=False); inv.to_sql("invoices", c, if_exists="replace", index=False)
        m.to_sql("monthly", c, if_exists="replace", index=False)
        c.execute("create table if not exists settings(key text primary key, value text)")
        c.execute("create table if not exists experiments(id text primary key, ts text, problem text, algorithm text, params text, metrics text, seconds real, model_path text)")

def data():
    if "d" not in CACHE:
        ok = False
        if os.path.exists(DB):
            with sqlite3.connect(DB) as c:
                ok = c.execute("select count(*) from sqlite_master where name in ('transactions','invoices','monthly')").fetchone()[0] == 3
        if not ok: generate()
        with sqlite3.connect(DB) as c:
            c.execute("create table if not exists settings(key text primary key, value text)")
            c.execute("create table if not exists experiments(id text primary key, ts text, problem text, algorithm text, params text, metrics text, seconds real, model_path text)")
            t = pd.read_sql("select * from transactions", c, parse_dates=["date"])
            i = pd.read_sql("select * from invoices", c, parse_dates=["invoice_date", "due_date", "payment_date"])
            m = pd.read_sql("select * from monthly", c, parse_dates=["month"])
        CACHE["d"] = (t, i, m)
    return CACHE["d"]

def settings():
    data()
    with sqlite3.connect(DB) as c: s = dict(c.execute("select key,value from settings").fetchall())
    return {**DEFAULTS, **s}

def js(df): return json.loads(df.to_json(orient="records", date_format="iso"))
def filt(df, col, start, end):
    if start: df = df[df[col] >= pd.Timestamp(start)]
    if end: df = df[df[col] < pd.Timestamp(end) + pd.Timedelta(days=1)]
    return df

# ---------------------------------------------------------------- forecasting
def xfeat(h, j, mo): return [h[-1], h[-2], h[-3], np.sin(2 * np.pi * mo / 12), np.cos(2 * np.pi * mo / 12), j]
def reg_models():
    d = {"Linear Regression": lambda: LinearRegression(), "Random Forest": lambda: RandomForestRegressor(200, random_state=0)}
    if XGBRegressor: d["XGBoost"] = lambda: XGBRegressor(n_estimators=200, max_depth=3, learning_rate=.05, verbosity=0)
    d["ARIMA"] = None
    return d

def series_forecast(name, y, last_month, h, keep=None):
    y = np.asarray(y, float); n = len(y)
    if name == "ARIMA":
        f = ARIMA(y, order=(1, 1, 1)).fit().get_forecast(h)
        return np.asarray(f.predicted_mean), np.asarray(f.conf_int())
    mo = lambda j: ((last_month - 1 - (n - 1 - j)) % 12) + 1
    X = np.array([xfeat(list(y[:j][::-1]), j, mo(j)) for j in range(3, n)]); Y = y[3:]
    mdl = reg_models()[name](); mdl.fit(X, Y)
    if keep is not None: keep["model"] = mdl
    hist, out = list(y), []
    for s in range(h):
        v = float(mdl.predict(np.array([xfeat(list(hist[::-1]), n + s, ((last_month + s) % 12) + 1)]))[0]); out.append(v); hist.append(v)
    return np.array(out), None

def reg_metrics(a, p):
    return {"mae": float(mean_absolute_error(a, p)), "rmse": float(np.sqrt(mean_squared_error(a, p))), "r2": float(r2_score(a, p))}

def holdout(name, y, months, test=6):
    p, _ = series_forecast(name, y[:-test], months[-test - 1].month, test)
    return reg_metrics(y[-test:], p), p

def forecast(h):
    key = f"fc{h}"
    if key in CACHE: return CACHE[key]
    _, _, m = data(); inc, exp = m.income.values, m.expenses.values; months = list(m.month)
    metrics, fcs = {}, {}
    fm = [(months[-1] + pd.DateOffset(months=k + 1)).strftime("%Y-%m") for k in range(h)]
    for name in reg_models():
        mi, pi = holdout(name, inc, months); me, pe = holdout(name, exp, months)
        mn = reg_metrics(inc[-6:] - exp[-6:], pi - pe)
        metrics[name] = {"income": mi, "expenses": me, "net": mn}
        fi, ci = series_forecast(name, inc, months[-1].month, h); fe, ce = series_forecast(name, exp, months[-1].month, h)
        f = {"months": fm, "income": fi.tolist(), "expenses": fe.tolist(), "net": (fi - fe).tolist()}
        if ci is not None: f["income_ci"] = ci.tolist(); f["expenses_ci"] = ce.tolist()
        fcs[name] = f
    score = {k: v["income"]["rmse"] / inc[-6:].mean() + v["expenses"]["rmse"] / exp[-6:].mean() for k, v in metrics.items()}
    best = min(score, key=score.get)
    res = {"history": {"months": [x.strftime("%Y-%m") for x in months], "income": inc.tolist(), "expenses": exp.tolist(), "net": (inc - exp).tolist()},
           "metrics": metrics, "forecasts": fcs, "best": best, "holdout_months": 6,
           "note": "Metrics: chronological hold-out of the last 6 months, forecast recursively from training data only. ARIMA provides 95% intervals; ML models do not. LSTM is not included in this build."}
    CACHE[key] = res; return res

def shortage(h, model):
    _, _, m = data(); r = forecast(h); f = r["forecasts"][model]; reserve = float(settings()["reserve"])
    pos = float(m.net_cash_flow.tail(12).sum()); out = []
    for mo, n in zip(f["months"], f["net"]):
        pos += n; out.append({"month": mo, "net": n, "projected_position": pos, "below_reserve": pos < reserve})
    return {"reserve": reserve, "start_position_proxy": float(m.net_cash_flow.tail(12).sum()), "months": out}

# ---------------------------------------------------------------- payment classification
NUM, CAT = ["amount", "terms", "month", "hist_rate", "prior_n"], ["segment", "service", "size"]
def clf_prep():
    if "clf_d" in CACHE: return CACHE["clf_d"]
    _, i, _ = data()
    d = i[i.label != "Pending"].sort_values("invoice_date").reset_index(drop=True).copy()
    d["y"] = (d.label == "Late").astype(int); d["month"] = d.invoice_date.dt.month
    grp = {k: g for k, g in i[i.payment_date.notna()].groupby("customer_id")}; hr, hn = [], []
    for r in d.itertuples():  # only outcomes already known (paid) at this invoice's date -> no leakage
        g = grp.get(r.customer_id)
        p = g[g.payment_date <= r.invoice_date] if g is not None else []
        hr.append((p.label == "Late").mean() if len(p) else np.nan); hn.append(len(p))
    d["hist_rate"], d["prior_n"] = hr, hn
    cut = int(.8 * len(d)); CACHE["clf_d"] = (d[:cut], d[cut:]); return CACHE["clf_d"]

def clf_models():
    d = {"Logistic Regression": lambda: LogisticRegression(max_iter=1000), "Decision Tree": lambda: DecisionTreeClassifier(max_depth=5, random_state=0),
         "Random Forest": lambda: RandomForestClassifier(300, min_samples_leaf=5, random_state=0)}
    if XGBClassifier: d["XGBoost"] = lambda: XGBClassifier(n_estimators=200, max_depth=3, learning_rate=.05, eval_metric="logloss", verbosity=0)
    d["ANN (MLP)"] = lambda: MLPClassifier((32, 16), max_iter=500, early_stopping=True, random_state=0)
    return d

def clf_pipe(model):
    pre = ColumnTransformer([("n", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), NUM),
                             ("c", OneHotEncoder(handle_unknown="ignore"), CAT)])
    return Pipeline([("p", pre), ("m", model)])

def clf_train(name):
    tr, te = clf_prep(); pipe = clf_pipe(clf_models()[name]()); pipe.fit(tr[NUM + CAT], tr.y)
    pr = pipe.predict_proba(te[NUM + CAT])[:, 1]; pred = (pr >= .5).astype(int)
    met = {"accuracy": accuracy_score(te.y, pred), "precision": precision_score(te.y, pred, zero_division=0), "recall": recall_score(te.y, pred, zero_division=0),
           "f1": f1_score(te.y, pred, zero_division=0), "roc_auc": roc_auc_score(te.y, pr), "confusion_matrix": confusion_matrix(te.y, pred).tolist(),
           "train_rows": len(tr), "test_rows": len(te), "test_late_rate": float(te.y.mean())}
    return pipe, {k: (float(v) if not isinstance(v, list) else v) for k, v in met.items()}

def clf_all():
    if "clf" not in CACHE:
        res, pipes = {}, {}
        for n in clf_models(): pipes[n], res[n] = clf_train(n)
        CACHE["clf"] = (pipes, res)
    return CACHE["clf"]

class Inv(BaseModel):
    amount: float = Field(gt=0, le=1e9); segment: str; service: str; size: str
    terms: int = Field(ge=1, le=180); month: int = Field(ge=1, le=12)
    customer_id: Optional[str] = None; model: str = "Random Forest"

# ---------------------------------------------------------------- anomalies / clustering
def exp_features():
    t, _, _ = data(); e = t[t.type == "Expense"].copy()
    e["ratio"] = e.amount / e.groupby("category").amount.transform("median")
    X = np.c_[np.log(e.amount), np.log(e.ratio)]; return e, X

def anomalies(contamination=.02):
    e, X = exp_features(); iso = IsolationForest(contamination=contamination, random_state=0).fit(X)
    e["score"] = -iso.score_samples(X); e["flag"] = iso.predict(X) == -1; med = e.groupby("category").amount.median()
    def why(r):
        if r.ratio >= 2: return f"{r.ratio:.1f}x the median {r.category} transaction (median {med[r.category]:,.0f})"
        if r.ratio <= .4: return f"Far below the typical {r.category} amount"
        return "Unusual amount pattern for its category"
    f = e[e.flag].sort_values("score", ascending=False).copy(); f["reason"] = f.apply(why, axis=1); return e, f

def month_profiles():
    t, _, _ = data(); e = t[t.type == "Expense"].assign(month=lambda d: d.date.dt.to_period("M").dt.to_timestamp())
    p = e.pivot_table(index="month", columns="category", values="amount", aggfunc="sum", fill_value=0); return p

# ---------------------------------------------------------------- health + insights
def health():
    t, i, m = data(); l, p = m.tail(12), m.iloc[-24:-12]; cl = lambda x: float(np.clip(x, 0, 1))
    inc, ex = l.income.sum(), l.expenses.sum(); rg = inc / p.income.sum() - 1; eg = ex / p.expenses.sum() - 1
    due = i[(i.due_date > i.due_date.max() - pd.Timedelta(days=365)) & (i.label != "Pending")]; ot = float((due.label == "On Time").mean())
    od = float(i[i.status == "Overdue"].amount.sum()); mm = lambda d: (d.net_cash_flow.sum() / d.income.sum())
    comps = [
        ("Cash flow stability", 100 * cl(1 - l.net_cash_flow.std() / l.income.mean() / .5), .15, f"Net cash flow volatility is {l.net_cash_flow.std()/l.income.mean():.0%} of average monthly income."),
        ("Revenue consistency", 100 * cl(1 - l.income.std() / l.income.mean() / .5), .10, f"Monthly income varies by {l.income.std()/l.income.mean():.0%} around its average."),
        ("Revenue growth", 100 * cl(.5 + rg * 2.5), .15, f"Revenue changed {rg:+.1%} vs the previous 12 months."),
        ("Expense management", 100 * (.7 * cl((1 - ex / inc) / .4) + .3 * cl(.5 + (rg - eg) * 2.5)), .20, f"Expenses are {ex/inc:.0%} of revenue; expenses grew {eg:+.1%} vs revenue {rg:+.1%}."),
        ("Payment collection", 100 * ot, .15, f"{ot:.0%} of invoices due in the last 12 months were paid on time."),
        ("Outstanding invoices", 100 * cl(1 - od / (2 * l.income.mean())), .10, f"Overdue invoices total {od:,.0f}, i.e. {od/l.income.mean():.1f} months of income."),
        ("Profitability trend", 100 * cl(.5 + (mm(m.tail(6)) - mm(m.iloc[-12:-6])) * 5), .15, f"Net margin last 6 months {mm(m.tail(6)):.1%} vs {mm(m.iloc[-12:-6]):.1%} in the 6 before.")]
    out = [{"factor": a, "score": round(b, 1), "weight": c, "contribution": round(b * c, 1), "explanation": d} for a, b, c, d in comps]
    tot = round(sum(x["contribution"] for x in out), 1)
    return {"score": tot, "rating": "Strong" if tot >= 70 else "Fair" if tot >= 45 else "At risk", "factors": out,
            "note": "Indicative score from a transparent weighted formula on the demo data; not financial advice."}

def insights():
    t, i, m = data(); out = []; add = lambda *a: out.append(dict(zip(["title", "explanation", "metrics", "action", "priority"], a)))
    e = m.expenses.values; ch = e[-1] / e[-2] - 1
    if abs(ch) >= .1: add("Expenses " + ("rose" if ch > 0 else "fell") + f" {abs(ch):.0%} month over month", "Latest full month vs the one before.",
                          {"latest": round(e[-1]), "previous": round(e[-2])}, "Review the largest categories for the month.", "High" if ch > .15 else "Medium")
    o = i[i.status.isin(["Overdue", "Pending"])]; byc = o.groupby("customer_id").amount.sum().sort_values(ascending=False)
    if len(byc) >= 3:
        sh = byc.head(3).sum() / byc.sum(); add(f"Top 3 customers hold {sh:.0%} of outstanding invoices", "Collection risk is concentrated.",
                          {"outstanding": round(byc.sum()), "top3": {k: round(v) for k, v in byc.head(3).items()}}, "Follow up with these customers first.", "High" if sh > .3 else "Medium")
    fc = forecast(6); best = fc["best"]; sh = shortage(6, best); low = [x for x in sh["months"] if x["below_reserve"]]
    if low: add("Projected cash position falls below the reserve", f"{best} forecast (cash position is a proxy: last-12-month net + forecast net).",
                {"first_month": low[0]["month"], "min_position": round(min(x['projected_position'] for x in low)), "reserve": sh["reserve"]}, "Delay discretionary spend or accelerate collections.", "High")
    ex = month_profiles(); a, b = ex.tail(6).sum(), ex.iloc[-12:-6].sum(); rg = m.income.tail(6).sum() / m.income.iloc[-12:-6].sum() - 1
    for cat in (a / b - 1).sort_values(ascending=False).index[:2]:
        g = a[cat] / b[cat] - 1
        if g > max(rg, 0) + .05: add(f"{cat} is growing faster than revenue", "Last 6 months vs the prior 6.", {"category_growth": f"{g:+.1%}", "revenue_growth": f"{rg:+.1%}"}, f"Check whether {cat} spend is justified.", "Medium")
    paid = i[i.payment_date.notna()]; late = paid[paid.label == "Late"]
    if len(late): add(f"{len(late)/len(paid):.0%} of paid invoices were settled late", "Late payments delay cash collection.",
                      {"avg_days_late": round(float((late.days_to_payment - late.terms).mean()), 1), "overdue_now": int((i.status == "Overdue").sum())}, "Use shorter terms or reminders for habitual late payers.", "Medium")
    _, f = anomalies(); add(f"{len(f)} expense transactions flagged as statistical outliers", "Isolation Forest flags; not confirmed errors or fraud.",
                            {"largest": round(float(f.amount.max()))}, "Review flagged transactions in Expense Intelligence.", "Low")
    return sorted(out, key=lambda x: ["High", "Medium", "Low"].index(x["priority"]))

# ---------------------------------------------------------------- API
app = FastAPI(title="FinSight AI")
@app.get("/")
def home(): return FileResponse(os.path.join(BASE, "static", "index.html"))

@app.get("/api/overview")
def overview(start: Optional[str] = None, end: Optional[str] = None):
    t, i, m = data(); t = filt(t, "date", start, end); i = filt(i, "invoice_date", start, end)
    if t.empty: raise HTTPException(400, "No transactions in the selected date range")
    pv = t.assign(month=t.date.dt.to_period("M").dt.to_timestamp()).pivot_table(index="month", columns="type", values="amount", aggfunc="sum", fill_value=0)
    for c in ("Income", "Expense"):
        if c not in pv: pv[c] = 0.0
    mo = pd.DataFrame({"month": pv.index.strftime("%Y-%m"), "income": pv.Income.values, "expenses": pv.Expense.values})
    mo["net"] = mo.income - mo.expenses; mo["growth"] = mo.income.pct_change().fillna(0) * 100
    rev, ex = float(t[t.type == "Income"].amount.sum()), float(t[t.type == "Expense"].amount.sum())
    out = i[i.status.isin(["Overdue", "Pending"])]
    cats = t[t.type == "Expense"].groupby("category").amount.sum().sort_values(ascending=False)
    alerts = [x for x in insights() if x["priority"] in ("High", "Medium")][:4]
    return {"kpis": {"revenue": rev, "expenses": ex, "net_profit": rev - ex, "outstanding": float(out.amount.sum()), "outstanding_count": len(out),
                     "avg_invoice": float(i.amount.mean()) if len(i) else 0, "monthly_growth": float(mo.growth.iloc[-1]) if len(mo) > 1 else 0},
            "monthly": js(mo), "categories": [{"category": k, "amount": float(v)} for k, v in cats.items()],
            "collection": i.status.value_counts().rename_axis("status").reset_index(name="count").to_dict("records"),
            "summary": {"position": f"Net profit {rev-ex:,.0f} on revenue {rev:,.0f} (margin {(rev-ex)/rev:.1%}).",
                        "revenue_trend": f"Latest month income {mo.income.iloc[-1]:,.0f} ({mo.growth.iloc[-1]:+.1f}% MoM).",
                        "expense_trend": f"Largest expense category: {cats.index[0]} ({cats.iloc[0]/ex:.0%} of expenses)."},
            "alerts": alerts, "range": {"start": str(t.date.min().date()), "end": str(t.date.max().date())}}

def tx_filter(start, end, category, type, min_amount, max_amount):
    t = filt(data()[0], "date", start, end)
    if category: t = t[t.category == category]
    if type: t = t[t.type == type]
    if min_amount is not None: t = t[t.amount >= min_amount]
    if max_amount is not None: t = t[t.amount <= max_amount]
    return t

@app.get("/api/transactions")
def transactions(start: str = None, end: str = None, category: str = None, type: str = None, min_amount: float = None,
                 max_amount: float = None, limit: int = 100, offset: int = 0):
    t = tx_filter(start, end, category, type, min_amount, max_amount)
    return {"total": len(t), "rows": js(t.iloc[offset: offset + min(limit, 1000)]),
            "stats": js(t.groupby("type").amount.describe().reset_index())}

def csv_resp(df, name):
    b = io.StringIO(); df.to_csv(b, index=False)
    return StreamingResponse(iter([b.getvalue()]), media_type="text/csv", headers={"Content-Disposition": f"attachment; filename={name}.csv"})

@app.get("/api/transactions.csv")
def tx_csv(start: str = None, end: str = None, category: str = None, type: str = None, min_amount: float = None, max_amount: float = None):
    return csv_resp(tx_filter(start, end, category, type, min_amount, max_amount), "transactions_SYNTHETIC")

@app.get("/api/export/{name}.csv")
def export(name: str):
    d = dict(zip(["transactions", "invoices", "monthly"], data()))
    if name not in d: raise HTTPException(404, "Unknown dataset")
    return csv_resp(d[name], f"{name}_SYNTHETIC")

@app.get("/api/analytics")
def analytics(start: str = None, end: str = None):
    t = filt(data()[0], "date", start, end); inc = t[t.type == "Income"]
    pv = t.assign(month=t.date.dt.to_period("M").dt.to_timestamp().dt.strftime("%Y-%m")).pivot_table(index="month", columns="type", values="amount", aggfunc="sum", fill_value=0).reset_index()
    pv["net"] = pv.Income - pv.Expense; pv["margin"] = pv.net / pv.Income
    return {"monthly": js(pv), "categories": js(t.groupby(["type", "category"]).amount.sum().reset_index()),
            "customers": js(inc.groupby("party_id").amount.sum().sort_values(ascending=False).head(10).reset_index()),
            "stats": js(t.groupby("type").amount.describe().reset_index()), "category_list": sorted(data()[0].category.unique())}

@app.get("/api/forecast")
def api_forecast(horizon: int = 6, model: str = "auto"):
    if horizon not in (3, 6, 12): raise HTTPException(400, "horizon must be 3, 6 or 12")
    r = forecast(horizon); mdl = r["best"] if model == "auto" else model
    if mdl not in r["forecasts"]: raise HTTPException(400, f"Unknown model. Options: {list(r['forecasts'])}")
    return {**r, "selected": mdl, "shortage": shortage(horizon, mdl)}

@app.get("/api/payment/models")
def pay_models():
    _, res = clf_all(); tr, te = clf_prep()
    return {"results": res, "best": max(res, key=lambda k: res[k]["roc_auc"]), "options": {"segment": SEGS, "service": SERV, "size": SIZES},
            "split": f"Chronological: first {len(tr)} invoices train, last {len(te)} test. Features exclude payment status/date/days-to-payment."}

@app.post("/api/payment/predict")
def pay_predict(b: Inv):
    pipes, res = clf_all()
    if b.model not in pipes: raise HTTPException(400, f"Unknown model. Options: {list(pipes)}")
    for k, opts in (("segment", SEGS), ("service", SERV), ("size", SIZES)):
        if getattr(b, k) not in opts: raise HTTPException(422, f"{k} must be one of {opts}")
    _, i, _ = data(); hr, hn = np.nan, 0
    if b.customer_id:
        g = i[(i.customer_id == b.customer_id) & i.payment_date.notna()]
        if g.empty: raise HTTPException(404, "Customer has no paid invoice history")
        hr, hn = float((g.label == "Late").mean()), len(g)
    row = pd.DataFrame([{**b.model_dump(), "hist_rate": hr, "prior_n": hn}])[NUM + CAT]
    p = float(pipes[b.model].predict_proba(row)[0, 1])
    return {"probability_late": p, "prediction": "Likely Late" if p >= .5 else "Likely On Time", "model": b.model,
            "used_customer_history": bool(b.customer_id), "model_roc_auc": res[b.model]["roc_auc"]}

@app.get("/api/expenses")
def expenses():
    e, f = anomalies(); ex = month_profiles(); share = ex.div(ex.sum(axis=1), axis=0)
    km = KMeans(3, n_init=10, random_state=0).fit(share.values); share["c"] = km.labels_
    clusters = [{"cluster": int(c), "month_list": [x.strftime("%Y-%m") for x in share.index[km.labels_ == c]],
                 "avg_monthly_spend": float(ex.sum(axis=1)[km.labels_ == c].mean()), "top_category": share[share.c == c].drop(columns="c").mean().idxmax()} for c in range(3)]
    for c in clusters: c["months"] = len(c["month_list"])
    spikes = []
    for cat in ex.columns:
        r = ex[cat] / ex[cat].rolling(3).mean().shift(1)
        for mo, v in r[r > 1.5].items(): spikes.append({"month": mo.strftime("%Y-%m"), "category": cat, "increase_vs_3m_avg": float(v - 1)})
    cols = ["transaction_id", "date", "category", "amount", "score", "reason"]
    return {"flagged": js(f[cols]), "n_expenses": len(e), "silhouette": float(silhouette_score(share.drop(columns="c").values, km.labels_)),
            "clusters": clusters, "spikes": sorted(spikes, key=lambda x: -x["increase_vs_3m_avg"])[:15],
            "high_value": js(e.nlargest(10, "amount")[["transaction_id", "date", "category", "amount"]]),
            "monthly_compare": js(ex.tail(2).T.reset_index().rename(columns={ex.index[-2]: "previous", ex.index[-1]: "latest"}).rename(columns=str)),
            "disclaimer": "Flags are statistical outliers, not confirmed fraud."}

@app.get("/api/financial-health")
def api_health(): return health()
@app.get("/api/insights")
def api_insights(): return insights()

@app.get("/api/settings")
def get_settings(): return settings()
class SettingsIn(BaseModel):
    currency: Optional[str] = None; reserve: Optional[float] = Field(None, ge=0); horizon: Optional[int] = None; model: Optional[str] = None
@app.post("/api/settings")
def set_settings(s: SettingsIn):
    if s.horizon is not None and s.horizon not in (3, 6, 12): raise HTTPException(400, "horizon must be 3, 6 or 12")
    if s.currency and s.currency not in ("INR", "USD", "EUR", "GBP"): raise HTTPException(400, "Unsupported currency")
    with sqlite3.connect(DB) as c:
        for k, v in s.model_dump(exclude_none=True).items(): c.execute("insert or replace into settings values(?,?)", (k, str(v)))
    for k in [k for k in CACHE if k.startswith("fc")]: CACHE.pop(k)
    return settings()
@app.post("/api/reset")
def reset():
    generate(); CACHE.clear(); data(); return {"ok": True, "transactions": len(data()[0]), "invoices": len(data()[1]), "months": len(data()[2])}

# ---------------------------------------------------------------- ML lab
LAB = {"regression": list(reg_models()), "classification": list(clf_models()), "clustering": ["K-Means"],
       "anomaly": ["Isolation Forest"], "deep_learning": ["ANN payment classifier", "Autoencoder anomaly detector"]}
@app.get("/api/lab/options")
def lab_options(): return {"problems": LAB, "note": "Deep learning uses scikit-learn MLPs. TensorFlow/LSTM is not included in this build."}

class Train(BaseModel):
    problem: str; algorithm: str; target: str = "income"; k: int = Field(3, ge=2, le=8); contamination: float = Field(.02, gt=0, le=.2)
    hidden: str = "32,16"; max_iter: int = Field(300, ge=50, le=2000)

def run_lab(b: Train):
    _, i, m = data(); mp = None
    if b.problem == "regression":
        y = (m.income if b.target == "income" else m.expenses).values; keep = {}
        met, _ = holdout(b.algorithm, y, list(m.month)); series_forecast(b.algorithm, y, m.month.iloc[-1].month, 1, keep); met["test_months"] = 6; obj = keep.get("model")
    elif b.problem == "classification":
        obj, met = clf_train(b.algorithm)
    elif b.problem == "clustering":
        sh = month_profiles(); sh = sh.div(sh.sum(axis=1), axis=0); obj = KMeans(b.k, n_init=10, random_state=0).fit(sh.values)
        met = {"k": b.k, "silhouette": float(silhouette_score(sh.values, obj.labels_)), "inertia": float(obj.inertia_), "cluster_sizes": np.bincount(obj.labels_).tolist()}
    elif b.problem == "anomaly":
        e, f = anomalies(b.contamination); obj = None; met = {"flagged": len(f), "total_expenses": len(e), "max_score": float(f.score.max()), "contamination": b.contamination}
    elif b.algorithm.startswith("ANN"):
        try: hid = tuple(int(x) for x in b.hidden.split(","))
        except ValueError: raise ValueError("hidden must look like 32,16")
        tr, te = clf_prep(); obj = clf_pipe(MLPClassifier(hid, max_iter=b.max_iter, random_state=0)); obj.fit(tr[NUM + CAT], tr.y)
        pr = obj.predict_proba(te[NUM + CAT])[:, 1]; pred = (pr >= .5).astype(int); nn = obj.named_steps["m"]
        met = {"accuracy": accuracy_score(te.y, pred), "f1": f1_score(te.y, pred), "roc_auc": roc_auc_score(te.y, pr), "epochs": int(nn.n_iter_),
               "final_loss": float(nn.loss_curve_[-1]), "loss_curve": [float(x) for x in nn.loss_curve_[::max(1, len(nn.loss_curve_) // 30)]]}
    else:
        e, X = exp_features(); Xs = StandardScaler().fit_transform(X); obj = MLPRegressor(hidden_layer_sizes=(8, 2, 8), max_iter=b.max_iter, random_state=0).fit(Xs, Xs)
        err = ((obj.predict(Xs) - Xs) ** 2).mean(axis=1); thr = np.quantile(err, 1 - b.contamination); _, f = anomalies(b.contamination)
        flagged = set(e.transaction_id[err >= thr]); iso = set(f.transaction_id)
        met = {"flagged": len(flagged), "threshold": float(thr), "final_loss": float(obj.loss_), "epochs": int(obj.n_iter_), "overlap_with_isolation_forest": len(flagged & iso)}
    if obj is not None:
        mp = os.path.join(MODELS, f"{b.problem}_{b.algorithm.split()[0]}_{int(time.time())}.joblib"); joblib.dump(obj, mp)
    return {k: (float(v) if isinstance(v, (np.floating,)) else v) for k, v in met.items()}, mp

def job(jid, b):
    t0 = time.time()
    try:
        JOBS[jid]["stage"] = "training"; met, mp = run_lab(b); sec = time.time() - t0
        with sqlite3.connect(DB) as c:
            c.execute("insert into experiments values(?,?,?,?,?,?,?,?)", (jid, time.strftime("%Y-%m-%d %H:%M:%S"), b.problem, b.algorithm, json.dumps(b.model_dump()), json.dumps(met), sec, mp))
        JOBS[jid].update(status="done", metrics=met, seconds=sec, model_path=mp)
    except Exception as ex: JOBS[jid].update(status="error", error=str(ex))

@app.post("/api/lab/train")
def lab_train(b: Train):
    if b.problem not in LAB or b.algorithm not in LAB[b.problem]: raise HTTPException(400, f"Invalid problem/algorithm. Options: {LAB}")
    if b.target not in ("income", "expenses"): raise HTTPException(400, "target must be income or expenses")
    data(); jid = uuid.uuid4().hex[:8]; JOBS[jid] = {"status": "running", "stage": "queued", "started": time.time(), "problem": b.problem, "algorithm": b.algorithm}
    threading.Thread(target=job, args=(jid, b), daemon=True).start(); return {"job_id": jid}

@app.get("/api/lab/jobs/{jid}")
def lab_job(jid: str):
    if jid not in JOBS: raise HTTPException(404, "Unknown job")
    return {**JOBS[jid], "elapsed": time.time() - JOBS[jid]["started"]}

@app.get("/api/lab/experiments")
def lab_exps():
    data()
    with sqlite3.connect(DB) as c: df = pd.read_sql("select * from experiments order by ts desc limit 50", c)
    df["metrics"] = df.metrics.apply(json.loads); df["params"] = df.params.apply(json.loads); return js(df)
