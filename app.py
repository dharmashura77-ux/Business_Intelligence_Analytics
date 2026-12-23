"""Intelligent Business Analytics. Run: streamlit run app.py"""
import html, io, warnings
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest, RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from statsmodels.tsa.holtwinters import ExponentialSmoothing

warnings.filterwarnings("ignore")
KEYWORDS = {"revenue": ["revenue", "sales", "amount"], "profit": ["profit"], "cost": ["cost", "expense"],
            "quantity": ["quantity", "qty", "units"], "product": ["product", "item"], "category": ["category"],
            "region": ["region", "state", "location", "branch"], "salesperson": ["salesperson", "rep", "agent"],
            "customer": ["customer", "client"], "department": ["department"], "date": ["date", "month"]}

# ---------- Data ----------
@st.cache_data(show_spinner="Reading file…")
def read_file(data, name, sheet=None):
    if name.lower().endswith(".csv"):
        try:
            return pd.read_csv(io.BytesIO(data))
        except UnicodeDecodeError:
            return pd.read_csv(io.BytesIO(data), encoding="latin-1")
    return pd.read_excel(io.BytesIO(data), sheet_name=sheet)

def to_number(s):
    return pd.to_numeric(s.astype("string").str.replace(r"RM|[$£€,%\s]", "", regex=True), errors="coerce")

def parse_dates(s):
    return pd.to_datetime(s, errors="coerce", format="mixed", dayfirst=True)

def auto_types(df):
    df = df.copy()
    df.columns = df.columns.astype(str)
    for c in df.select_dtypes("object"):
        v = df[c].dropna().astype(str)
        if len(v) and v.str.contains(r"\d{1,4}[-/]\d{1,2}[-/]\d{1,4}").mean() > 0.9:
            # ISO dates are year-first; others are read day-first (Malaysian convention)
            iso = v.str.match(r"\d{4}-").all()
            df[c] = pd.to_datetime(df[c], errors="coerce", format="mixed", dayfirst=not iso)
    return df

def kinds(df):
    num = [c for c in df.select_dtypes("number") if not (c.lower().endswith("id") and df[c].is_unique)]
    date = list(df.select_dtypes(["datetime", "datetimetz"]))
    other = [c for c in df if c not in df.select_dtypes("number") and c not in date]
    cat = [c for c in other if df[c].nunique() <= max(20, len(df) * 0.5)]
    return num, cat, date, [c for c in other if c not in cat]

def fields(df):
    num, cat, date, text = kinds(df)
    found = {}
    for role, words in KEYWORDS.items():
        pool = num if role in ("revenue", "profit", "cost", "quantity") else date if role == "date" else cat + text
        for c in pool:
            tokens = c.lower().replace("_", " ").replace("-", " ").split()
            if any(w in tokens or (len(w) > 3 and w in c.lower()) for w in words):
                found[role] = c
                break
    return found

def outliers(s):
    q1, q3 = s.quantile([0.25, 0.75])
    return (s < q1 - 1.5 * (q3 - q1)) | (s > q3 + 1.5 * (q3 - q1))

def quality(df):
    rows, bad_cols, n = [], set(), max(len(df), 1)
    def add(issue, col, count, action, consistency=False):
        if count:
            share = count / n
            rows.append((issue, col, int(count), "High" if share > .2 else "Medium" if share > .05 else "Low", action))
            if consistency:
                bad_cols.add(col)
    for c in df:
        add("Missing values", c, df[c].isna().sum(), "Fill or remove after review")
        if df[c].dtype == "object":
            v = df[c].dropna().astype(str)
            add("Extra spaces", c, (v != v.str.strip()).sum(), "Trim whitespace", True)
            norm = v.str.strip().str.lower()
            variants = v.str.strip().groupby(norm).transform("nunique")
            add("Inconsistent capitalisation", c, (variants > 1).sum(), "Standardise case", True)
            numeric = to_number(v).notna().mean() if len(v) else 0
            if numeric > .5:
                add("Numbers stored as text / mixed types", c, len(v), "Convert to number", True)
        elif pd.api.types.is_numeric_dtype(df[c]):
            s = df[c].dropna()
            add("IQR outliers", c, outliers(s).sum(), "Verify; do not delete automatically")
            if len(s) > 10 and s.std() > 0:
                add("Z-score > 3", c, (np.abs(stats.zscore(s)) > 3).sum(), "Verify")
    add("Duplicate rows", "All", df.duplicated().sum(), "Preview, then remove")
    keys = [c for c in df if not c.lower().endswith("id")]
    if 0 < len(keys) < df.shape[1]:
        add("Potential duplicates (ignoring ID)", "All but ID", df.duplicated(keys).sum(), "Verify")
    complete = 1 - df.isna().sum().sum() / max(df.size, 1)
    score = 40 * complete + 30 * (1 - df.duplicated().sum() / n) + 30 * (1 - len(bad_cols) / max(df.shape[1], 1))
    return pd.DataFrame(rows, columns=["Issue", "Column", "Records", "Severity", "Suggested action"]), round(score, 1)

# ---------- Insights ----------
def insights(df, f):
    out = []
    def add(finding, evidence, meaning, impact, action):
        out.append(dict(Finding=finding, Evidence=evidence, Interpretation=meaning, Implication=impact, Action=action))
    rev, prof, cost = f.get("revenue"), f.get("profit"), f.get("cost")
    df = df.copy()
    if not prof and rev and cost:
        prof = "Profit (derived)"
        df[prof] = df[rev] - df[cost]
    if rev:
        add("Total revenue", f"{df[rev].sum():,.2f} from {df[rev].count():,} records (column: {rev})",
            "Baseline scale of activity.", "Anchor for targets.", "Compare with budget or prior period.")
    if rev and prof and df[rev].sum():
        margin = df[prof].sum() / df[rev].sum()
        add(f"Overall margin is {margin:.1%}", f"Profit {df[prof].sum():,.2f} on revenue {df[rev].sum():,.2f}",
            "Share of revenue kept after the recorded costs.", "Drives cash available to reinvest.",
            "Confirm which costs are included.")
        losses = int((df[prof] < 0).sum())
        if losses:
            add(f"{losses:,} loss-making records", f"Combined loss {df.loc[df[prof] < 0, prof].sum():,.2f}",
                "Some transactions destroy value. Causes are not established.", "Margin leakage.",
                "Review pricing, discounts and costs on these records.")
    measure = rev or prof or f.get("quantity")
    for role in ("product", "category", "region", "salesperson", "customer", "department"):
        col = f.get(role)
        if not (measure and col) or df[col].nunique() < 2:
            continue
        g = df.groupby(col)[measure].sum().sort_values(ascending=False)
        share = f"{g.iloc[0] / g.sum():.1%} of total" if (g >= 0).all() and g.sum() else "share not meaningful"
        add(f"{g.index[0]} leads by {role}", f"{measure}: {g.iloc[0]:,.2f} ({share}); lowest is {g.index[-1]} at {g.iloc[-1]:,.2f}",
            "Performance is uneven. Totals do not adjust for size or time.", "Concentration risk and improvement room.",
            f"Investigate what differs between {g.index[0]} and {g.index[-1]}.")
    if measure and f.get("date"):
        m = df.dropna(subset=[f["date"]]).set_index(f["date"])[measure].resample("MS").sum()
        if len(m) > 1 and m.iloc[-2]:
            change = (m.iloc[-1] - m.iloc[-2]) / abs(m.iloc[-2])
            add(f"Latest month changed {change:+.1%}", f"{m.index[-2]:%b %Y}: {m.iloc[-2]:,.2f}; {m.index[-1]:%b %Y}: {m.iloc[-1]:,.2f}",
                "May reflect an incomplete latest month.", "Early warning signal.", "Check month completeness first.")
    customer = f.get("customer")
    if customer:
        counts = df[customer].value_counts()
        if (counts > 1).any():
            add(f"{(counts > 1).mean():.1%} of customers appear more than once", f"{(counts > 1).sum()} of {len(counts)}",
                "A proxy for repeat purchase, assuming one row per order.", "Retention matters.", "Validate the row definition.")
    num = kinds(df)[0]
    if len(num) > 1:
        corr = df[num].corr().where(np.triu(np.ones((len(num), len(num))), 1).astype(bool)).stack()
        if len(corr):
            a, b = corr.abs().idxmax()
            add(f"{a} and {b} move together", f"Pearson r = {corr[(a, b)]:.2f}", "Association only, not causation.",
                "Possible driver or calculated field.", "Test before acting on it.")
    missing = df.isna().sum()
    if missing.sum():
        add("Data is incomplete", f"{missing.sum():,} missing cells; most in {missing.idxmax()} ({missing.max():,})",
            "Results use only available values.", "Totals may be understated.", "Fix capture at source.")
    return out[:10]

def report(name, df, f):
    issues, score = quality(df)
    esc = lambda x: html.escape(str(x))
    items = insights(df, f)
    body = [f"<h1>Management report: {esc(name)}</h1><h2>Executive summary</h2><ul>",
            *[f"<li>{esc(i['Finding'])}: {esc(i['Evidence'])}</li>" for i in items[:5]], "</ul>",
            f"<h2>Dataset overview</h2><p>{len(df):,} rows, {df.shape[1]} columns. Quality score {score}/100.</p>",
            "<h2>Data quality</h2>", issues.to_html(index=False), "<h2>Statistics</h2>", df.describe().round(2).to_html(),
            "<h2>Insights, risks, opportunities and actions</h2>", pd.DataFrame(items).to_html(index=False)]
    num, cat, date, _ = kinds(df)
    if num:
        measure = f.get("revenue", num[0])
        figs = []
        if date:
            m = df.dropna(subset=[date[0]]).set_index(date[0])[measure].resample("MS").sum().reset_index()
            figs.append(px.line(m, x=date[0], y=measure, title=f"Monthly {measure}"))
        if cat:
            g = df.groupby(cat[0])[measure].sum().nlargest(10).reset_index()
            figs.append(px.bar(g, x=cat[0], y=measure, title=f"Top {cat[0]} by {measure}"))
        body += ["<h2>Trends and charts</h2>", *[x.to_html(full_html=False, include_plotlyjs="cdn") for x in figs]]
    body.append("<h2>Limitations</h2><p>Automated, rule-based analysis of the supplied records only. "
                "It does not establish causes. Verify before making decisions.</p>")
    return ("<meta charset='utf-8'><style>body{font-family:sans-serif;margin:32px}table{border-collapse:collapse;"
            "font-size:12px}td,th{border:1px solid #ccc;padding:4px}</style>" + "".join(body))

def excel_bytes(df):
    buf = io.BytesIO()
    df.to_excel(buf, index=False)
    return buf.getvalue()

# ---------- Pages ----------
def overview(df, raw, f):
    num, cat, date, text = kinds(df)
    cols = st.columns(4)
    for i, (k, v) in enumerate({"Rows": len(df), "Columns": df.shape[1], "Missing cells": int(df.isna().sum().sum()),
                                "Duplicates": int(df.duplicated().sum()), "Numeric": len(num),
                                "Categorical": len(cat), "Date": len(date), "Text": len(text)}.items()):
        cols[i % 4].metric(k, f"{v:,}", border=True)
    st.caption(f"Memory: {df.memory_usage(deep=True).sum() / 1e6:.2f} MB. Detected fields: "
               + (", ".join(f"{k} = {v}" for k, v in f.items()) or "none"))
    st.dataframe(pd.DataFrame({"Column": df.columns, "Data type": df.dtypes.astype(str).values,
                               "Non-null": df.count().values, "Missing": df.isna().sum().values,
                               "Unique": df.nunique().values}), hide_index=True)
    view = st.radio("Records", ["First 5", "First 10", "First 20", "Last 5", "All"], horizontal=True)
    st.dataframe(df if view == "All" else df.tail(5) if view == "Last 5" else df.head(int(view.split()[1])))

def explorer(df, raw, f):
    num, cat, date, _ = kinds(df)
    data = df
    with st.expander("Filters"):
        for c in st.multiselect("Filter columns", cat):
            data = data[data[c].isin(st.multiselect(c, data[c].dropna().unique()) or data[c].unique())]
        if date:
            d = st.selectbox("Date column", date)
            if data[d].notna().any():
                span = st.date_input("Date range", (data[d].min().date(), data[d].max().date()))
                if len(span) == 2 and st.checkbox("Apply date range"):
                    data = data[data[d].dt.date.between(*span)]
    chart = st.selectbox("Chart", ["Bar", "Horizontal bar", "Line", "Area", "Pie", "Donut", "Scatter", "Bubble",
                                   "Histogram", "Box", "Heatmap", "Treemap"])
    if not num or data.empty:
        st.info("Charts need at least one numeric column and some rows.")
        return
    a, b, c = st.columns(3)
    x = a.selectbox("X-axis / category", num if chart in ("Scatter", "Bubble", "Histogram") else list(df))
    y = b.selectbox("Y-axis (numeric)", num)
    group = c.selectbox("Group / second category", [None] + [g for g in cat if g != x])
    if chart in ("Scatter", "Bubble"):
        size = y
        if chart == "Bubble":
            size = st.selectbox("Bubble size", num)
            data = data[data[size] > 0]
        fig = px.scatter(data, x=x, y=y, color=group, size=size if chart == "Bubble" else None)
    elif chart == "Histogram":
        fig = px.histogram(data, x=x, color=group)
    elif chart == "Box":
        fig = px.box(data, x=group, y=y)
    else:
        agg = a.selectbox("Aggregation", ["sum", "mean", "median", "count", "min", "max", "std"])
        keys = [x] + ([group] if group else [])
        value = f"{agg} of {y}"
        g = data.groupby(keys, dropna=False)[y].agg(agg).rename(value).reset_index()
        order = b.selectbox("Sort", ["By X", "Value high to low", "Value low to high"])
        if order != "By X":
            g = g.sort_values(value, ascending=order == "Value low to high")
        if chart in ("Pie", "Donut", "Treemap"):
            if (g[value].dropna() < 0).any():
                st.warning("This chart cannot show negative values. Choose a bar chart.")
                return
            fig = (px.treemap(g, path=keys, values=value) if chart == "Treemap"
                   else px.pie(g, names=x, values=value, hole=.5 if chart == "Donut" else 0))
        elif chart == "Heatmap":
            if not group:
                st.info("Choose a second category for the heatmap.")
                return
            fig = px.imshow(g.pivot(index=group, columns=x, values=value), text_auto=".3s", aspect="auto")
        elif chart == "Horizontal bar":
            fig = px.bar(g, x=value, y=x, color=group, orientation="h", barmode="group")
        else:
            draw = {"Bar": px.bar, "Line": px.line, "Area": px.area}[chart]
            fig = draw(g, x=x, y=value, color=group)
            if chart == "Bar":
                fig.update_layout(barmode="group")
    st.plotly_chart(fig)

def quality_page(df, raw, f):
    issues, score = quality(df)
    st.metric("Data quality score", f"{score}/100", border=True)
    st.caption("40 points completeness + 30 points unique rows + 30 points columns free of text/type problems. "
               "Outliers are reported but not penalised.")
    st.dataframe(issues, hide_index=True)
    st.write(f"Rows with any missing value: {int(df.isna().any(axis=1).sum()):,}")
    st.dataframe(df[df.isna().any(axis=1)].head(200))

def cleaning(df, raw, f):
    ops = ["Drop rows with missing values", "Fill missing", "Remove duplicates", "Trim spaces", "Change case",
           "Find and replace", "Convert type", "Rename column", "Remove columns", "Remove rows", "Keep filtered rows", "Edit a value"]
    op = st.selectbox("Operation", ops)
    col = st.selectbox("Column", list(df))
    new = df.copy()
    if op == "Fill missing":
        how = st.selectbox("Method", ["Mean", "Median", "Mode", "Custom"])
        custom = st.text_input("Custom value") if how == "Custom" else None
    elif op == "Change case":
        how = st.selectbox("Case", ["title", "lower", "upper"])
    elif op == "Convert type":
        how = st.selectbox("Convert to", ["number", "datetime", "category"])
    elif op in ("Find and replace", "Keep filtered rows", "Edit a value"):
        old = st.text_input("Find / equals") if op != "Edit a value" else None
        value = st.text_input("New value") if op != "Keep filtered rows" else None
        row = st.number_input("Row position (from 0)", 0, len(df) - 1) if op == "Edit a value" else 0
    elif op == "Rename column":
        value = st.text_input("New name")
    elif op == "Remove columns":
        many = st.multiselect("Columns to remove", list(df))
    elif op == "Remove rows":
        many = st.multiselect("Row labels to remove", list(df.index))
    if st.button("Preview change"):
        if op == "Drop rows with missing values":
            new = new.dropna(subset=[col])
        elif op == "Fill missing":
            if how in ("Mean", "Median"):
                new[col] = new[col].fillna(getattr(new[col], how.lower())())
            else:
                fill = new[col].mode().iloc[0] if how == "Mode" else custom
                if how == "Custom" and pd.api.types.is_numeric_dtype(new[col]):
                    fill = float(custom)
                elif how == "Custom" and pd.api.types.is_datetime64_any_dtype(new[col]):
                    fill = pd.to_datetime(custom, dayfirst=True)
                new[col] = new[col].fillna(fill)
        elif op == "Remove duplicates":
            st.write("Duplicate rows", new[new.duplicated(keep=False)])
            new = new.drop_duplicates()
        elif op in ("Trim spaces", "Change case"):
            method = "strip" if op == "Trim spaces" else how
            new[col] = new[col].map(lambda v: getattr(v, method)() if isinstance(v, str) else v)
        elif op == "Find and replace":
            new[col] = new[col].astype("string").replace(old, value).astype("object").where(new[col].notna())
        elif op == "Convert type":
            new[col] = to_number(new[col]).astype(float) if how == "number" else parse_dates(new[col]) if how == "datetime" else new[col].astype("category")
            st.warning(f"Values that could not be converted: {int(new[col].isna().sum() - df[col].isna().sum())}")
        elif op == "Rename column":
            if not value or value in new:
                raise ValueError("Enter a new, unused column name.")
            new = new.rename(columns={col: value})
        elif op == "Remove columns":
            new = new.drop(columns=many)
        elif op == "Remove rows":
            new = new.drop(index=many)
        elif op == "Keep filtered rows":
            new = new[new[col].astype(str) == old]
        elif op == "Edit a value":
            typed = float(value) if pd.api.types.is_numeric_dtype(new[col]) else value
            if pd.api.types.is_integer_dtype(new[col]):
                new[col] = new[col].astype(float)
            new.iloc[int(row), new.columns.get_loc(col)] = typed
        st.session_state.pending = (op, new)
    if "pending" in st.session_state:
        label, preview = st.session_state.pending
        st.subheader(f"Preview: {label}")
        st.write(f"Shape {df.shape} → {preview.shape}; missing {int(df.isna().sum().sum())} → {int(preview.isna().sum().sum())}")
        st.dataframe(preview.head(100))
        a, b = st.columns(2)
        if a.button("Apply", type="primary"):
            st.session_state.df = preview
            st.session_state.log.append(f"{label}: {df.shape} → {preview.shape}")
            del st.session_state.pending
            st.rerun()
        if b.button("Reject"):
            del st.session_state.pending
            st.rerun()
    st.subheader("Change log")
    st.write(st.session_state.log or "No changes yet.")
    with st.expander("Compare original and cleaned"):
        a, b = st.columns(2)
        a.write(f"Original {raw.shape}"); a.dataframe(raw.head(100))
        b.write(f"Cleaned {df.shape}"); b.dataframe(df.head(100))
    if st.button("Reset to original"):
        st.session_state.df, st.session_state.log = auto_types(raw), []
        st.session_state.pop("pending", None)
        st.rerun()

def statistics(df, raw, f):
    num, cat, date, _ = kinds(df)
    if num:
        st.subheader("Numeric profile")
        d = df[num]
        t = d.describe(percentiles=[.05, .25, .5, .75, .95]).T
        t = t.assign(median=d.median(), mode=d.mode().iloc[0], variance=d.var(), skew=d.skew(), kurtosis=d.kurt(), unique=d.nunique())
        st.dataframe(t)
        c = st.selectbox("Distribution of", num)
        st.plotly_chart(px.histogram(df, x=c, marginal="box"))
    if len(num) > 1:
        method = st.radio("Correlation", ["pearson", "spearman"], horizontal=True)
        st.plotly_chart(px.imshow(df[num].corr(method=method), text_auto=".2f", zmin=-1, zmax=1, color_continuous_scale="RdBu"))
        st.caption("Correlation does not establish causation.")
    if cat:
        c = st.selectbox("Category", cat)
        freq = df[c].value_counts().rename("Count").to_frame()
        freq["Percent"] = (freq["Count"] / freq["Count"].sum() * 100).round(2)
        freq["Rare (<5%)"] = freq["Percent"] < 5
        st.dataframe(freq)
        if num:
            y = st.selectbox("Compare measure", num)
            st.plotly_chart(px.box(df, x=c, y=y))
    if date:
        c = st.selectbox("Date", date)
        s = df[c].dropna()
        if len(s):
            st.write(f"{s.min():%d %b %Y} to {s.max():%d %b %Y} ({(s.max() - s.min()).days} days), "
                     f"{s.nunique()} unique, {int(df[c].isna().sum())} missing")
        if num and len(s):
            y = st.selectbox("Trend measure", num)
            freq = st.radio("Period", ["Monthly", "Quarterly", "Yearly"], horizontal=True)
            t = df.dropna(subset=[c]).set_index(c)[y].resample({"Monthly": "MS", "Quarterly": "QS", "Yearly": "YS"}[freq]).sum()
            st.plotly_chart(px.line(t.reset_index(), x=c, y=y, markers=True))
            change = t.pct_change().replace([np.inf, -np.inf], np.nan) * 100
            z = (change - change.mean()) / change.std()
            st.dataframe(pd.DataFrame({y: t, "Change %": change.round(1), "Unusual": z.abs() > 2}))

def business(df, raw, f):
    with st.expander("Check or change the detected business fields"):
        for role in KEYWORDS:
            opts = [None] + list(df)
            if role in ("revenue", "profit", "cost", "quantity"):
                opts = [None] + kinds(df)[0]
            elif role == "date":
                opts = [None] + kinds(df)[2]
            pick = st.selectbox(role.title(), opts, index=opts.index(f.get(role)) if f.get(role) in opts else 0)
            f = {**f, role: pick}
    f = {k: v for k, v in f.items() if v}
    st.session_state.fields = f
    items = insights(df, f)
    if not items:
        st.info("Not enough evidence for findings. Map business fields above.")
    for n, item in enumerate(items, 1):
        with st.expander(f"{n}. {item['Finding']}", expanded=n <= 3):
            for k in ("Evidence", "Interpretation", "Implication", "Action"):
                st.markdown(f"**{k}:** " + str(item[k]).replace("$", "\\$"))

def visuals(df, raw, f):
    num, cat, date, _ = kinds(df)
    if not num:
        st.info("No numeric columns. Showing category counts.")
        for c in cat[:3]:
            st.plotly_chart(px.bar(df[c].value_counts().head(15), title=f"Records by {c}"))
        return
    y = f.get("revenue", num[0])
    if date:
        t = df.dropna(subset=[date[0]]).set_index(date[0])[y].resample("MS").sum()
        if len(t):
            st.plotly_chart(px.line(t.reset_index(), x=date[0], y=y, title=f"Monthly {y}", markers=True))
            st.caption(f"Highest month: {t.idxmax():%b %Y} ({t.max():,.2f}).")
    if cat:
        g = df.groupby(cat[0])[y].sum().nlargest(10)
        if len(g):
            st.plotly_chart(px.bar(g.reset_index(), x=cat[0], y=y, title=f"Top {cat[0]} by {y}"))
            st.caption(f"{g.index[0]} is highest at {g.iloc[0]:,.2f}.")
    st.plotly_chart(px.histogram(df, x=y, marginal="box", title=f"Distribution and outliers of {y}"))
    st.caption(f"Median {df[y].median():,.2f}; {int(outliers(df[y].dropna()).sum())} IQR outliers.")

def advanced(df, raw, f):
    num, cat, date, _ = kinds(df)
    mode = st.radio("Analysis", ["Clustering", "Prediction", "Forecasting", "Anomalies"], horizontal=True)
    if mode in ("Clustering", "Anomalies"):
        cols = st.multiselect("Numeric features", num, num[:3])
        data = df[cols].dropna() if cols else df.iloc[:0]
        if len(data) < 20 or len(cols) < (2 if mode == "Clustering" else 1):
            st.warning("Needs 20+ complete rows (and 2+ features for clustering).")
            return
        X = StandardScaler().fit_transform(data)
        if mode == "Clustering":
            k = st.slider("Clusters", 2, 8, 3)
            if len(np.unique(X, axis=0)) <= k:
                st.warning("Too few distinct records for that many clusters.")
                return
            labels = KMeans(k, n_init=10, random_state=42).fit_predict(X)
            st.metric("Silhouette (closer to 1 is better separated)", f"{silhouette_score(X, labels):.2f}")
            out = data.assign(Cluster=labels.astype(str))
            st.plotly_chart(px.scatter(out, x=cols[0], y=cols[1], color="Cluster"))
            st.write("Group averages and sizes")
            st.dataframe(out.groupby("Cluster")[cols].mean().assign(Records=out.Cluster.value_counts()))
        else:
            share = st.slider("Expected anomaly share", .01, .15, .05)
            flag = IsolationForest(contamination=share, random_state=42).fit_predict(X) == -1
            z = pd.DataFrame(np.abs(X), index=data.index, columns=cols)
            st.dataframe(data[flag].assign(Most_extreme_feature=z[flag].idxmax(axis=1)))
            st.caption("Flags are unusual combinations to review, not proven errors. The share is your setting.")
    elif mode == "Prediction":
        target = st.selectbox("Target", num + cat)
        inputs = st.multiselect("Input features", [c for c in num + cat if c != target])
        classify = target is not None and (target in cat or df[target].nunique() <= 10)
        models = ({"Logistic regression": LogisticRegression(max_iter=1000), "Decision tree": DecisionTreeClassifier(max_depth=5),
                   "Random forest": RandomForestClassifier(random_state=42)} if classify else
                  {"Linear regression": LinearRegression(), "Decision tree": DecisionTreeRegressor(max_depth=5),
                   "Random forest": RandomForestRegressor(random_state=42)})
        name = st.selectbox("Model", list(models))
        st.caption("Exclude inputs that are calculated from the target or known only afterwards (leakage).")
        if not (inputs and st.button("Train model")):
            return
        data = df[inputs + [target]].dropna(subset=[target])
        if len(data) < 50 or data[target].nunique() < 2:
            st.warning("Needs 50+ rows with a varying target.")
            return
        y = data[target].astype(str) if classify else data[target]
        Xtr, Xte, ytr, yte = train_test_split(data[inputs], y, test_size=.25, random_state=42)
        numeric = [c for c in inputs if c in num]
        prep = ColumnTransformer([
            ("n", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
            ("c", make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore")),
             [c for c in inputs if c not in numeric])])
        pred = Pipeline([("prep", prep), ("model", models[name])]).fit(Xtr, ytr).predict(Xte)
        if classify:
            st.write(f"Accuracy {accuracy_score(yte, pred):.1%} (majority baseline {(yte == ytr.mode()[0]).mean():.1%}); "
                     f"weighted F1 {f1_score(yte, pred, average='weighted'):.2f}")
        else:
            st.write(f"MAE {mean_absolute_error(yte, pred):,.2f} (baseline {mean_absolute_error(yte, np.full(len(yte), ytr.mean())):,.2f}); R² {r2_score(yte, pred):.2f}")
        st.dataframe(pd.DataFrame({"Actual": yte, "Predicted": pred}))
        st.caption("75/25 random split. Not valid evidence for forecasting future periods.")
    else:
        if not (date and num):
            st.warning("Forecasting needs a date column and a numeric column.")
            return
        d, y = st.selectbox("Date", date), st.selectbox("Measure", num)
        horizon = st.slider("Months ahead", 1, 12, 3)
        s = df.dropna(subset=[d, y]).set_index(d)[y].resample("MS").sum(min_count=1)
        if len(s) < 12 or s.isna().any():
            st.warning("Needs 12+ consecutive months with data.")
            return
        st.caption("Remove an incomplete final month first, or the forecast will be distorted.")
        def fit(series):
            seasonal = "add" if len(series) >= 24 else None
            return ExponentialSmoothing(series, trend="add", seasonal=seasonal, seasonal_periods=12 if seasonal else None).fit()
        test = max(3, len(s) // 5)
        check = fit(s[:-test]).forecast(test) if len(s) - test >= 10 else None
        if check is not None:
            st.write(f"Holdout MAE {mean_absolute_error(s[-test:], check):,.2f}; last-value baseline {mean_absolute_error(s[-test:], [s.iloc[-test-1]] * test):,.2f}")
        model = fit(s)
        fc = model.forecast(horizon)
        band = 1.96 * np.std(model.resid) * np.sqrt(np.arange(1, horizon + 1))
        chart = pd.DataFrame({"Actual": s, "Forecast": fc, "Lower": fc - band, "Upper": fc + band})
        if check is not None:
            chart["Holdout prediction"] = check
        st.plotly_chart(px.line(chart))
        st.caption("The band is a rough approximation. Forecasts are not guarantees.")

def reports(df, raw, f):
    name = st.session_state.name
    st.download_button("Cleaned data (CSV)", df.to_csv(index=False).encode("utf-8-sig"), "cleaned.csv")
    st.download_button("Cleaned data (Excel)", excel_bytes(df), "cleaned.xlsx")
    st.download_button("Management report (HTML)", report(name, df, f), "report.html", "text/html")
    st.caption("Open the report in a browser and print to save as PDF. Chart images: use the camera icon on any chart.")

PAGES = {"Overview": overview, "Data Explorer": explorer, "Data Quality": quality_page, "Data Cleaning": cleaning,
         "Statistical Analysis": statistics, "Business Insights": business, "Visual Analytics": visuals,
         "Advanced Analytics": advanced, "Reports & Downloads": reports}

def main():
    st.set_page_config("Business Analytics", "📊", layout="wide")
    st.markdown("<style>[data-testid='stMetric']{border-top:4px solid #0f766e}h1{letter-spacing:-.02em}</style>", unsafe_allow_html=True)
    st.sidebar.title("Business Analytics")
    upload = st.sidebar.file_uploader("Upload CSV or Excel", ["csv", "xlsx", "xls"])
    page = st.sidebar.radio("Section", list(PAGES))
    if upload:
        try:
            data, sheet = upload.getvalue(), None
            if not upload.name.lower().endswith(".csv"):
                sheet = st.sidebar.selectbox("Worksheet", pd.ExcelFile(io.BytesIO(data)).sheet_names)
            key = (upload.file_id, sheet)
            if st.session_state.get("key") != key:
                raw = read_file(data, upload.name, sheet)
                raw.columns = raw.columns.astype(str)
                clean = auto_types(raw)
                for k in ("pending", "fields"):
                    st.session_state.pop(k, None)
                st.session_state.update(key=key, raw=raw, df=clean, log=[], name=upload.name)
        except Exception as e:
            st.error(f"Could not read this file. Check the format and try again. Details: {e}")
            return
    st.title(page)
    if "df" not in st.session_state:
        st.info("Upload a CSV or Excel file in the sidebar to begin.")
        return
    df = st.session_state.df
    st.caption(f"Dataset: {st.session_state.name}")
    if df.empty:
        st.warning("The dataset has no rows.")
        if page != "Data Cleaning":
            return
    if len(df) > 100_000:
        st.warning("Large dataset: some sections may be slow.")
    saved = st.session_state.get("fields")
    f = {k: v for k, v in (saved or fields(df)).items() if v in df}
    try:
        PAGES[page](df, st.session_state.raw, f)
    except Exception as e:
        st.error(f"This analysis could not run with these selections: {e}")

if __name__ == "__main__":
    main()
