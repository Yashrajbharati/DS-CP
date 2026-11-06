import importlib
pkgs = ['pandas','catboost','lightgbm','lifelines','shap','mapie','pulp','streamlit','xgboost','polars','scipy','sklearn']
for p in pkgs:
    try:
        m = importlib.import_module(p)
        v = getattr(m, '__version__', '?')
        print(f"  {p:20s} {v}")
    except ImportError as e:
        print(f"  {p:20s} MISSING ({e})")

