from mlflow.tracking import MlflowClient

for uri in ["sqlite:///mlflow.db", "file:./mlruns", "file:///C:/PythonProject/mlruns"]:
    try:
        c = MlflowClient(tracking_uri=uri)
        models = [m.name for m in c.search_registered_models()]
        print(uri, "->", models)
    except Exception as e:
        print(uri, "ERROR:", e)