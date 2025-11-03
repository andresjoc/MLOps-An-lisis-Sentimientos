import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
import mlflow

def train():
    mlflow.set_experiment("sentiment-analysis")

    df = pd.read_csv("data.csv")
    X, y = df["text"], df["label"]

    model = make_pipeline(CountVectorizer(), MultinomialNB())

    with mlflow.start_run():
        model.fit(X, y)
        acc = model.score(X, y)

        mlflow.log_metric("accuracy", acc)
        mlflow.sklearn.log_model(model, "model")

        print(f"Modelo entrenado con accuracy: {acc}")
