import mlflow
from mlflow.sklearn import load_model

model = load_model("mlruns/0/<ID>/artifacts/model")  # Reemplaza <ID> por el real

texts = ["I hate this", "What a great day!", "Mediocre and boring"]

for text in texts:
    pred = model.predict([text])
    print(f"'{text}' => {pred[0]}")
