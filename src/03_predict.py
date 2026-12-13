import joblib 
from pathlib import Path 

base_dir = Path(__file__).resolve().parent
models_dir = base_dir.parent / "models"

tfidf_vectorizer = joblib.load(models_dir / "tfidf_vectorizer.pkl")

models = {
    "logistic_regression": joblib.load( models_dir / "best_lg_model.pkl"),
    "linear_svc": joblib.load(models_dir /  "best_LSVC_model.pkl")
}
input_text = [input()]
print(input_text)

input_tfidf = tfidf_vectorizer.transform(input_text)

for model_name , model in models.items() :
    yhat = model.predict(input_tfidf)
    print(f"{model_name} predict : {yhat}")
