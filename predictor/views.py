import pandas as pd
from django.shortcuts import render
from predictor.data_exploration import dataset_exploration, data_exploration, create_rwanda_map
import joblib
from model_generators.clustering.train_cluster import evaluate_clustering_model
from model_generators.classification.train_classifier import evaluate_classification_model
from model_generators.regression.train_regression import evaluate_regression_model

# Load models once
regression_model = joblib.load(
    "model_generators/regression/regression_model.pkl")
classification_model = joblib.load(
    "model_generators/classification/classification_model.pkl")
clustering_model = joblib.load(
    "model_generators/clustering/clustering_model.pkl")

try:
    clustering_scaler = joblib.load(
        "model_generators/clustering/scaler.pkl")
except:
    clustering_scaler = None


def classification_analysis(request):

    context = {
        "evaluations": evaluate_classification_model()
    }
    if request.method == "POST":
        year = int(request.POST["year"])
        km = float(request.POST["km"])
        seats = int(request.POST["seats"])
        income = float(request.POST["income"])
        prediction = classification_model.predict(
            [[year, km, seats, income]])[0]
        context["prediction"] = prediction
    return render(request, "predictor/classification_analysis.html", context)


def clustering_analysis(request):

    context = {
        "evaluations": evaluate_clustering_model()
    }
    if request.method == "POST":
        try:
            year = int(request.POST["year"])
            km = float(request.POST["km"])
            seats = int(request.POST["seats"])
            income = float(request.POST["income"])
            # Step 1: Predict price
            predicted_price = regression_model.predict(
                [[year, km, seats, income]])[0]
            # Step 2: Predict cluster using discretized features
            import numpy as np
            import pandas as pd
            
            INCOME_WEIGHT = 3
            
            if clustering_scaler:
                # Transform using KBinsDiscretizer
                income_binned = clustering_scaler["kbd_income"].transform([[income]])[0][0]
                price_binned = clustering_scaler["kbd_price"].transform([[predicted_price]])[0][0]
                input_features = np.array([[income_binned * INCOME_WEIGHT, price_binned]])
            else:
                input_features = [[income, predicted_price]]
            
            cluster_id = clustering_model.predict(input_features)[0]
            
            # Get cluster name from model metadata
            cluster_mapping = {0: "Economy", 1: "Premium"}
            optimal_k = context["evaluations"].get("optimal_clusters", 2)
            if optimal_k == 3:
                cluster_mapping = {0: "Economy", 1: "Standard", 2: "Premium"}
            elif optimal_k == 4:
                cluster_mapping = {0: "Economy", 1: "Standard", 2: "Luxury", 3: "Premium"}
            
            context.update({
                "prediction": cluster_mapping.get(cluster_id, "Unknown"),
                "price": predicted_price
            })
        except Exception as e:
            context["error"] = str(e)
    return render(request, "predictor/clustering_analysis.html", context)


def data_exploration_view(request):
    df = pd.read_csv("dummy-data/vehicles_ml_dataset.csv")
    context = {
        "data_exploration": data_exploration(df),
        "dataset_exploration": dataset_exploration(df),
        "rwanda_map": create_rwanda_map(df),
    }
    return render(request, "predictor/index.html", context)


def regression_analysis(request):
    context = {"evaluations": evaluate_regression_model()}
    if request.method == "POST":
        year = int(request.POST["year"])
        km = float(request.POST["km"])
        seats = int(request.POST["seats"])
        income = float(request.POST["income"])
        prediction = regression_model.predict([[year, km, seats, income]])[0]
        context["price"] = prediction
    return render(request, "predictor/regression_analysis.html", context)
