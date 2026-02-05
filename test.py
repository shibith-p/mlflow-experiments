import mlflow
import mlflow.sklearn

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sn

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, root_mean_squared_error, r2_score

mlflow.set_experiment("Diabets Ridge Hyperparameter testing")

X, y = load_diabetes(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

alphas = [0.5, 1.0, 10.0]

# start an MLFLow run :
with mlflow.start_run(run_name="Ridge Hyperparameter Search"):

    for alpha in alphas:
        
        with mlflow.start_run(nested=True):
            model = Ridge(alpha=alpha)
            model.fit(X_train, y_train)

            preds = model.predict(X_test)
            rmse = root_mean_squared_error(y_pred=preds, y_true=y_test)
            r2 = r2_score(y_pred=preds, y_true=y_test)

            residuals = y_test - preds

            plt.figure()
            plt.scatter(y=residuals, x=preds)
            plt.xlabel("Predicted Values")
            plt.ylabel("Residuals")

            plt.savefig("Residual.png")

            print("rmse :",rmse)
            
            mlflow.log_artifact("Residual.png")

            mlflow.log_params({
                "model":"Ridge",
                "alpha":alpha
            })

            mlflow.log_metrics({
                "rmse":rmse,
                "r2_score":r2
            })
            mlflow.sklearn.log_model(model,"model")


    