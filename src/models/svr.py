from sklearn.svm import SVR
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from pandas import Series, DataFrame


def svr(
  X_train: DataFrame, y_train: Series, X_test: DataFrame, cols_to_exclude: list[str]
):
  cols_to_transform = [c for c in X_train.columns if c not in cols_to_exclude]

  # Solo transformamos columnas que se require, en este caso todas menos las ciclicas
  process_scaler = ColumnTransformer(
    transformers=[
      ("columns_to_transform", StandardScaler(), cols_to_transform),
      ("ciclicas", "passthrough", cols_to_exclude),
    ],
    remainder="drop",
  )

  tscv = TimeSeriesSplit(n_splits=3)

  pipe = Pipeline([("preprocess", process_scaler), ("model", SVR())])

  param_grid = {
    "model__C": [1, 5, 10, 15, 20],
    "model__gamma": [0.001, 0.01, 0.1, 1],
  }

  grid = GridSearchCV(
    estimator=pipe,
    param_grid=param_grid,
    cv=tscv,
    scoring="neg_root_mean_squared_error",
    n_jobs=1,
    verbose=2,
  )

  grid.fit(X_train, y_train)

  y_pred = grid.predict(X_test)

  # Retornamos el pipeline
  best_pipeline = grid.best_estimator_

  return y_pred, best_pipeline
