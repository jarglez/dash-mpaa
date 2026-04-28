from sklearn.ensemble import GradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from pandas import Series, DataFrame


def gbr(X_train: DataFrame, y_train: Series, X_test: DataFrame):

  tscv = TimeSeriesSplit(n_splits=3)

  pipe = Pipeline([("model", GradientBoostingRegressor())])

  param_grid = {
    "model__n_estimators": [50, 100, 200],
    "model__learning_rate": [0.05, 0.1],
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
