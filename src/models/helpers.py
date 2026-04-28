import numpy as np
from pandas import DataFrame, concat
from sklearn.metrics import mean_absolute_error, mean_squared_error
from src.models.gradient_boosting_regressor import gbr
from src.models.svr import svr
from src.models.xgb import xgb
from src.models.ridge_regression import ridge_regression
import plotly.express as px


def _create_windows(
  df: DataFrame, target: str, kind: str, windows=[3, 6, 9, 12, 15, 18, 21, 24]
):
  data = df.copy()
  for window in windows:
    _col = f"rolling_{kind.strip()}_{window}"
    match kind.strip():
      case "mean":
        data[_col] = data[target].shift(1).rolling(window).mean()
      case "std":
        data[_col] = data[target].shift(1).rolling(window).std()
      case _:
        raise ValueError("Window not supported")
  return data


def _generate_month(df: DataFrame, index: str):
  s = df[index].squeeze()
  df["month_of_year"] = s.dt.month
  return df


def _generate_year(df: DataFrame, index: str):
  s = df[index].squeeze()
  df["year"] = s.dt.year
  return df


def _generate_trend(df: DataFrame):
  df["trend"] = np.arange(len(df))  # Genera una lista de todos los elementos
  return df


def _generate_cycles(df: DataFrame):
  COS = "cos_month_of_year"
  SIN = "sin_month_of_year"
  # Se resta 1 para que sea de 0-11
  df["sin_month_of_year"] = np.sin(2 * np.pi * (df["month_of_year"] - 1) / 12)
  df["cos_month_of_year"] = np.cos(2 * np.pi * (df["month_of_year"] - 1) / 12)
  return df, [SIN, COS]


def _create_lags(df: DataFrame, target: str, lags=[1, 3, 6, 9, 12, 15, 18, 21, 24]):
  data = df.copy()
  for lag in lags:
    column = f"lag_{lag}"
    data[column] = data[target].shift(lag)
  return data


def _align_predictions(y_true, y_pred):
  n = min(len(y_true), len(y_pred))
  return np.array(y_true[:n]), np.array(y_pred[:n])


def _get_model(name: str) -> any:
  match name:
    case "ridge":
      return ridge_regression
    case "svr":
      return svr
    case "xgb":
      return xgb
    case "gbr":
      return gbr
    case _:
      raise ValueError("Modelo inválido")


def _gen_graph(
  df: DataFrame, index: str, target: str, model_name: str, serie: str = "serie"
):
  fig = px.line(df, x=index, y=target, color=serie, markers=True, title=model_name)

  return fig


def metrics(y_true, y_pred):
  y_true, y_pred = _align_predictions(y_true, y_pred)

  mae = mean_absolute_error(y_true, y_pred)
  mse = mean_squared_error(y_true, y_pred)
  rmse = np.sqrt(mse)
  mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-5))) * 100
  smape = np.mean(2 * np.abs(y_pred - y_true) / (np.abs(y_true) + np.abs(y_pred))) * 100

  return {"mae": mae, "mse": mse, "rmse": rmse, "mape": mape, "smape": smape}


def split_data(df: DataFrame, target: str, split_th: float = 0.8):
  split_pos = int(len(df) * split_th)
  x = df.drop(columns=[target])
  y = df[target]

  X_train, X_test = x[:split_pos], x[split_pos:]
  y_train, y_test = y[:split_pos], y[split_pos:]

  return X_train, X_test, y_train, y_test


def process_model(
  df: DataFrame, index: str, target: str, model_name: str, features: list[str]
):

  df_internal, cols_to_exclude = create_features(features, df, index, target)

  X_pre_train, X_pre_test, y_train, y_test = split_data(df_internal, target)

  X_train = X_pre_train.drop(columns=[index])
  X_test = X_pre_test.drop(columns=[index])

  model = _get_model(model_name)

  match model_name:
    case "ridge" | "svr":
      y_pred, best_pipeline = model(X_train, y_train, X_test, cols_to_exclude)
    case "xgb" | "gbr":
      y_pred, best_pipeline = model(X_train, y_train, X_test)
    case _:
      raise ValueError(f"Modelo no soportado: {model_name}")

  metrics_result = metrics(y_test, y_pred)

  new_y_train = y_train.copy()
  new_x_train = concat([X_pre_train[index], new_y_train], axis=1)
  new_x_train["serie"] = "train"

  new_y_test = y_test.copy()
  new_x_test = concat([X_pre_test[index], new_y_test], axis=1)
  new_x_test["serie"] = "test"

  new_y_pred = X_pre_test.copy()
  new_y_pred[target] = y_pred
  new_y_pred["serie"] = "pred"

  df_end = concat([new_x_train, new_x_test, new_y_pred], axis=0)

  df_end.dropna(axis=1, inplace=True)

  return (
    metrics_result,
    best_pipeline,
    df_end,
    _gen_graph(df_end, index, target, model_name),
  )


features = ["month", "year", "trend", "cycles", "lags", "windows"]


def create_features(functions: list[str], df: DataFrame, index: str, target: str):
  cols_to_exclude = []
  new_df = df.copy()
  for fun in functions:
    match fun:
      case "month":
        new_df = _generate_month(new_df, index)
      case "year":
        new_df = _generate_year(new_df, index)
      case "trend":
        new_df = _generate_trend(new_df)
      case "lags":
        new_df = _create_lags(new_df, target)
      case "windows_mean":
        new_df = _create_windows(new_df, target, "mean")
      case "windows_std":
        new_df = _create_windows(new_df, target, "std")
      case "cycles":
        new_df, _exclude = _generate_cycles(new_df)
        cols_to_exclude.extend(_exclude)
      case _:
        raise ValueError("Feature not supported")
  new_df.dropna(inplace=True)
  return new_df, cols_to_exclude
