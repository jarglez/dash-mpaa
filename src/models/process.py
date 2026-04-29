from src.models.helpers import process_model, create_features, forecast
import pandas as pd
import base64
import io


def _obtain_columns(df: pd.DataFrame):
  output = []
  for column in df.columns:
    output.append({"name": column, "id": column})
  return output


def convert_to_df(base_64: str):
  csv_text = base64.b64decode(base_64).decode("utf-8")
  df = pd.read_csv(io.StringIO(csv_text))
  if len(df.columns) < 2:
    raise ValueError("Se requieren al menos 2 columnas")
  return df.columns, df


def process(
  base_64_df: str,
  index: str,
  target: str,
  features: list[str],
  models: list[str],
  periods: int,
) -> tuple[list[dict], list[dict], dict]:  # columns, data, results

  # Convertimos y ordenamos
  _, df = convert_to_df(base_64_df)
  df[index] = pd.to_datetime(df[index], format="%m/%d/%Y")
  df = df.sort_values(index)

  results = {}

  df, cols_to_exclude, feature_cols = create_features(features, df, index, target)

  for model_name in models:
    metric, model, df_model, graph = process_model(
      df, index, target, model_name, features, cols_to_exclude
    )
    fore_df, fore_graph = forecast(
      df, model, features, periods, index, target, feature_cols, model_name
    )
    results[model_name] = {
      "metrics": metric,
      "graph": graph,
      "fore_graph": fore_graph,
    }

  # Para la visualiazación en la web, se incluye los features que se produjeron
  columns = _obtain_columns(df)
  data = df.to_dict("records")

  # columns, data, results
  return columns, data, results
