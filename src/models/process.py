from pathlib import Path
from src.models.helpers import process_model, create_features
import pandas as pd
import numpy as np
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
  base_64_df: str, index: str, target: str, features: list[str], models: list[str]
) -> tuple[list[dict], list[dict], dict]:  # columns, data, results

  # Convertimos y ordenamos
  _, df = convert_to_df(base_64_df)
  df[index] = pd.to_datetime(df[index], format="%m/%d/%Y")
  df = df.sort_values(index)

  results = {}

  for model_name in models:
    metric, model, df_model, graph = process_model(
      df, index, target, model_name, features
    )
    results[model_name] = {"metrics": metric, "graph": graph}

  # Para la visualiazación en la web, se incluye los features que se produjeron
  df, _ = create_features(features, df, index, target)
  columns = _obtain_columns(df)
  data = df.to_dict("records")

  # columns, data, results
  return columns, data, results
