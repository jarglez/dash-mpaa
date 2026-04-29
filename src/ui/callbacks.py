from dash import Input, Output, callback, State
from src.models.process import convert_to_df, process
import dash_bootstrap_components as dbc


@callback(
  Output("real-vs-predict-graph", "figure"),
  Output("forecast-graph", "figure"),
  Output("metric-rmse", "children"),
  Output("metric-mse", "children"),
  Output("metric-mae", "children"),
  Output("metric-mape", "children"),
  Output("metric-smape", "children"),
  State("model-result-store", "data"),
  Input("model-selector", "value"),
  prevent_initial_call=True,
)
def load_all(storage_data, model_value):

  if model_value is None:
    return (
      {},
      {},
      "-",
      "-",
      "-",
      "-",
      "-",
    )

  return (
    storage_data[model_value]["graph"],
    storage_data[model_value]["fore_graph"],
    f"{storage_data[model_value]['metrics']['rmse']:.4f}",
    f"{storage_data[model_value]['metrics']['mse']:.4f}",
    f"{storage_data[model_value]['metrics']['mae']:.4f}",
    f"{storage_data[model_value]['metrics']['mape']:.4f}",
    f"{storage_data[model_value]['metrics']['smape']:.4f}",
  )


@callback(
  Output("collapse-card", "is_open", allow_duplicate=True),
  Output("toggle-card", "children", allow_duplicate=True),
  State("collapse-card", "is_open"),
  Input("toggle-card", "n_clicks"),
  prevent_initial_call=True,
)
def show_card(is_open, n_clicks):

  if n_clicks:
    new_state = not is_open
    return new_state, "Ocultar" if new_state else "Mostrar"

  return is_open, "Ocultar"


@callback(
  Output("card-rmse", "style"),
  Output("card-mse", "style"),
  Output("card-mae", "style"),
  Output("card-mape", "style"),
  Output("card-smape", "style"),
  Input("metrics-checklist", "value"),
  prevent_initial_call=True,
)
def responder_checklist(valores_marcados):
  def _show(valores_marcados, value):
    if value in valores_marcados:
      return {"display": "block"}
    else:
      return {"display": "none"}

  return (
    _show(valores_marcados, "rmse"),
    _show(valores_marcados, "mse"),
    _show(valores_marcados, "mae"),
    _show(valores_marcados, "mape"),
    _show(valores_marcados, "smape"),
  )


@callback(
  Output("label-filename", "children", allow_duplicate=True),
  Output("raw-data-store", "data", allow_duplicate=True),
  Output("select-index-dropdown", "options", allow_duplicate=True),
  Output("select-target-dropdown", "options", allow_duplicate=True),
  Output("select-index-dropdown", "disabled", allow_duplicate=True),
  Output("select-target-dropdown", "disabled", allow_duplicate=True),
  Output("features-checklist", "options", allow_duplicate=True),
  Output("model-selector-checklist", "options", allow_duplicate=True),
  Input("upload-csv", "filename"),
  Input("upload-csv", "contents"),
  State("features-checklist", "options"),
  State("model-selector-checklist", "options"),
  prevent_initial_call=True,
)
def mostrar_nombre(filename, contents, features_children, model_children):
  b64_data = None
  columns_obj = []

  def _enable_all(children):
    for child in children:
      child["disabled"] = False
    return children

  if not filename:
    return (
      "Aún sin archivo, tiene que ser csv y tener al menos 2 columnas",
      b64_data,
      columns_obj,
      columns_obj,
      True,
      True,
      features_children,
      model_children,
    )

  if not filename.lower().endswith(".csv"):
    raise ValueError("El archivo no es CSV")

  # data:text/csv;base64,0===
  try:
    header, b64_data = contents.split(",", 1)
  except ValueError:
    raise ValueError("Contenido inválido")

  if "base64" not in header and "text/csv" not in header:
    raise ValueError("Contenido inválido")

  try:
    columns, _ = convert_to_df(b64_data)
    for column in columns:
      columns_obj.append(
        {
          "label": column,
          "value": column,
        }
      )
  except ValueError:
    raise

  return (
    f"Archivo: {filename}",
    b64_data,
    columns_obj,
    columns_obj,
    False,
    False,
    _enable_all(features_children),
    _enable_all(model_children),
  )


@callback(
  Output("resultado", "children", allow_duplicate=True),
  Output("model-result-store", "data", allow_duplicate=True),
  Output("csv-table", "data", allow_duplicate=True),
  Output("csv-table", "columns", allow_duplicate=True),
  Output("collapse-card", "is_open", allow_duplicate=True),
  Output("config-viwer-card", "style", allow_duplicate=True),
  Output("file-upload-card", "style", allow_duplicate=True),
  Output("model-selector", "options", allow_duplicate=True),
  Output("toggle-card", "children", allow_duplicate=True),
  Input("btn-procesar", "n_clicks"),
  State("raw-data-store", "data"),
  State("select-index-dropdown", "value"),
  State("select-target-dropdown", "value"),
  State("features-checklist", "value"),
  State("model-selector-checklist", "value"),
  State("model-selector", "options"),
  State("horizon-forecast-input", "value"),
  prevent_initial_call=True,
)
def process_btn(
  n,
  data: str,
  index: str,
  target: str,
  features: list[str],
  models: list[str],
  selector_options: list[dict],
  horizon: int,
):

  new_options = []

  if models is None:
    models = []

  if features is None:
    features = []

  if horizon < 1 or horizon > 1500:
    raise ValueError("El horizonte pronóstico tiene que estar enre 1-1,500")

  if len(features) < 1:
    raise ValueError("Tienes que sseleccionar al menos una característica")

  if index is None or index == "" or target is None or target == "" or target == index:
    raise ValueError("Ni target ni índice pueden estar vacíos o ser iguales.")

  columns, data_json, results = process(data, index, target, features, models, horizon)

  for option in selector_options:
    if option["value"] in models:
      new_options.append(option)

  return (
    "ok",
    results,
    data_json,
    columns,
    True,
    {"display": "block"},
    {"display": "none"},
    new_options,
    "Ocultar",
  )
