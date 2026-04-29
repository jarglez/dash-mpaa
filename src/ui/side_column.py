from dash import dcc, html
import dash_bootstrap_components as dbc

# Columna que permite seleccionar el modelo
side_column = dbc.Col(
  [
    dbc.Card(
      id="file-upload-card",
      style={"display": "block"},
      children=[
        dbc.CardHeader("Paso 1: Configuración del visor"),
        dbc.CardBody(
          children=[
            dbc.Label("Sube el archivo"),
            dcc.Upload(
              id="upload-csv",
              children=dbc.Button(
                "Seleccionar CSV", color="primary", className="w-100"
              ),
              accept=".csv,text/csv",
              multiple=False,
            ),
            dbc.Label(
              children="Aún sin archivo, tiene que ser csv y tener al menos 2 columnas",
              className="small text-muted mb-1",
              id="label-filename",
            ),
            html.Br(),
            dbc.Label("Selecciona las columnas"),
            dbc.Label(
              "Selecciona la columna índice", className="small text-muted mb-1"
            ),
            dcc.Dropdown(
              id="select-index-dropdown",
              options=[],
              value=None,
              placeholder="Selecciona la columna índice (datetime)",
              clearable=True,
              disabled=True,
            ),
            dbc.Label(
              "Selecciona la columna objetivo", className="small text-muted mb-1"
            ),
            dcc.Dropdown(
              id="select-target-dropdown",
              options=[],
              value=None,
              placeholder="Selecciona la columna objetivo (numérica)",
              clearable=True,
              disabled=True,
            ),
            html.Br(),
            dbc.Label("Selecciona los features a generar"),
            dcc.Checklist(
              id="features-checklist",
              options=[
                {"label": "Valor del mes", "value": "month", "disabled": True},
                {"label": "Valor del año", "value": "year", "disabled": True},
                {"label": "Numero de lag", "value": "trend", "disabled": True},
                {"label": "Cíclicas mensuales", "value": "cycles", "disabled": True},
                {"label": "Lags (1,3,6,9,...,24)", "value": "lags", "disabled": True},
                {
                  "label": "Ventanas μ (3,6,9,..,24)",
                  "value": "windows_mean",
                  "disabled": True,
                },
                {
                  "label": "Ventanas σ (3,6,9,..,24)",
                  "value": "windows_std",
                  "disabled": True,
                },
              ],
              value=[],
            ),
            html.Br(),
            dbc.Label("Selecciona los modelos"),
            dcc.Checklist(
              id="model-selector-checklist",
              options=[
                {"label": "Ridge", "value": "ridge", "disabled": True},
                {"label": "SVR", "value": "svr", "disabled": True},
                {
                  "label": "Gradient Boosting Regresor",
                  "value": "gbr",
                  "disabled": True,
                },
                {"label": "XGBoost", "value": "xgb", "disabled": True},
              ],
              value=[],
            ),
            html.Br(),
            dbc.Label(
              "Selecciona cuantos periodos quieres pronósticar hacia el futuro (1-1500)"
            ),
            dbc.Input(
              id="horizon-forecast-input",
              type="number",
              placeholder="Ingrese un número de periodos",
              value=1,
              min=1,
              max=1500,
              step=1,
              debounce=True,
              className="form-control",
            ),
            html.Br(),
            dbc.Button(
              "Procesar", id="btn-procesar", color="success", className="w-100"
            ),
            html.Br(),
            dcc.Loading(
              id="loading-main",
              type="circle",
              fullscreen=True,
              children=html.Div(id="resultado"),
            ),
          ]
        ),
      ],
    ),
    dbc.Card(
      id="config-viwer-card",
      style={"display": "none"},
      children=[
        dbc.CardHeader("Configuración del visor"),
        dbc.CardBody(
          [
            dbc.Label("Modelo"),
            dcc.Dropdown(
              id="model-selector",
              options=[
                {
                  "label": "Ridge regression",
                  "value": "ridge",
                  "disabled": False,
                },
                {
                  "label": "SVR",
                  "value": "svr",
                  "disabled": False,
                },
                {
                  "label": "Gradient Boosting Regressor",
                  "value": "gbr",
                  "disabled": False,
                },
                {
                  "label": "XGBoost",
                  "value": "xgb",
                  "disabled": False,
                },
              ],
              value=None,
              placeholder="Selecciona un modelo",
              clearable=False,
              disabled=False,
            ),
            html.Br(),
            dbc.Label("Métricas"),
            dcc.Checklist(
              id="metrics-checklist",
              options=[
                {"label": "RMSE", "value": "rmse"},
                {"label": "MSE", "value": "mse"},
                {"label": "MAE", "value": "mae"},
                {"label": "MAPE", "value": "mape"},
                {"label": "SMAPE", "value": "smape"},
              ],
              value=["rmse", "mse", "mape", "smape", "mae"],
            ),
          ]
        ),
      ],
    ),
  ],
  md=3,
)
