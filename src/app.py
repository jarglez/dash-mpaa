from dash import dcc
import dash
import dash_bootstrap_components as dbc
from src.ui.side_column import side_column
from src.ui.main_column import main_column
from src.models.process import process
import src.ui.callbacks
from pathlib import Path


def create_app():
  # Le damos estilo con temas bootstrap
  app = dash.Dash(__name__, external_stylesheets=[dbc.themes.SANDSTONE])

  app.layout = dbc.Container(
    fluid=True,
    children=[
      # Storages importantes
      dcc.Store(id="raw-data-store"),
      dcc.Store(id="model-result-store"),
      dbc.Navbar(
        dbc.Container([dbc.NavbarBrand("Dash CAJG Abril 2026", className="ms-2")]),
        color="primary",
        dark=True,
        className="mb-4",
      ),
      dbc.Row(
        [
          side_column,  # Revisar el archivo fuente
          main_column,  # Revisar el archivo fuente
        ]
      ),
    ],
  )

  return app
