from dash import html, dcc, dash_table
import dash_bootstrap_components as dbc


# Layout de la zona principal donde se muestran los resultados
main_column = dbc.Col(
  [
    dbc.Card(
      [
        dbc.CardHeader(
          dbc.Row(
            [
              dbc.Col(html.Div("Datos", className="mb-0"), width="auto"),
              dbc.Col(
                dbc.Button(
                  "Mostrar", id="toggle-card", size="sm", color="primary", n_clicks=0
                ),
                width="auto",
                className="ms-auto",
              ),
            ]
          )
        ),
        dbc.Collapse(
          dbc.CardBody(
            [
              dash_table.DataTable(
                id="csv-table",
                data=[],
                columns=[],
                editable=False,
                page_size=20,
                sort_action="none",
                filter_action="none",
                style_table={"overflowX": "auto"},
              )
            ],
          ),
          id="collapse-card",
          is_open=False,
        ),
      ]
    ),
    dbc.Card(
      [
        dbc.CardHeader("Real vs Predict"),
        dbc.CardBody(
          dcc.Graph(
            id="real-vs-predict-graph",
            figure={},
          )
        ),
      ],
      className="mb-3",
    ),
    dbc.Row(
      [
        dbc.Col(
          dbc.Card(
            id="card-rmse",
            style={"display": "block"},
            children=[
              dbc.CardHeader("RMSE"),
              dbc.CardBody(
                html.H4(
                  id="metric-rmse",
                  children="-",
                ),
              ),
            ],
          ),
          md=2,
        ),
        dbc.Col(
          dbc.Card(
            id="card-mse",
            style={"display": "block"},
            children=[
              dbc.CardHeader("MSE"),
              dbc.CardBody(
                html.H4(
                  id="metric-mse",
                  children="-",
                )
              ),
            ],
          ),
          md=2,
        ),
        dbc.Col(
          dbc.Card(
            id="card-mae",
            style={"display": "block"},
            children=[
              dbc.CardHeader("MAE"),
              dbc.CardBody(
                html.H4(
                  id="metric-mae",
                  children="-",
                )
              ),
            ],
          ),
          md=2,
        ),
        dbc.Col(
          dbc.Card(
            id="card-mape",
            style={"display": "block"},
            children=[
              dbc.CardHeader("MAPE"),
              dbc.CardBody(
                html.H4(
                  id="metric-mape",
                  children="-",
                )
              ),
            ],
          ),
          md=2,
        ),
        dbc.Col(
          dbc.Card(
            id="card-smape",
            style={"display": "block"},
            children=[
              dbc.CardHeader("SMAPE"),
              dbc.CardBody(
                html.H4(
                  id="metric-smape",
                  children="-",
                )
              ),
            ],
          ),
          md=2,
        ),
      ]
    ),
    dbc.Card(
      [
        dbc.CardHeader("Pronóstico a futuro"),
        dbc.CardBody(
          dcc.Graph(
            id="forecast-graph",
            figure={},
          )
        ),
      ],
      className="mb-3",
    ),
  ],
  md=9,
)
