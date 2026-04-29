# Dashboard en Gooble Colab

Elaboró: Carlos Alejandro Jarero Gonzalez <al255813@alumnos.uacj.mx>

Matrícula: 255813

---

Dashboard desarrollado para cargar una serie temporal desde un archivo CSV, generar variables de pronostico, entrenar modelos de regresion, evaluar predicciones y proyectar valores futuros.

## Objetivo

El proyecto permite probar modelos de machine learning sobre datos temporales y mostrarlos en un dashboard interactivo. Desde la interfaz se puede:

- Subir un archivo CSV.
- Seleccionar la columna de fecha o indice temporal.
- Seleccionar la columna objetivo a pronosticar.
- Elegir variables derivadas para enriquecer la serie.
- Elegir uno o varios modelos.
- Definir un horizonte de pronostico futuro.
- Procesar los datos.
- Revisar una tabla con los datos transformados.
- Comparar valores reales contra predicciones.
- Consultar metricas de error.
- Visualizar el pronostico futuro generado por cada modelo.

## Features disponibles

La interfaz permite seleccionar las siguientes variables derivadas:

- `month`: mes de la fecha.
- `year`: anio de la fecha.
- `trend`: contador incremental de la posicion temporal.
- `cycles`: transformaciones seno y coseno del mes.
- `lags`: rezagos de la variable objetivo.
- `windows_mean`: medias moviles.
- `windows_std`: desviaciones estandar moviles.

Las columnas ciclicas se excluyen del escalado en Ridge y SVR para conservar su interpretacion circular.

## Modelos disponibles

Los modelos activos en la interfaz son:

- Ridge.
- SVR.
- Gradient Boosting Regressor.
- XGBoost.

Cada modelo se entrena con `GridSearchCV` y `TimeSeriesSplit(n_splits=3)`.

## Pronostico futuro

La app permite seleccionar un horizonte entre 1 y 1500 periodos.

Despues de entrenar cada modelo, el sistema genera fechas futuras usando la frecuencia inferida de la serie temporal. Para cada nuevo periodo:

- Agrega una fila futura.
- Regenera las features necesarias.
- Predice el siguiente valor.
- Usa esa prediccion para continuar con el siguiente periodo.

Este proceso permite construir un pronostico multi-periodo de forma iterativa.

## Formato esperado del CSV

El CSV debe tener al menos dos columnas:

- Una columna de fecha, usada como indice temporal.
- Una columna numerica objetivo, usada para entrenar y evaluar los modelos.

Actualmente el codigo convierte fechas con el formato:

```python
format="%m/%d/%Y"
```

Por lo tanto, las fechas deben venir como mes/dia/anio, por ejemplo:

```text
01/01/2020
```

## Instalacion

Requiere `uv` para un mejor manejo de dependencias las instrucciones de inslación las puede encotnrar 
en [uv instalación](https://docs.astral.sh/uv/getting-started/installation/).

Con `uv`:

```bash
uv sync
```

## Ejecucion

```bash
uv run python main.py
```

Tambien se puede activar debug:

```bash
DEBUG_MODE=true uv run python main.py
```

## Flujo de uso

1. Ejecutar la aplicacion.
2. Abrir el servidor local que indique Dash.
3. Subir un archivo CSV.
4. Seleccionar columna indice y columna objetivo.
5. Elegir features a generar.
6. Elegir modelos.
7. Indicar el horizonte de pronostico.
8. Presionar `Procesar`.
9. Seleccionar el modelo a visualizar.
10. Revisar tabla, grafica real vs prediccion, metricas y pronostico futuro.

