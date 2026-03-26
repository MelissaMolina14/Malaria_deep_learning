# Proyecto final de Deep Learning: detección de malaria

Este repositorio contiene un estudio reproducible de clasificación binaria sobre el dataset **Cell Images for Detecting Malaria**. El entregable principal es un notebook de IPython con la contextualización del problema, descripción de la base de datos, diseño experimental, experimentos y conclusiones.

## Estructura

- `data/raw/`: dataset descargado y extraído.
- `data/processed/splits.csv`: partición reproducible de entrenamiento, validación y prueba.
- `src/`: utilidades de preparación, modelado y entrenamiento.
- `notebooks/malaria_deep_learning_report.ipynb`: reporte principal.
- `reports/experiments/`: salidas de los experimentos cuando se ejecutan.

## Configuración

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m src.create_manifest
python3 -m src.generate_notebook
python3 -m src.run_experiments
jupyter notebook notebooks/malaria_deep_learning_report.ipynb
```

## Experimentos incluidos

1. `baseline_cnn`: arquitectura convolucional base.
2. `residual_cnn`: arquitectura con batch normalization y conexiones residuales.
3. `transfer_resnet18`: experimento de transfer learning con ResNet18 preentrenada.

## Nota sobre el dataset

El archivo original descargado contiene una duplicación de carpetas. Para evitar duplicidad de muestras, el proyecto toma como fuente canónica:

- `data/raw/cell_images/Parasitized`
- `data/raw/cell_images/Uninfected`

## Reproducibilidad

El archivo `data/processed/splits.csv` se genera con semilla fija (`random_state=42`) y con partición estratificada 70/15/15.
