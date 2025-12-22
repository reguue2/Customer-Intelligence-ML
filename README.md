# Customer-Intelligence-ML

Descripción del proyecto
-----------------------

Este proyecto implementa un pipeline completo de Machine Learning aplicado a analítica de clientes, utilizando el dataset Online Retail II (UCI).

El objetivo es entender el comportamiento de los clientes y predecir la probabilidad de recompra, combinando:

- análisis no supervisado (segmentación de clientes)
- modelos supervisados clásicos
- redes neuronales con PyTorch

El proyecto está diseñado como un caso realista de analítica de clientes, similar a los que se encuentran en entornos de negocio (retail, e-commerce, CRM).

Tabla de contenidos
-------------------
- [Características](#caracter%C3%ADsticas)
- [Estructura del repositorio](#estructura-del-repositorio)
- [Dataset](#dataset)
- [Requisitos](#requisitos)
- [Instalación](#instalaci%C3%B3n)
- [Uso rápido](#uso-r%C3%A1pido)
- [Descripción del pipeline](#descripci%C3%B3n-del-pipeline)
- [Entrenamiento supervisado](#entrenamiento-supervisado)
- [Red neuronal con PyTorch](#red-neuronal-con-pytorch)
- [Evaluación y métricas](#evaluaci%C3%B3n-y-m%C3%A9tricas)
- [Reproducibilidad](#reproducibilidad)
- [Contribuciones](#contribuciones)
- [Licencia](#licencia)
- [Contacto](#contacto)

Características
---------------
- Preprocesado robusto para datos de transacciones (limpieza, imputación, creación de features como RFM).
- Análisis exploratorio (visualizaciones y estadísticas descriptivas).
- Reducción de dimensionalidad con PCA para visualización y compresión.
- Segmentación de clientes mediante K-Means y análisis de los clusters.
- Modelos supervisados clásicos (Logistic Regression, Random Forest, XGBoost) para predecir recompra.
- Red neuronal entrenada con PyTorch para clasificación probabilística.
- Scripts/notebooks reproducibles para todo el flujo de trabajo.
- Guardado y versión de modelos, pipelines y resultados.

Estructura del repositorio
--------------------------
Ejemplo de estructura esperada (puede variar ligeramente):

- data/
  - raw/                 # datos originales (no versionados normalmente)
  - processed/           # datos transformados listos para modelado
- notebooks/             # notebooks de EDA, preprocesado, modelado y análisis
- src/                   # código fuente (preprocesado, features, modelos, utils)
- models/                # modelos entrenados (pickles, .pt, .joblib)
- reports/               # figuras, reportes y resultados
- requirements.txt
- README.md
- config/                # archivos de configuración (YAML, JSON)
- LICENSE

Dataset
-------
Se usa el dataset "Online Retail II" disponible en UCI Machine Learning Repository. Contiene transacciones de retail con información como InvoiceNo, StockCode, Description, Quantity, InvoiceDate, Price, Customer ID y Country.

Referencia del dataset:
- Online Retail II — UCI Machine Learning Repository: [https://archive.ics.uci.edu/](https://archive.ics.uci.edu/)

Requisitos
----------
- Python 3.8+ (se recomienda 3.9 o 3.10)
- Recomendado usar un entorno virtual (venv, conda)
- Contenido típico de requirements.txt:
  - numpy
  - pandas
  - scikit-learn
  - matplotlib
  - seaborn
  - jupyterlab / notebook
  - xgboost
  - joblib
  - torch
  - torchvision (si es necesario)
  - tqdm
  - pyyaml

Instalación
-----------
1. Clonar el repositorio:
```bash
git clone https://github.com/reguue2/Customer-Intelligence-ML.git
cd Customer-Intelligence-ML
```

2. Crear e activar un entorno virtual:
```bash
python -m venv .venv
# Linux / macOS
source .venv/bin/activate
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
```

3. Instalar dependencias:
```bash
pip install -r requirements.txt
```

4. Colocar el dataset en `data/raw/` (p. ej. Online Retail II). Si el dataset está comprimido, descomprimir en la misma carpeta.

Uso rápido
----------
- Abrir notebooks:
```bash
jupyter lab
# o
jupyter notebook
```
Navegar a `notebooks/` y ejecutar los notebooks en orden:
1. 01_data_exploration.ipynb
2. 02_preprocessing_feature_engineering.ipynb
3. 03_pca_kmeans.ipynb
4. 04_supervised_modeling.ipynb
5. 05_pytorch_nn.ipynb

- Ejecutar scripts (si están disponibles):
```bash
python src/preprocess.py --config config/preprocess.yml
python src/train_supervised.py --config config/train_supervised.yml
python src/train_pytorch.py --config config/train_pytorch.yml
python src/evaluate.py --config config/evaluate.yml
```
(Estos nombres son ejemplos; usar los archivos y argumentos reales en el repo.)

Descripción del pipeline
------------------------
1. Ingesta y limpieza
   - Carga de los CSVs originales.
   - Filtrado de facturas canceladas y cantidades/ precios invalidos.
   - Tratamiento de valores nulos (especialmente CustomerID).
   - Normalización/estandarización de texto para descripciones.

2. Feature engineering
   - Cálculo de métricas RFM (Recencia, Frecuencia, Monetary).
   - Agregaciones por cliente: número de transacciones, ticket medio, días desde la última compra, etc.
   - Flags (p. ej. cliente activo/inactivo, gift purchase).
   - Variables temporales extraídas de InvoiceDate.

3. Análisis exploratorio (EDA)
   - Distribuciones, outliers, correlaciones.
   - Segmentación temporal y por país/producto.

4. Reducción de dimensionalidad (PCA)
   - Aplicada para visualización 2D/3D y para eliminar multicolinealidad donde convenga.

5. Clustering (K-Means)
   - Búsqueda de k óptimo (método del codo, silhouette).
   - Interpretación de clusters y perfilado de segmentos.

6. Modelado supervisado
   - Preparación de conjuntos train/val/test.
   - Modelos clásicos (regresión logística, Random Forest, XGBoost).
   - Búsqueda de hiperparámetros (GridSearchCV/RandomizedSearchCV).
   - Calibración y evaluación.

7. Red neuronal con PyTorch
   - DataLoaders, dataset y transformaciones.
   - Arquitectura MLP (capas fully-connected, dropouts, batchnorm opcional).
   - Entrenamiento con criterión cross-entropy / BCE según el problema.
   - Early stopping y checkpointing.

8. Evaluación y despliegue
   - Matrices de confusión, AUC-ROC, Precision/Recall, F1.
   - Exportar modelos y pipelines (joblib, torch.save).
   - Notebooks y reportes con conclusiones de negocio.

Entrenamiento supervisado
-------------------------
- Elegir target: probabilidad de recompra en un horizonte determinado (p. ej. 90 días).
- Crear dataset balanceado o usar técnicas para clases desbalanceadas (SMOTE, class weights).
- Pipeline de sklearn que incluya transformaciones (imputación, scaling, encoding) y el estimador.
- Guardar el mejor modelo:
```python
import joblib
joblib.dump(best_pipeline, "models/best_model.joblib")
```

Red neuronal con PyTorch
------------------------
- Estructura básica de entrenamiento (ejemplo resumido):
```python
# pseudocódigo
model = MyMLP(input_dim, hidden_dims, output_dim)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = torch.nn.BCEWithLogitsLoss()
for epoch in range(epochs):
    for X_batch, y_batch in train_loader:
        preds = model(X_batch)
        loss = criterion(preds, y_batch)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    # validar y checkpoint
torch.save(model.state_dict(), "models/model_pytorch.pt")
```
- Usar `torch.utils.data.Dataset` y `DataLoader` para gestionar batches y transformación de tensores.

Evaluación y métricas
---------------------
- Para clasificación binaria (recompra):
  - AUC-ROC, Precision, Recall, F1-score, PR-AUC.
  - Curvas ROC y Precision-Recall.
  - Umbrales de decisión basados en costes/beneficios del negocio.
- Para clustering:
  - Silhouette score, Davies-Bouldin, Calinski-Harabasz.
  - Análisis del perfil medio por cluster (RFM, ticket, frecuencia).
  - Visualizar clusters sobre PCA 2D/3D.

Reproducibilidad
----------------
- Fijar semillas (numpy, random, torch) para reproducibilidad.
- Registrar versiones de paquetes (p. ej. `pip freeze > requirements.txt` o usar poetry/conda env).
- Guardar configuraciones en `config/*.yml`.
- Versionar modelos con nombres que incluyan fecha y métricas (ej. `model_2025-12-22_auc0.82.pt`).

Buenas prácticas y consideraciones
---------------------------------
- Tratar con cuidado clientes sin CustomerID (puede representarlos como unknown o descartarlos según objetivo).
- Manejar outliers en Quantity y Price (p. ej. winsorizing o truncado).
- Considerar la estacionalidad y ventana temporal al definir target de recompra.
- Evitar data leakage: crear features solo a partir de información disponible hasta la fecha de corte.
- Evaluar coste-beneficio en decisiones de marketing (por ejemplo, coste de contacto vs. lift esperado).

Contribuciones
-------------
Si deseas contribuir:
1. Fork del repositorio.
2. Crear una rama con una breve descripción: `git checkout -b feat/nueva-funcionalidad`.
3. Añadir tests/documentación.
4. Abrir un pull request describiendo los cambios.

Licencia
--------
Este proyecto está disponible bajo la licencia MIT. (Agregar archivo LICENSE si procede.)

Créditos y referencias
----------------------
- Dataset: Online Retail II — UCI Machine Learning Repository.
- Librerías principales: pandas, scikit-learn, matplotlib, seaborn, XGBoost, PyTorch.

Contacto
--------
Para preguntas o feedback, abre un issue en el repositorio o contacta al autor/maintainer del repo.

Notas finales
-------------
Este README ofrece una guía completa para entender la intención y el flujo del proyecto. Para ejemplos concretos y código, revisa los notebooks en `notebooks/` y los scripts en `src/`.
