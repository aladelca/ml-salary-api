# API FastAPI Para Prediccion De Salary Con Feature Engineering Interno

## Goal

- Exponer el modelo ya entrenado en `models/best_model.pkl` mediante un endpoint `POST /predict` con FastAPI.
- Aceptar en el request solo las variables originales usadas en entrenamiento, sin pedir `total_skills` ni `interaction_experience_skills`.
- Reconstruir las features derivadas dentro del flujo de inferencia antes de llamar a `CatBoostRegressor.predict`.
- Dejar la implementacion lista para ejecutarse, probarse y validarse desde la raiz del repo.

## Request Snapshot

- User request: "Revisar `notebooks/experimentacion.ipynb` y crear un plan detallado para desplegar el modelo ya entrenado con una API FastAPI. En `predict` solo se deben enviar las variables originales del dataframe y las variables calculadas por feature engineering deben reconstruirse dentro del endpoint."
- Owner or issue: `None`
- Plan file: `plans/20260326-2048-fastapi-predict-api.md`

## Current State

- El repo contiene solo artefactos de experimentacion y modelo: `notebooks/experimentacion.ipynb`, `notebooks/otro_notebook.ipynb` y `models/best_model.pkl`.
- `notebooks/experimentacion.ipynb` concentra toda la logica actual:
  - Cell 7 crea `total_skills` e `interaction_experience_skills`.
  - Cell 10 define `VARS` con 16 columnas de entrenamiento.
  - Cell 13 entrena un `CatBoostRegressor` con features categoricas por nombre.
  - Cell 15 ajusta hiperparametros con Optuna y sobrescribe `best_model`.
- El artefacto `models/best_model.pkl` existe y carga correctamente como `catboost.core.CatBoostRegressor`.
- El modelo serializado expone `feature_names_` con este orden exacto:
  - `job_title`
  - `company_size`
  - `company_industry`
  - `country`
  - `remote_type`
  - `years_experience`
  - `education_level`
  - `skills_python`
  - `skills_sql`
  - `skills_ml`
  - `skills_deep_learning`
  - `skills_cloud`
  - `hiring_urgency`
  - `job_openings`
  - `total_skills`
  - `interaction_experience_skills`
- No existe hoy una aplicacion backend, package layout, endpoint HTTP, `requirements.txt`, `pyproject.toml`, tests ni configuracion de `ruff` o `mypy`.
- La carpeta `.venv/` existe con Python `3.12.0`, pero actualmente no tiene instalados `fastapi`, `pytest`, `ruff` ni `mypy`.

## Findings

- El contrato de entrada deseado puede inferirse con evidencia del notebook y del dataset: el endpoint debe recibir 14 variables originales y derivar internamente las 2 adicionales.
- Las 14 variables originales requeridas por el request son:
  - `job_title: str`
  - `company_size: str`
  - `company_industry: str`
  - `country: str`
  - `remote_type: str`
  - `years_experience: int`
  - `education_level: str`
  - `skills_python: int`
  - `skills_sql: int`
  - `skills_ml: int`
  - `skills_deep_learning: int`
  - `skills_cloud: int`
  - `hiring_urgency: str`
  - `job_openings: int`
- El feature engineering actual es deterministico y debe replicarse tal cual:
  - `total_skills = skills_python + skills_sql + skills_ml + skills_deep_learning + skills_cloud`
  - `interaction_experience_skills = total_skills * years_experience`
- Los flags de skills son enteros binarios `0/1` en el dataset y deben validarse como tales en el esquema de entrada.
- El modelo fue entrenado con strings crudos para las variables categoricas y CatBoost maneja internamente esas columnas; no hace falta serializar un encoder adicional.
- Para no introducir drift entre entrenamiento e inferencia, la API debe construir un `DataFrame` con columnas y orden exactamente iguales a `model.feature_names_`.
- Dado que el artefacto actual es `pickle`, la implementacion debe fijar versiones compatibles de `catboost`, `pandas` y Python, y validar la carga al iniciar el servicio.

## Scope

### In scope

- Crear una API FastAPI minima con `POST /predict`.
- Definir request y response schemas para inferencia individual.
- Reconstruir las features derivadas dentro del flujo de prediccion.
- Cargar `models/best_model.pkl` desde el servicio y reutilizarlo entre requests.
- Agregar pruebas unitarias e integracion para contrato, feature engineering e inferencia.
- Introducir la configuracion minima de dependencias y tooling (`ruff`, `mypy`, `pytest`) porque hoy no existe.
- Documentar como instalar dependencias y levantar la API localmente.

### Out of scope

- Reentrenar, recalibrar o reemplazar el modelo.
- Exponer endpoints de batch scoring, upload de archivos o predicciones masivas.
- Persistir requests/responses en base de datos.
- Autenticacion, rate limiting, observabilidad avanzada, Docker o despliegue a cloud.
- Cambiar el formato del artefacto a `.cbm`; eso puede evaluarse despues si el `pickle` genera problemas de compatibilidad.

## File Plan

| Path | Action | Details |
| --- | --- | --- |
| `app/__init__.py` | create | Marcar el paquete Python de la API. |
| `app/main.py` | create | Crear la instancia `FastAPI`, registrar `POST /predict` y cablear el servicio de inferencia. |
| `app/schemas.py` | create | Definir `PredictRequest` con las 14 variables originales y `PredictResponse` con la salida de salary. |
| `app/feature_engineering.py` | create | Implementar `build_inference_frame(payload)` para calcular `total_skills`, `interaction_experience_skills` y devolver un `DataFrame` en el orden esperado por el modelo. |
| `app/model.py` | create | Implementar `load_model()` con cache, validacion del artefacto `CatBoostRegressor` y `predict_salary(frame)` con salida `float`. |
| `requirements.txt` | create | Declarar dependencias runtime y de desarrollo necesarias para el servicio y las pruebas. |
| `pyproject.toml` | create | Centralizar configuracion de `ruff`, `mypy` y `pytest` para el repo. |
| `tests/conftest.py` | create | Exponer fixtures reutilizables para payload valido, carga del modelo y `TestClient`. |
| `tests/test_feature_engineering.py` | create | Cubrir formulas de features derivadas, tipos basicos y orden de columnas contra `model.feature_names_`. |
| `tests/test_predict_api.py` | create | Validar `POST /predict`, errores 422 por payload invalido y consistencia entre API y prediccion directa del modelo. |
| `.gitignore` | modify | Ignorar caches de Python, pytest, mypy, ruff y artefactos locales del servicio sin tocar `models/best_model.pkl`. |
| `README.md` | create | Documentar instalacion, comando de arranque y ejemplo de request/response para `POST /predict`. |
| `models/best_model.pkl` | reuse | Consumir el artefacto actual sin reserializarlo en esta iteracion. |

## Data and Contract Changes

- Nuevo contrato HTTP:
  - Metodo: `POST`
  - Path: `/predict`
  - Content-Type: `application/json`
- Request body propuesto:

```json
{
  "job_title": "Data Scientist",
  "company_size": "Medium",
  "company_industry": "Technology",
  "country": "USA",
  "remote_type": "Hybrid",
  "years_experience": 5,
  "education_level": "Master",
  "skills_python": 1,
  "skills_sql": 1,
  "skills_ml": 1,
  "skills_deep_learning": 0,
  "skills_cloud": 1,
  "hiring_urgency": "Medium",
  "job_openings": 3
}
```

- Response body recomendado:

```json
{
  "salary_prediction": 118532.47
}
```

- Transformaciones internas obligatorias antes de predecir:
  - Calcular `total_skills`.
  - Calcular `interaction_experience_skills`.
  - Ensamblar `DataFrame` de una fila con orden exacto igual a `model.feature_names_`.
- Configuracion recomendada:
  - Variable opcional `MODEL_PATH` con default `models/best_model.pkl`.
  - Si no se quiere exponer env vars en la primera iteracion, usar constante local y dejar el path centralizado en `app/model.py`.

## Implementation Steps

1. Preparar la estructura base del servicio.
   - Crear `app/` y `tests/`.
   - Crear `requirements.txt` con al menos `fastapi`, `uvicorn`, `pandas`, `catboost`, `pydantic`, `pytest`, `httpx`, `ruff` y `mypy`.
   - Crear `pyproject.toml` con configuracion minima de `ruff`, `mypy` y `pytest`.
   - Actualizar `.gitignore` para no versionar caches de tooling y Python.

2. Fijar el contrato de inferencia a partir del notebook.
   - Implementar `PredictRequest` en `app/schemas.py` solo con las 14 columnas originales.
   - Validar `skills_python`, `skills_sql`, `skills_ml`, `skills_deep_learning` y `skills_cloud` como enteros `0/1`.
   - Validar `years_experience` y `job_openings` como enteros no negativos.
   - Mantener categoricas como `str` para no bloquear valores nuevos que CatBoost puede manejar.
   - Implementar `PredictResponse` con `salary_prediction: float`.

3. Extraer y centralizar el feature engineering de inferencia.
   - Implementar `build_inference_frame(payload: PredictRequest) -> pd.DataFrame` en `app/feature_engineering.py`.
   - Calcular `total_skills` e `interaction_experience_skills` replicando exactamente las formulas del notebook.
   - Construir un `DataFrame` de una sola fila.
   - Reordenar columnas usando `model.feature_names_` como fuente de verdad o una constante identica validada contra el modelo.
   - Fallar con error explicito si falta una columna esperada o si el orden final no coincide.

4. Implementar el cargado seguro del modelo.
   - Crear `load_model()` en `app/model.py` con `functools.lru_cache` o cache equivalente para cargar el artefacto una sola vez por proceso.
   - Verificar que el objeto cargado sea una instancia de `CatBoostRegressor`.
   - Exponer `predict_salary(frame: pd.DataFrame) -> float` que ejecute `model.predict(frame)` y normalice la salida a `float`.
   - Manejar errores de carga o prediccion con excepciones propias o `RuntimeError` claros para mapearlos luego a HTTP 500.

5. Implementar la API FastAPI.
   - Crear `app/main.py` con la aplicacion FastAPI.
   - Registrar `POST /predict`.
   - En el handler: parsear `PredictRequest`, construir el frame con feature engineering, cargar el modelo, ejecutar la prediccion y devolver `PredictResponse`.
   - Respetar el contrato de que el cliente nunca envía features derivadas.
   - Traducir fallos de inferencia a errores HTTP controlados sin filtrar tracebacks internos en la respuesta.

6. Agregar pruebas de feature engineering.
   - En `tests/test_feature_engineering.py`, validar que `total_skills` sea la suma correcta de los cinco flags.
   - Validar que `interaction_experience_skills` sea `total_skills * years_experience`.
   - Validar que el `DataFrame` final tenga exactamente 16 columnas y el mismo orden que `models/best_model.pkl`.
   - Validar que el request no pueda incluir campos extra si se decide configurar el esquema con `extra="forbid"`.

7. Agregar pruebas del endpoint.
   - En `tests/test_predict_api.py`, crear un payload valido representativo del dataset.
   - Verificar `200 OK` y que `salary_prediction` exista y sea numerico.
   - Verificar `422` cuando falte una variable original obligatoria.
   - Verificar `422` cuando un flag de skill salga del dominio `0/1`.
   - Agregar una prueba de regresion que compare la respuesta del endpoint contra `predict_salary(build_inference_frame(payload))` para el mismo payload.

8. Documentar la ejecucion local.
   - Crear `README.md` con instalacion en la `.venv`, arranque con `uvicorn` y ejemplo `curl`.
   - Documentar que el modelo actual vive en `models/best_model.pkl`.
   - Aclarar que el request no acepta `total_skills` ni `interaction_experience_skills` porque se calculan en servidor.

9. Validar el flujo completo antes de cerrar la implementacion.
   - Instalar dependencias en `.venv`.
   - Ejecutar format, lint, mypy y tests desde la raiz del repo.
   - Probar manualmente `POST /predict` con un payload valido.

## Tests

- Unit: `tests/test_feature_engineering.py` cubrir formulas derivadas, restricciones del payload y orden de columnas.
- Integration: `tests/test_predict_api.py` validar `POST /predict` con `fastapi.testclient.TestClient`.
- Regression: `tests/test_predict_api.py` comparar la salida del endpoint contra la prediccion directa del modelo para el mismo payload.
- Negative cases:
  - Campo obligatorio ausente.
  - Flag binario fuera de rango.
  - Valor numerico negativo en `years_experience` o `job_openings`.
  - Error de carga del modelo si el archivo no existe o no es compatible.

## Validation

- Install deps: `./.venv/bin/pip install -r requirements.txt`
- Run API locally: `./.venv/bin/python -m uvicorn app.main:app --reload`
- Format: `./.venv/bin/python -m ruff format --check app tests`
- Lint: `./.venv/bin/python -m ruff check app tests`
- Types: `./.venv/bin/python -m mypy app`
- Tests: `./.venv/bin/python -m pytest tests`

## Risks and Mitigations

- Riesgo: drift entre el notebook y la API al recalcular features derivadas.
  - Mitigacion: mover la logica de inferencia a `app/feature_engineering.py`, probar formulas y verificar orden contra `model.feature_names_`.
- Riesgo: incompatibilidad futura del `pickle` con nuevas versiones de `catboost` o Python.
  - Mitigacion: fijar dependencias en `requirements.txt`, validar la carga al iniciar el servicio y dejar el cambio a formato nativo `.cbm` como siguiente iteracion si aparece el problema.
- Riesgo: restriccion excesiva del schema para categoricas y rechazo de valores nuevos validos.
  - Mitigacion: validar solo tipo `str` en categoricas y no usar enums cerrados en esta primera version.
- Riesgo: repo sin tooling previo, por lo que el primer corte puede fallar por configuracion y no por logica.
  - Mitigacion: incluir `pyproject.toml`, `requirements.txt`, `.gitignore` y comandos de validacion como parte del mismo feature.

## Open Questions

- None

## Acceptance Criteria

- Existe un endpoint `POST /predict` en FastAPI que recibe solo las 14 variables originales del dataset usadas por el modelo.
- La API calcula internamente `total_skills` e `interaction_experience_skills` antes de predecir.
- El `DataFrame` de inferencia respeta exactamente el orden de features esperado por `models/best_model.pkl`.
- La respuesta devuelve una prediccion numerica bajo una clave clara como `salary_prediction`.
- El repo incluye pruebas para feature engineering, contrato HTTP y consistencia de inferencia.
- El repo incluye comandos ejecutables para instalar dependencias, correr la API, correr `ruff`, `mypy` y `pytest`.

## Definition of Done

- Servicio FastAPI minimo implementado y ejecutable desde la raiz del repo.
- `POST /predict` funcionando con el artefacto existente `models/best_model.pkl`.
- Feature engineering de inferencia centralizado y cubierto por tests.
- `README.md` con instrucciones de arranque y ejemplo de uso.
- `ruff`, `mypy` y `pytest` configurados y pasando en la `.venv`.
- Plan actualizado si durante la implementacion cambia el alcance tecnico.
