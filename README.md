# API de autenticación de billetes G06

La API permite pedir una predicción al modelo KNN de la V6 mediante HTTP. Trabaja con cuatro características numéricas ya extraídas. La clasificación es una demostración académica con especímenes del dataset.

## Iniciar en Windows

Extrae el ZIP y abre PowerShell en la carpeta extraída. Usa Python 3.11 o posterior.

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8765
```

Abre http://127.0.0.1:8765/docs. En **POST /predecir**, pulsa **Try it out** y luego **Execute**. La API devuelve la clase 0 (auténtico) o 1 (falsificado). El panel interactivo de Swagger requiere Internet para cargar sus recursos. La API se puede consultar también desde PowerShell:

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8765/predecir -ContentType 'application/json' -Body '{"varianza":3.6216,"asimetria":8.6661,"curtosis":-2.8073,"entropia":-0.44699}'
```

Al arrancar se ajusta un KNN euclidiano con un vecino y sin estandarizar sobre los 943 registros de entrenamiento de la V6. Se reproduce la deduplicación exacta y la partición estratificada 70/30 con semilla 38. La API valida que estén los cuatro campos y que sean números finitos. Una entrada inválida recibe HTTP 422. La especificación OpenAPI está en `/openapi.json`.

Fuente de los datos: Lohweg, V. (2012). *Banknote Authentication*. UCI Machine Learning Repository. https://doi.org/10.24432/C55P57 (CC BY 4.0).

