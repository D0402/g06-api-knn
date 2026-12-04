from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal
from fastapi.responses import HTMLResponse
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

DATA = Path(__file__).with_name("data_banknote_authentication.txt")
EXAMPLE = {"varianza": 3.6216, "asimetria": 8.6661, "curtosis": -2.8073, "entropia": -0.44699}
Number = Annotated[float, Field(strict=True, allow_inf_nan=False, ge=-1e6, le=1e6)]


class Atributos(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [EXAMPLE]})
    varianza: Number
    asimetria: Number
    curtosis: Number
    entropia: Number


class Prediccion(BaseModel):
    clase: Literal[0, 1]
    resultado: Literal["auténtico", "falsificado"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Misma deduplicación y partición que el notebook V6. Se ajusta solo con entrenamiento.
    raw = np.loadtxt(DATA, delimiter=",")
    _, first = np.unique(raw, axis=0, return_index=True)
    data = raw[np.sort(first)]
    features, labels = data[:, :-1], data[:, -1].astype(int)
    x_train, _, y_train, _ = train_test_split(
        features, labels, test_size=0.30, stratify=labels, random_state=38,
    )
    app.state.model = KNeighborsClassifier(n_neighbors=1, metric="euclidean", weights="uniform")
    app.state.model.fit(x_train, y_train)
    yield


app = FastAPI(
    title="G06 · Autenticación de billetes",
    description="API del modelo KNN del notebook V6. Recibe cuatro atributos numéricos y devuelve una clase predicha.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/", response_class=HTMLResponse)
def interfaz_web():
    return """
    <!DOCTYPE html>
    <html lang="es">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Autenticación de Billetes - KNN</title>
        <style>
            body { font-family: system-ui, sans-serif; background: #0f172a; color: #f8fafc; display: flex; justify-content: center; align-items: center; min-height: 100vh; margin: 0; }
            .card { background: #1e293b; padding: 2rem; border-radius: 12px; width: 100%; max-width: 400px; box-shadow: 0 10px 25px rgba(0,0,0,0.4); }
            h2 { margin-top: 0; font-size: 1.3rem; text-align: center; }
            label { display: block; margin-top: 0.9rem; font-size: 0.9rem; color: #cbd5e1; }
            input { width: 100%; padding: 0.6rem; margin-top: 0.3rem; border-radius: 6px; border: 1px solid #334155; background: #0f172a; color: #fff; box-sizing: border-box; }
            button { width: 100%; margin-top: 1.5rem; padding: 0.75rem; background: #2563eb; color: white; border: none; border-radius: 6px; font-weight: bold; cursor: pointer; font-size: 1rem; }
            button:hover { background: #1d4ed8; }
            #resultado { margin-top: 1.2rem; padding: 0.9rem; border-radius: 6px; text-align: center; font-weight: bold; display: none; }
            .footer { margin-top: 1rem; text-align: center; font-size: 0.8rem; }
            .footer a { color: #60a5fa; text-decoration: none; }
        </style>
    </head>
    <body>
        <div class="card">
            <h2>Detector de Billetes (KNN)</h2>
            <form id="form-prediccion">
                <label>Varianza (variance)</label>
                <input type="number" step="any" id="varianza" value="3.6216" required>
                <label>Asimetría (skewness)</label>
                <input type="number" step="any" id="asimetria" value="8.6661" required>
                <label>Curtosis (curtosis)</label>
                <input type="number" step="any" id="curtosis" value="-2.8073" required>
                <label>Entropía (entropy)</label>
                <input type="number" step="any" id="entropia" value="-0.44699" required>
                <button type="submit">Verificar billete</button>
            </form>
            <div id="resultado"></div>
            <div class="footer"><a href="/docs" target="_blank">Ver documentación API (/docs)</a></div>
        </div>

        <script>
            document.getElementById("form-prediccion").addEventListener("submit", async (e) => {
                e.preventDefault();
                const resDiv = document.getElementById("resultado");
                resDiv.style.display = "block";
                resDiv.style.background = "#334155";
                resDiv.textContent = "Consultando modelo...";

                // Ajusta los nombres de estas 4 claves si en tu app.py tienen otros nombres
                const payload = {
                    varianza: parseFloat(document.getElementById("varianza").value),
                    asimetria: parseFloat(document.getElementById("asimetria").value),
                    curtosis: parseFloat(document.getElementById("curtosis").value),
                    entropia: parseFloat(document.getElementById("entropia").value)
                };

                try {
                    const resp = await fetch("/predecir", {
                        method: "POST",
                        headers: { "Content-Type": "application/json" },
                        body: JSON.stringify(payload)
                    });
                    const data = await resp.json();
                    resDiv.style.background = "#065f46";
                    resDiv.textContent = "Resultado: " + JSON.stringify(data);
                } catch (err) {
                    resDiv.style.background = "#991b1b";
                    resDiv.textContent = "Error al conectar con el modelo";
                }
            });
        </script>
    </body>
    </html>
    """

@app.post("/predecir", summary="Clasificar un espécimen")
def predecir(datos: Atributos) -> Prediccion:
    row = [[datos.varianza, datos.asimetria, datos.curtosis, datos.entropia]]
    clase = int(app.state.model.predict(row)[0])
    return Prediccion(clase=clase, resultado="falsificado" if clase == 1 else "auténtico")

