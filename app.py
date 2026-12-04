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
            body { font-family: system-ui, sans-serif; background: #0f172a; color: #f8fafc; display: flex; justify-content: center; align-items: center; min-height: 100vh; margin: 0; padding: 1.5rem 1rem; box-sizing: border-box; }
            .card { background: #1e293b; padding: 2rem; border-radius: 12px; width: 100%; max-width: 480px; box-shadow: 0 10px 25px rgba(0,0,0,0.4); }
            h2 { margin-top: 0; font-size: 1.3rem; text-align: center; }
            label { display: block; margin-top: 0.9rem; font-size: 0.9rem; color: #cbd5e1; }
            input { width: 100%; padding: 0.6rem; margin-top: 0.3rem; border-radius: 6px; border: 1px solid #334155; background: #0f172a; color: #fff; box-sizing: border-box; }
            button { width: 100%; margin-top: 1.5rem; padding: 0.75rem; background: #2563eb; color: white; border: none; border-radius: 6px; font-weight: bold; cursor: pointer; font-size: 1rem; }
            button:hover { background: #1d4ed8; }
            #resultado { margin-top: 1.2rem; padding: 0.9rem; border-radius: 6px; text-align: center; font-weight: bold; display: none; }
            
            .manual { margin-top: 1.6rem; padding-top: 1.2rem; border-top: 1px solid #334155; font-size: 0.85rem; color: #cbd5e1; }
            .manual h3 { margin: 0 0 0.6rem 0; font-size: 0.95rem; color: #f8fafc; }
            .manual p { margin: 0 0 0.8rem 0; line-height: 1.4; color: #94a3b8; font-size: 0.8rem; }
            .manual table { width: 100%; border-collapse: collapse; font-size: 0.8rem; margin-bottom: 0.6rem; }
            .manual th, .manual td { text-align: left; padding: 0.45rem 0.4rem; border-bottom: 1px solid #334155; }
            .manual th { color: #94a3b8; font-weight: 600; }
            .tag-auth { color: #34d399; font-weight: 600; }
            .tag-fake { color: #f87171; font-weight: 600; }

            .footer { margin-top: 1.2rem; text-align: center; font-size: 0.8rem; }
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

            <div class="manual">
                <h3>Guía de referencia y umbrales</h3>
                <p>Valores extraídos de la transformada Wavelet de la imagen del billete. Aunque el modelo <strong>KNN (k=1)</strong> evalúa la distancia euclidiana conjunta en los 4 ejes, estos son los rangos típicos observados:</p>
                <table>
                    <thead>
                        <tr>
                            <th>Atributo</th>
                            <th>Auténtico (Clase 0)</th>
                            <th>Falsificado (Clase 1)</th>
                        </tr>
                    </thead>
                    <tbody>
                        <tr>
                            <td><strong>Varianza</strong></td>
                            <td class="tag-auth">&gt; 0.30 (típicamente 0.5 a 6.8)</td>
                            <td class="tag-fake">&le; 0.30 (frecuente &lt; 0)</td>
                        </tr>
                        <tr>
                            <td><strong>Asimetría</strong></td>
                            <td class="tag-auth">&gt; 0.0 (típicamente 1.0 a 12.9)</td>
                            <td class="tag-fake">&le; 0.0 (frecuente -13.7 a 2.0)</td>
                        </tr>
                        <tr>
                            <td><strong>Curtosis</strong></td>
                            <td class="tag-auth">-5.2 a 8.8 (moderada)</td>
                            <td class="tag-fake">Valores extremos (&gt; 8.0 o muy bajos)</td>
                        </tr>
                        <tr>
                            <td><strong>Entropía</strong></td>
                            <td class="tag-auth">-8.5 a 2.4</td>
                            <td class="tag-fake">-7.5 a 2.1 (alta superposición)</td>
                        </tr>
                    </tbody>
                </table>
                <p style="margin-bottom:0;"><strong>Nota:</strong> La <em>varianza</em> y la <em>asimetría</em> son las variables con mayor poder discriminante; valores negativos simultáneos en ambas suelen indicar falsificación.</p>
            </div>

            <div class="footer"><a href="/docs" target="_blank">Ver documentación API (/docs)</a></div>
        </div>

        <script>
            document.getElementById("form-prediccion").addEventListener("submit", async (e) => {
                e.preventDefault();
                const resDiv = document.getElementById("resultado");
                resDiv.style.display = "block";
                resDiv.style.background = "#334155";
                resDiv.textContent = "Consultando modelo...";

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
                    resDiv.style.background = data.clase === 0 ? "#065f46" : "#991b1b";
                    resDiv.textContent = `Billete ${data.resultado.toUpperCase()} (Clase ${data.clase})`;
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
