from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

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


@app.get("/", summary="Estado de la API")
def estado():
    return {"estado": "lista", "modelo": "KNN (k=1)", "documentacion": "/docs"}


@app.post("/predecir", summary="Clasificar un espécimen")
def predecir(datos: Atributos) -> Prediccion:
    row = [[datos.varianza, datos.asimetria, datos.curtosis, datos.entropia]]
    clase = int(app.state.model.predict(row)[0])
    return Prediccion(clase=clase, resultado="falsificado" if clase == 1 else "auténtico")

