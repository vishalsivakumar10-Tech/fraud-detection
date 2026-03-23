from fastapi import FastAPI, Request, HTTPException
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
import numpy as np
import joblib
import uvicorn

app = FastAPI(title="Heart Disease Prediction API")
templates = Jinja2Templates(directory="templates")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")
expected_features = getattr(scaler, "n_features_in_", None)


class HeartData(BaseModel):
    age: int
    sex: int
    cp: int
    trestbps: int
    chol: int
    fbs: int
    restecg: int
    thalach: int
    exang: int
    oldpeak: float
    slope: int
    ca: int
    thal: int


@app.get("/", response_class=HTMLResponse)
def ui(request: Request):
    return templates.TemplateResponse(request, "index.html", {"request": request})


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_type": type(model).__name__,
        "expected_features": expected_features,
    }


@app.post("/predict")
def predict(data: HeartData):
    try:
        # 13-feature payload (clean schema)
        x13 = [
            data.age,
            data.sex,
            data.cp,
            data.trestbps,
            data.chol,
            data.fbs,
            data.restecg,
            data.thalach,
            data.exang,
            data.oldpeak,
            data.slope,
            data.ca,
            data.thal
        ]

        # Handle old 15-feature model:
        # [id, age, sex, dataset, cp, trestbps, chol, fbs, restecg, thalch, exang, oldpeak, slope, ca, thal]
        if expected_features == 15:
            input_row = [0, data.age, data.sex, 0, data.cp, data.trestbps, data.chol,
                         data.fbs, data.restecg, data.thalach, data.exang,
                         data.oldpeak, data.slope, data.ca, data.thal]
        elif expected_features == 13:
            input_row = x13
        else:
            raise HTTPException(
                status_code=500,
                detail=f"Unsupported model/scaler feature count: {expected_features}"
            )

        input_data = np.array([input_row], dtype=float)
        scaled_data = scaler.transform(input_data)

        prediction = int(model.predict(scaled_data)[0])

        if hasattr(model, "predict_proba"):
            probability = float(model.predict_proba(scaled_data)[0][1]) * 100.0
        else:
            probability = 100.0 if prediction == 1 else 0.0

        result = "High Risk" if prediction == 1 else "Low Risk"

        return {
            "prediction": prediction,
            "risk_level": result,
            "probability": round(probability, 2)
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
