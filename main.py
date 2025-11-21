



from fastapi import FastAPI, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pickle

# Load ML model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

app = FastAPI()

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic model
class IrisData(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

# Labels
labels = ["Iris-setosa", "Iris-versicolor", "Iris-virginica"]

# ----------------------------
# 🟢 API: Predict Iris Flower
# ----------------------------
@app.post("/predict")
def predict(data: IrisData):
    features = [[
        data.sepal_length,
        data.sepal_width,
        data.petal_length,
        data.petal_width
    ]]

    pred = model.predict(features)[0]
    flower_name = labels[pred]

    return {"prediction": flower_name}


# ----------------------------
# 🟢 UI: Serve HTML Frontend
# ----------------------------
@app.get("/")
def home():

    html_content = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Iris Flower Prediction</title>
        <style>
            body {
                font-family: 'Segoe UI', Arial, sans-serif;
                background: linear-gradient(135deg, #e0c3fc 0%, #8ec5fc 100%);
                max-width: 420px;
                margin: 30px auto;
                padding: 30px 20px 20px 20px;
                border-radius: 18px;
                box-shadow: 0 4px 24px rgba(0,0,0,0.13);
            }
            h2 {
                text-align: center;
                color: #5a189a;
                margin-bottom: 18px;
            }
            input, button {
                width: 100%;
                padding: 12px;
                margin: 10px 0;
                border-radius: 8px;
                border: 1px solid #bdbdbd;
                font-size: 16px;
                box-sizing: border-box;
            }
            button {
                background: linear-gradient(90deg, #5a189a 0%, #8ec5fc 100%);
                color: white;
                font-weight: bold;
                border: none;
                cursor: pointer;
                transition: background 0.3s;
            }
            button:hover {
                background: linear-gradient(90deg, #8ec5fc 0%, #5a189a 100%);
            }
            #result {
                font-size: 20px;
                margin-top: 18px;
                font-weight: bold;
                text-align: center;
                color: #22223b;
            }
            #flower-img {
                display: block;
                margin: 18px auto 0 auto;
                max-width: 220px;
                border-radius: 12px;
                box-shadow: 0 2px 12px rgba(90,24,154,0.13);
            }
        </style>
    </head>
    <body>

    <h2>🌸 Iris Flower Predictor 🌸</h2>

    <input id="sl" type="number" step="0.1" placeholder="Sepal Length">
    <input id="sw" type="number" step="0.1" placeholder="Sepal Width">
    <input id="pl" type="number" step="0.1" placeholder="Petal Length">
    <input id="pw" type="number" step="0.1" placeholder="Petal Width">

    <button onclick="predict()">Predict Flower</button>

    <div id="result"></div>
    <img id="flower-img" style="display:none;" />

    <script>
    // Flower images (public domain)
    const flowerImages = {
        "Iris-setosa": "https://upload.wikimedia.org/wikipedia/commons/thumb/a/a7/Irissetosa1.jpg/1280px-Irissetosa1.jpg",
        "Iris-versicolor": "https://upload.wikimedia.org/wikipedia/commons/2/27/Blue_Flag%2C_Ottawa.jpg",
        "Iris-virginica": "https://upload.wikimedia.org/wikipedia/commons/thumb/f/f8/Iris_virginica_2.jpg/960px-Iris_virginica_2.jpg"
    };

    async function predict() {
        const data = {
            sepal_length: parseFloat(document.getElementById("sl").value),
            sepal_width: parseFloat(document.getElementById("sw").value),
            petal_length: parseFloat(document.getElementById("pl").value),
            petal_width: parseFloat(document.getElementById("pw").value)
        };

        const res = await fetch("/predict", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(data)
        });

        const result = await res.json();
        document.getElementById("result").innerText = "Prediction: " + result.prediction;

        // Show flower image
        const img = document.getElementById("flower-img");
        if (flowerImages[result.prediction]) {
            img.src = flowerImages[result.prediction];
            img.style.display = "block";
            img.alt = result.prediction;
        } else {
            img.style.display = "none";
        }
    }
    </script>

    </body>
    </html>
    """

    return Response(content=html_content, media_type="text/html")
