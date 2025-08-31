from flask import Flask, render_template, request
import torch
import joblib
import requests
import torch.nn as nn
import os  # 추가

app = Flask(__name__)

# 🔹 OpenWeather API 설정 (환경 변수 사용)
OPENWEATHER_API_KEY = os.environ.get("OPENWEATHER_API_KEY", None)
if not OPENWEATHER_API_KEY:
    print("Warning: OPENWEATHER_API_KEY not set. Weather API may fail.")

CITY_MAP = {"서울":"Seoul","부산":"Busan","대구":"Daegu","인천":"Incheon","광주":"Gwangju","대전":"Daejeon","울산":"Ulsan","제주":"Jeju"}

def get_weather(city_kr):
    city = CITY_MAP.get(city_kr, city_kr)
    url = f"http://api.openweathermap.org/data/2.5/weather?q={city}&appid={OPENWEATHER_API_KEY}&lang=kr&units=metric"
    response = requests.get(url).json()
    if "main" not in response: return None
    temp = response["main"]["temp"]
    if temp >= 25: return "더움"
    elif temp >= 10: return "선선"
    else: return "추움"

# 🔹 OutfitNet 정의
class OutfitNet(nn.Module):
    def __init__(self, input_size, hidden_size, output_sizes):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.fc2_list = nn.ModuleList([nn.Linear(hidden_size, out_size) for out_size in output_sizes])
    def forward(self, x):
        x = self.relu(self.fc1(x))
        return [fc(x) for fc in self.fc2_list]

# 🔹 모델 & LabelEncoders 불러오기
checkpoint = torch.load("dataset/outfit_model.pth", map_location="cpu")
model = OutfitNet(checkpoint["input_size"], checkpoint["hidden_size"], checkpoint["output_sizes"])
model.load_state_dict(checkpoint["model_state"])
model.eval()

input_cols = ["persona", "gender", "age_label", "weather", "skin_tone", "body_shape"]
output_cols = ["상의", "하의", "신발", "액세서리"]
label_encoders = {col: joblib.load(f"dataset/label_encoders/{col}.pkl") for col in input_cols + output_cols}

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        persona = request.form["persona"]
        gender = request.form["gender"]
        age_label = request.form["age_label"]
        city = request.form["city"]
        weather = get_weather(city)
        skin_tone = request.form["skin_tone"]
        body_shape = request.form["body_shape"]

        new_input = [persona, gender, age_label, weather, skin_tone, body_shape]
        encoded_input = torch.tensor([label_encoders[col].transform([val])[0] for col, val in zip(input_cols, new_input)], dtype=torch.float32).unsqueeze(0)

        with torch.no_grad():
            outputs = model(encoded_input)

        predicted_outfit = {}
        for col, out in zip(output_cols, outputs):
            probs = torch.softmax(out, dim=1).squeeze()
            pred_idx = torch.argmax(probs).item()
            predicted_outfit[col] = label_encoders[col].inverse_transform([pred_idx])[0]

        return render_template("index.html", result=predicted_outfit, weather=weather)

    return render_template("index.html", result=None)
