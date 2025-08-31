import torch
import torch.nn as nn
import pandas as pd
import joblib
import random
import requests

# 🔹 한글 → 영어 도시명 변환 딕셔너리
CITY_MAP = {
    "서울": "Seoul",
    "부산": "Busan",
    "대구": "Daegu",
    "인천": "Incheon",
    "광주": "Gwangju",
    "대전": "Daejeon",
    "울산": "Ulsan",
    "제주": "Jeju"
}

# 🔹 OpenWeather API 설정
OPENWEATHER_API_KEY = "b8cc9f8b378f3baf0ad972080ccc3a79"

def get_weather(city_kr):
    city = CITY_MAP.get(city_kr, city_kr)  # 한글 입력 → 영어 변환
    url = f"http://api.openweathermap.org/data/2.5/weather?q={city}&appid={OPENWEATHER_API_KEY}&lang=kr&units=metric"
    response = requests.get(url)
    data = response.json()
    if "main" not in data:
        return None
    temp = data["main"]["temp"]
    if temp >= 25:
        return "더움"
    elif temp >= 10:
        return "선선"
    else:
        return "추움"

# 🔹 OutfitNet 정의
class OutfitNet(nn.Module):
    def __init__(self, input_size, hidden_size, output_sizes):
        super(OutfitNet, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.fc2_list = nn.ModuleList([nn.Linear(hidden_size, out_size) for out_size in output_sizes])

    def forward(self, x):
        x = self.relu(self.fc1(x))
        return [fc(x) for fc in self.fc2_list]

# 🔹 학습된 모델 불러오기
checkpoint = torch.load("dataset/outfit_model.pth")
model = OutfitNet(checkpoint["input_size"], checkpoint["hidden_size"], checkpoint["output_sizes"])
model.load_state_dict(checkpoint["model_state"])
model.eval()

# 🔹 LabelEncoders 불러오기
input_cols = ["persona", "gender", "age_label", "weather", "skin_tone", "body_shape"]
output_cols = ["상의", "하의", "신발", "액세서리"]

label_encoders = {}
for col in input_cols + output_cols:
    label_encoders[col] = joblib.load(f"dataset/label_encoders/{col}.pkl")

# 🔹 사용자 입력
persona = input("스타일(persona): ")
gender = input("성별(gender): ")
age_label = input("연령대(예: 10대, 20대, 30대...): ")
city = input("지역(예: 서울, 부산, 대구...): ")
weather = get_weather(city)
print(f"📡 자동 감지된 날씨: {weather}")
skin_tone = input("피부톤(웜톤, 쿨톤): ")
body_shape = input("체형(마른, 보통, 통통, 역삼각형): ")

new_input = [persona, gender, age_label, weather, skin_tone, body_shape]
encoded_input = torch.tensor([label_encoders[col].transform([val])[0] for col, val in zip(input_cols, new_input)], dtype=torch.float32).unsqueeze(0)

# 🔹 예측
with torch.no_grad():
    outputs = model(encoded_input)

top_n = 3
predicted_outfit = {}
for col, out in zip(output_cols, outputs):
    probs = torch.softmax(out, dim=1).squeeze()
    top_probs, top_idx = torch.topk(probs, top_n)
    chosen_idx = random.choice(top_idx.tolist())
    predicted_outfit[col] = label_encoders[col].inverse_transform([chosen_idx])[0]

# 🔹 최종 결과 출력
print("\n✅ 추천 코디 결과:")
for col in output_cols:
    print(f"{col}: {predicted_outfit[col]}")





