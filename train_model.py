import os
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import LabelEncoder
import joblib
from torch.utils.data import Dataset, DataLoader

# 경로 설정
CSV_PATH = "dataset/outfit_dataset.csv"
MODEL_PATH = "dataset/outfit_model.pth"
ENCODER_DIR = "dataset/label_encoders"
os.makedirs("dataset", exist_ok=True)
os.makedirs(ENCODER_DIR, exist_ok=True)

# 입력/출력 컬럼 정의
input_cols = ["persona", "gender", "age_label", "weather", "skin_tone", "body_shape"]
output_cols = ["상의", "하의", "신발", "액세서리"]

# CSV 불러오기
df = pd.read_csv(CSV_PATH)

# LabelEncoder 적용
label_encoders = {}
for col in input_cols + output_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    label_encoders[col] = le
    joblib.dump(le, f"{ENCODER_DIR}/{col}.pkl")

# PyTorch Dataset
class OutfitDataset(Dataset):
    def __init__(self, dataframe):
        self.df = dataframe

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        X = torch.tensor(row[input_cols].values, dtype=torch.float32)
        y = [torch.tensor(row[col], dtype=torch.long) for col in output_cols]
        return X, y

dataset = OutfitDataset(df)
dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

# OutfitNet 정의 (predict.py와 동일)
class OutfitNet(nn.Module):
    def __init__(self, input_size, hidden_size, output_sizes):
        super(OutfitNet, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.fc2_list = nn.ModuleList([nn.Linear(hidden_size, out_size) for out_size in output_sizes])

    def forward(self, x):
        x = self.relu(self.fc1(x))
        return [fc(x) for fc in self.fc2_list]

# 모델 초기화
input_size = len(input_cols)
hidden_size = 64
output_sizes = [len(label_encoders[col].classes_) for col in output_cols]

model = OutfitNet(input_size, hidden_size, output_sizes)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 학습 루프
EPOCHS = 10
for epoch in range(EPOCHS):
    total_loss = 0
    for X, y in dataloader:
        optimizer.zero_grad()
        outputs = model(X)
        losses = [criterion(out, target) for out, target in zip(outputs, y)]
        loss = sum(losses)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Epoch [{epoch+1}/{EPOCHS}], Loss: {total_loss/len(dataloader):.4f}")

# 모델 저장
torch.save({
    "input_size": input_size,
    "hidden_size": hidden_size,
    "output_sizes": output_sizes,
    "model_state": model.state_dict()
}, MODEL_PATH)

print(f"✅ 모델 저장 완료: {MODEL_PATH}")
