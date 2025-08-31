import os
import json
import pandas as pd
from pathlib import Path

# JSON 폴더 경로
JSON_ROOT = Path("dataset/JSON")
OUTPUT_CSV = Path("dataset/outfit_dataset.csv")

rows = []

def safe_iter(obj):
    """dict면 .items(), list면 enumerate(), 아니면 빈 리스트"""
    if isinstance(obj, dict):
        return obj.items()
    elif isinstance(obj, list):
        return enumerate(obj)
    else:
        return []

# 모든 JSON 파일 탐색
for dirpath, _, filenames in os.walk(JSON_ROOT):
    for filename in filenames:
        if filename.endswith(".json"):
            json_path = Path(dirpath) / filename
            persona = filename.replace(".json", "")
            age_group = json_path.parent.name  # 예: teen_female ...

            with open(json_path, "r", encoding="utf-8") as f:
                try:
                    data = json.load(f)
                except Exception as e:
                    print(f"⚠️ {json_path} 읽기 오류:", e)
                    continue

            try:
                for gender, gdata in safe_iter(data.get(persona, {})):
                    for age_label, adata in safe_iter(gdata):
                        for weather, wdata in safe_iter(adata):
                            for skin, sdata in safe_iter(wdata):
                                for body, outfits in safe_iter(sdata):
                                    if isinstance(outfits, list):
                                        for outfit in outfits:
                                            rows.append({
                                                "persona": persona,
                                                "age_group": age_group,
                                                "gender": gender,
                                                "age_label": age_label,
                                                "weather": weather,
                                                "skin_tone": skin,
                                                "body_shape": body,
                                                "상의": outfit.get("상의", ""),
                                                "하의": outfit.get("하의", ""),
                                                "신발": outfit.get("신발", ""),
                                                "액세서리": outfit.get("액세서리", "")
                                            })
                                    elif isinstance(outfits, dict):
                                        rows.append({
                                            "persona": persona,
                                            "age_group": age_group,
                                            "gender": gender,
                                            "age_label": age_label,
                                            "weather": weather,
                                            "skin_tone": skin,
                                            "body_shape": body,
                                            "상의": outfits.get("상의", ""),
                                            "하의": outfits.get("하의", ""),
                                            "신발": outfits.get("신발", ""),
                                            "액세서리": outfits.get("액세서리", "")
                                        })
            except Exception as e:
                print(f"⚠️ {json_path} 파싱 오류:", e)

# CSV 저장
df = pd.DataFrame(rows)
OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
print(f"✅ CSV 저장 완료: {OUTPUT_CSV} (총 {len(df)}행)")

