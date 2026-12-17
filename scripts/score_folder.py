# 사용(원본 Silent-Face 폴더 sfas 안에서): python score_folder.py data scores.csv
# data 구조:  data/real/<사람ID>/*.jpg   data/spoof/<공격종류>/<사람ID>/*.jpg
#   (사람ID 폴더가 없으면 바로 위 폴더 이름을 사람ID로 쓴다)
# 출력 scores.csv: path,label,attack_type,person,detected,real_prob (real_prob = 두 모델 평균의 real 확률)
import os, sys, csv
import cv2
import numpy as np
from src.anti_spoof_predict import AntiSpoofPredict
from src.generate_patches import CropImage
from src.utility import parse_model_name

root, out = sys.argv[1], sys.argv[2]
M = "./resources/anti_spoof_models"
mt, cr = AntiSpoofPredict(0), CropImage()
EXT = (".jpg", ".jpeg", ".png", ".bmp")
rows, n = [], 0
for dp, _, fs in os.walk(root):
    for f in sorted(fs):
        if not f.lower().endswith(EXT):
            continue
        p = os.path.join(dp, f)
        parts = os.path.relpath(p, root).split(os.sep)
        label = parts[0].lower()                      # real 또는 spoof
        if label not in ("real", "spoof"):
            continue
        atk = parts[1] if label == "spoof" and len(parts) > 3 else ("" if label == "real" else "attack")
        person = parts[-2] if len(parts) >= 3 else "unknown"
        img = cv2.imread(p)
        if img is None:
            continue
        bbox = mt.get_bbox(img)
        detected = bbox != [0, 0, 1, 1]              # 원본 검출기는 실패 시 [0,0,1,1] 반환
        prob = ""
        if detected:
            pred = np.zeros((1, 3))
            for m in os.listdir(M):
                h, w, t, s = parse_model_name(m)
                pred += mt.predict(cr.crop(org_img=img, bbox=bbox, scale=s, out_w=w, out_h=h, crop=s is not None),
                                   os.path.join(M, m))
            prob = round(float((pred / 2)[0][1]), 5)
        rows.append([p, label, atk, person, int(detected), prob])
        n += 1
        if n % 100 == 0:
            print(n, "장 처리")
with open(out, "w", newline="", encoding="utf-8-sig") as fh:
    csv.writer(fh).writerows([["path", "label", "attack_type", "person", "detected", "real_prob"]] + rows)
print("완료", n, "장 ->", out)
