# 사용: python prep_axon.py axon_ds data3 [--frames 10] [--height 720]
# axon_ds 폴더를 score_folder.py가 읽는 구조로 바꾼다.
#   정상(real): axon_ds\Selfies\*.jpg  (정지 사진. 영상이 아님에 주의)
#   위조(spoof): display = Replay_display_attacks\Screen 영상, mobile = Replay_mobile_attacks\* 영상, cutout = Cutout_attacks 영상
# 영상은 프레임 N장을 균등 간격으로 뽑고, 세로 height 이하로 줄여서 PNG로 저장한다(4K 그대로면 느리다).
import argparse, os
import cv2, numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("src"); ap.add_argument("dst")
ap.add_argument("--frames", type=int, default=10); ap.add_argument("--height", type=int, default=720)
a = ap.parse_args()

def shrink(img):
    h = img.shape[0]
    if h > a.height:
        s = a.height / h; img = cv2.resize(img, (int(img.shape[1] * s), a.height), interpolation=cv2.INTER_AREA)
    return img

def save(path, img):
    ok, buf = cv2.imencode(".png", img)
    if ok: buf.tofile(path)

def read_img(p):
    return cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)

# 정상: Selfies
sd = os.path.join(a.src, "Selfies"); nr = 0
for f in sorted(os.listdir(sd)) if os.path.isdir(sd) else []:
    if f.lower().endswith((".jpg", ".jpeg", ".png")):
        img = read_img(os.path.join(sd, f))
        if img is None: print("읽기 실패:", f); continue
        out = os.path.join(a.dst, "real", os.path.splitext(f)[0]); os.makedirs(out, exist_ok=True)
        save(os.path.join(out, "0.png"), shrink(img)); nr += 1
print("정상 사진:", nr)

SPOOF = {"display": os.path.join("Replay_display_attacks", "Screen"),
         "mobile": "Replay_mobile_attacks", "cutout": "Cutout_attacks"}
for cls, rel in SPOOF.items():
    base = os.path.join(a.src, rel); nv = 0
    for dp, _, fs in os.walk(base):
        for f in sorted(fs):
            if not f.lower().endswith((".mp4", ".mov", ".avi")): continue
            p = os.path.join(dp, f); cap = cv2.VideoCapture(p); total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if total <= 0: print("읽기 실패(코덱?):", p); continue
            out = os.path.join(a.dst, "spoof", cls, os.path.splitext(f)[0]); os.makedirs(out, exist_ok=True); got = 0
            for i in sorted({int(total * (k + 0.5) / a.frames) for k in range(a.frames)}):
                cap.set(cv2.CAP_PROP_POS_FRAMES, i); ok, img = cap.read()
                if ok: save(os.path.join(out, f"{i}.png"), shrink(img)); got += 1
            cap.release(); nv += 1; print(f"{cls} {f}: {got}장")
    print(f"== {cls}: 영상 {nv}개")
print("완료 →", os.path.abspath(a.dst))
