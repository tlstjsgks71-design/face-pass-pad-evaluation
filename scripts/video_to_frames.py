# 사용: python video_to_frames.py webcam_ds\files data2 [--frames 10]
# webcam_ds\files\<클래스>\*.mp4  ->  data2\real\<영상이름>\*.png , data2\spoof\<클래스>\<영상이름>\*.png
# 클래스 이름이 real이면 실물, 나머지(print, monitor, mask, ...)는 위조로 취급한다. 영상 하나를 '사람 하나'로 본다(사람 단위 분할 대신 영상 단위).
import argparse, os
import cv2

ap = argparse.ArgumentParser()
ap.add_argument("src"); ap.add_argument("dst"); ap.add_argument("--frames", type=int, default=10)
a = ap.parse_args()
nv = nf = 0
for cls in sorted(os.listdir(a.src)):
    cd = os.path.join(a.src, cls)
    if not os.path.isdir(cd):
        continue
    for dp, _, fs in os.walk(cd):
        for f in sorted(fs):
            if not f.lower().endswith((".mp4", ".mov", ".avi", ".webm")):
                continue
            cap = cv2.VideoCapture(os.path.join(dp, f))
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if total <= 0:
                print("읽기 실패:", os.path.join(dp, f)); continue
            vid = os.path.splitext(f)[0]
            out = os.path.join(a.dst, "real", vid) if cls.lower() == "real" else os.path.join(a.dst, "spoof", cls, vid)
            os.makedirs(out, exist_ok=True)
            idxs = sorted({int(total * (i + 0.5) / a.frames) for i in range(a.frames)})
            for i in idxs:
                cap.set(cv2.CAP_PROP_POS_FRAMES, i)
                ok, img = cap.read()
                if ok:
                    cv2.imwrite(os.path.join(out, f"{vid}_{i:05d}.png"), img); nf += 1
            cap.release(); nv += 1
print(f"영상 {nv}개에서 프레임 {nf}장 -> {a.dst}")
