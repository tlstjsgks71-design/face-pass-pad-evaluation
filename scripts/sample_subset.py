# 사용: python sample_subset.py <CelebA_Spoof/Data/test 경로> data [--people 60] [--live 10] [--spoof 20] [--labels test_label.json]
# 사람 폴더를 --people 명만 무작위로 고르고, 사람마다 live/spoof를 각각 최대 N장 복사한다.
#   data/real/<사람ID>/*.png , data/spoof/<공격종류>/<사람ID>/*.png  (score_folder.py가 읽는 구조)
# --labels(선택): CelebA-Spoof의 test_label.json이 있으면 공격 종류(사진/포스터/화면 등) 폴더로 나눈다.
import argparse, json, os, random, shutil

ap = argparse.ArgumentParser()
ap.add_argument("src"); ap.add_argument("dst")
ap.add_argument("--people", type=int, default=60); ap.add_argument("--live", type=int, default=10)
ap.add_argument("--spoof", type=int, default=20); ap.add_argument("--labels"); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
rng = random.Random(a.seed)
NAMES = {0: "live", 1: "photo", 2: "poster", 3: "a4", 4: "facemask", 5: "upperbodymask", 6: "regionmask",
         7: "pc", 8: "pad", 9: "phone", 10: "3dmask"}
labels = json.load(open(a.labels, encoding="utf-8")) if a.labels else {}

idx = {}
for k, v in labels.items():
    idx[k.replace("\\", "/").split("test/", 1)[-1]] = v
def atk(rel):
    v = idx.get(rel.replace("\\", "/"))
    return NAMES.get(int(v[40]), "attack") if v and len(v) > 40 else "attack"

people = sorted(d for d in os.listdir(a.src) if os.path.isdir(os.path.join(a.src, d)))
chosen = rng.sample(people, min(a.people, len(people)))
n_live = n_spoof = 0
for pid in chosen:
    for kind, cap in (("live", a.live), ("spoof", a.spoof)):
        d = os.path.join(a.src, pid, kind)
        if not os.path.isdir(d):
            continue
        files = [f for f in os.listdir(d) if f.lower().endswith(".png")]
        for f in rng.sample(files, min(cap, len(files))):
            if kind == "live":
                out = os.path.join(a.dst, "real", pid)
                n_live += 1
            else:
                out = os.path.join(a.dst, "spoof", atk(f"{pid}/{kind}/{f}"), pid)
                n_spoof += 1
            os.makedirs(out, exist_ok=True)
            shutil.copy2(os.path.join(d, f), os.path.join(out, f))
print(f"사람 {len(chosen)}명, real {n_live}장, spoof {n_spoof}장 -> {a.dst}")
