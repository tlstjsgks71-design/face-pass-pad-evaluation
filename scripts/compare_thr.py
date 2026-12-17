# 사용: python compare_thr.py scores3.csv [scores2.csv ...] [--thr 0.8 0.9] [--exclude mask silicone]
# 종류별로 임계값 두 개(기본 0.8, 0.9)에서 '통과(점수 >= 임계값)'한 비율을 나란히 보여준다.
#  - 프레임 단위: 프레임 하나하나가 통과한 비율
#  - 영상 단위: 영상의 프레임 점수 평균이 통과한 비율 (서버가 프레임을 평균으로 합치는 방식과 같다. 영상 하나 = 시도 한 번)
# 정상(real)은 통과해야 좋고(정상 통과율), 위조는 통과하면 나쁘다(위조 통과율). 얼굴이 검출된 프레임만 센다.
import argparse, csv
from collections import defaultdict
ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="+")
ap.add_argument("--thr", nargs=2, type=float, default=[0.8, 0.9])
ap.add_argument("--exclude", nargs="*", default=["mask", "silicone"])
a = ap.parse_args()
t1, t2 = a.thr
ex = {e.lower() for e in a.exclude}
for fn in a.files:
    fr = defaultdict(list); vd = defaultdict(lambda: defaultdict(list))
    for r in csv.DictReader(open(fn, encoding="utf-8-sig")):
        if r["detected"] not in ("True", "true", "1"): continue
        k = "real(정상)" if r["label"] == "real" else r["attack_type"]
        if k.lower() in ex: continue
        s = float(r["real_prob"]); fr[k].append(s); vd[k][r["person"]].append(s)
    print(f"\n=== {fn}  (제외: {', '.join(sorted(ex)) or '없음'}) ===")
    print(f"{'종류':12s}{'프레임수':>7s} | {'프레임 통과 '+str(t1):>14s} {str(t2):>7s} {'차이':>7s} | {'영상수':>5s} {'영상 통과 '+str(t1):>13s} {str(t2):>7s} {'차이':>7s}")
    order = sorted(fr, key=lambda k: (not k.startswith("real"), k))
    for k in order:
        ss = fr[k]; n = len(ss); a1 = sum(s >= t1 for s in ss) / n; a2 = sum(s >= t2 for s in ss) / n
        av = [sum(x) / len(x) for x in vd[k].values()]; m = len(av)
        v1 = sum(x >= t1 for x in av); v2 = sum(x >= t2 for x in av)
        print(f"{k:12s}{n:7d} | {a1:14.1%} {a2:7.1%} {a2-a1:+7.1%} | {m:5d} {f'{v1}/{m} ({v1/m:.0%})':>13s} {f'{v2}/{m} ({v2/m:.0%})':>7s} {v2-v1:+4d}개")
print("\n읽는 법: real은 높을수록, 위조 종류는 낮을수록 좋다. 영상 수가 적으면(한 자리) 비율보다 '몇 개'를 보라.")
