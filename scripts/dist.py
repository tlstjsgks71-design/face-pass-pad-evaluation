# 사용: python dist.py scores3.csv   (sfas 폴더 어디서든 가능)
# 종류별 점수 분포: 기준값 이상 비율 + 영상(사람) 단위 평균. 같은 영상의 프레임은 독립이 아니므로 영상 단위도 같이 본다.
import csv, sys
from collections import defaultdict
rows = [r for r in csv.DictReader(open(sys.argv[1], encoding="utf-8-sig")) if r["detected"] in ("True", "true", "1")]
g = defaultdict(list); v = defaultdict(lambda: defaultdict(list))
for r in rows:
    k = "real" if r["label"] == "real" else r["attack_type"]
    s = float(r["real_prob"]); g[k].append(s); v[k][r["person"]].append(s)
T = (0.5, 0.9, 0.99, 0.999)
print("종류   프레임수 | " + " ".join(f">={t:<5}" for t in T) + "| 중앙값  최소  최대")
for k, ss in g.items():
    ss2 = sorted(ss); n = len(ss)
    print(f"{k:8s}{n:5d} | " + " ".join(f"{sum(s >= t for s in ss)/n:6.1%} " for t in T) + f"| {ss2[n//2]:.4f} {ss2[0]:.4f} {ss2[-1]:.4f}")
print("\n영상 단위(영상 평균 점수 기준, 한 영상 = 한 번의 시도):")
print("종류   영상수 | " + " ".join(f"avg>={t:<5}" for t in T[:3]))
for k, pv in v.items():
    avg = [sum(x)/len(x) for x in pv.values()]; m = len(avg)
    print(f"{k:8s}{m:4d} | " + " ".join(f"{sum(a >= t for a in avg)/m:9.1%}" for t in T[:3]))
