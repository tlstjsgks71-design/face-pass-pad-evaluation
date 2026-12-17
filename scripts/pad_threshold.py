# 사용: python pad_threshold.py scores.csv [--apcer 0.05] [--seed 0]
# 사람 단위로 조정용/최종평가용을 나누고, 조정용에서만 임계값을 고른 뒤 최종평가용에서 성능을 확인한다.
import argparse, csv
import numpy as np
from face_eval import pad_rates, pad_eer, pad_thr_for_apcer, split_by_person

ap = argparse.ArgumentParser()
ap.add_argument("csv"); ap.add_argument("--apcer", type=float, default=0.05); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
R = list(csv.DictReader(open(a.csv, encoding="utf-8-sig")))
lab = np.array([r["label"] for r in R]); det = np.array([r["detected"] == "1" for r in R])
person = np.array([r["person"] for r in R]); atk = np.array([r["attack_type"] for r in R])
print(f"전체 {len(R)}장 (real {np.sum(lab=='real')}, spoof {np.sum(lab=='spoof')}), 사람 {len(set(person))}명")
for L in ("real", "spoof"):
    m = lab == L
    print(f"  {L} 얼굴 검출 성공률: {det[m].mean():.3f} ({det[m].sum()}/{m.sum()})  <- 실패분은 FACE_NOT_DETECTED로 PAD 전에 거절")
ok = det
score = np.array([float(r["real_prob"]) if r["detected"] == "1" else np.nan for r in R])
tune, final = split_by_person(person, 0.5, a.seed)
T, F = ok & tune, ok & final
is_atk = lab == "spoof"
print(f"조정용 {T.sum()}장 / 최종평가용 {F.sum()}장 (사람 단위 분할, 검출 성공분만)")
if not (is_atk[T].any() and (~is_atk[T]).any()):
    raise SystemExit("조정용에 real/spoof가 모두 있어야 합니다.")
e = pad_eer(score[T], is_atk[T], atk[T])
print(f"[조정용] EER={e['EER']:.3f} (thr {e['thr']:.3f})")
for tgt in (a.apcer, 0.01):
    r = pad_thr_for_apcer(score[T], is_atk[T], tgt, atk[T])
    if r is None:
        print(f"[조정용] APCER<={tgt} 만족하는 임계값 없음"); continue
    f = pad_rates(score[F], is_atk[F], r["thr"], atk[F])
    print(f"APCER<={tgt}: thr={r['thr']:.3f} | 조정용 BPCER={r['BPCER']:.3f} | 최종 APCER={f['APCER']:.3f} BPCER={f['BPCER']:.3f} "
          f"(최종 n_bona={f['n_bona']}, n_attack={f['n_attack']})")
    print("  공격종류별 최종 APCER:", {k: round(v, 3) for k, v in f["APCER_by_type"].items()})
print("주의: 숫자는 이 데이터셋의 카메라·조명 조건에서의 값이다. 게이트 카메라로 찍은 우리 데이터로 다시 확인하기 전에는 '잠정'이다.")
