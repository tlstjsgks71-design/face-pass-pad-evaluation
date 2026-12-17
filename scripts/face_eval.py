"""Face Pass 평가 지표: PAD(APCER/BPCER/ACER/EER)와 1:N 개방집합(FNIR/FPIR).
- PAD: score는 'real일수록 큰' 값. score >= thr 이면 LIVE.
  APCER = 공격 샘플을 LIVE로 통과시킨 비율(공격 종류별 계산 후 최댓값 보고), BPCER = 정상 샘플을 SPOOF로 거절한 비율 (ISO/IEC 30107-3).
- 1:N: 서버 판정 규칙(top1 >= thr 이고 top1 - top2 >= margin)과 동일하게 MATCH를 정의.
  FNIR = 등록자 probe 중 '올바른 티켓으로 MATCH'가 아닌 비율, FPIR = 미등록자 probe 중 MATCH가 나온 비율.
  (등록자 probe가 다른 티켓으로 MATCH되면 FNIR 오류이자 별도 '오인식(misid)'으로도 보고)
- 표본 분할은 사람 단위여야 한다: split_by_person().
"""
from __future__ import annotations
import numpy as np

# ---------- PAD ----------
def pad_rates(scores, is_attack, thr, attack_types=None):
    s, a = np.asarray(scores, float), np.asarray(is_attack, bool)
    live = s >= thr
    bpcer = float(np.mean(~live[~a])) if (~a).any() else float("nan")
    per = {}
    types = np.asarray(attack_types) if attack_types is not None else np.where(a, "attack", "")
    for t in sorted(set(types[a])):
        m = a & (types == t)
        per[str(t)] = float(np.mean(live[m]))
    apcer = max(per.values()) if per else float("nan")
    return {"thr": float(thr), "APCER": apcer, "APCER_by_type": per, "BPCER": bpcer,
            "ACER": (apcer + bpcer) / 2, "n_bona": int((~a).sum()), "n_attack": int(a.sum())}

def pad_sweep(scores, is_attack, attack_types=None, n=501):
    s = np.asarray(scores, float)
    return [pad_rates(s, is_attack, t, attack_types) for t in np.linspace(s.min(), s.max(), n)]

def pad_eer(scores, is_attack, attack_types=None):
    sw = pad_sweep(scores, is_attack, attack_types)
    i = int(np.nanargmin([abs(r["APCER"] - r["BPCER"]) for r in sw]))
    return {"EER": (sw[i]["APCER"] + sw[i]["BPCER"]) / 2, "thr": sw[i]["thr"]}

def pad_thr_for_apcer(scores, is_attack, target=0.01, attack_types=None):
    """APCER <= target 을 만족하는 가장 낮은 임계값(BPCER 최소화)과 그때 BPCER."""
    ok = [r for r in pad_sweep(scores, is_attack, attack_types) if r["APCER"] <= target]
    return min(ok, key=lambda r: r["thr"]) if ok else None

# ---------- 1:N ----------
def decide(sim, thr, margin):
    """sim: (P, G) 유사도(probe x gallery 티켓). 반환 (match_idx 또는 -1, top1, top2)."""
    sim = np.asarray(sim, float)
    order = np.argsort(-sim, axis=1)
    top1 = sim[np.arange(len(sim)), order[:, 0]]
    top2 = sim[np.arange(len(sim)), order[:, 1]] if sim.shape[1] > 1 else np.full(len(sim), -np.inf)
    ok = (top1 >= thr) & ((top1 - top2) >= margin)
    return np.where(ok, order[:, 0], -1), top1, top2

def open_set_rates(sim, true_idx, thr, margin):
    """true_idx[i] = probe i의 정답 gallery 인덱스, 미등록자는 -1."""
    t = np.asarray(true_idx)
    m, _, _ = decide(sim, thr, margin)
    mated, non = t >= 0, t < 0
    fnir = float(np.mean(m[mated] != t[mated])) if mated.any() else float("nan")
    misid = float(np.mean((m[mated] >= 0) & (m[mated] != t[mated]))) if mated.any() else float("nan")
    fpir = float(np.mean(m[non] >= 0)) if non.any() else float("nan")
    return {"thr": float(thr), "margin": float(margin), "FNIR": fnir, "FPIR": fpir, "misid_rate": misid,
            "n_mated": int(mated.sum()), "n_nonmated": int(non.sum())}

def search_threshold(sim, true_idx, target_fpir=1e-3, margin=0.0, grid=None):
    grid = np.linspace(0, 1, 1001) if grid is None else grid
    ok = [r for r in (open_set_rates(sim, true_idx, t, margin) for t in grid) if r["FPIR"] <= target_fpir]
    return min(ok, key=lambda r: r["FNIR"]) if ok else None

def recall_at_k(exact_topk, ann_topk):
    """HNSW 후보가 정확 검색 Top-K를 얼마나 포함하는가. 각 인자: (P, K) 인덱스 배열."""
    e, a = np.asarray(exact_topk), np.asarray(ann_topk)
    return float(np.mean([len(set(x) & set(y)) / len(x) for x, y in zip(e, a)]))

# ---------- 신뢰구간·분할 ----------
def bootstrap_ci(values_by_person: dict, stat, n=1000, seed=0):
    """사람 단위 부트스트랩. values_by_person: {person: 해당 사람의 샘플 배열}. stat(concat배열)->float."""
    rng = np.random.default_rng(seed); keys = list(values_by_person)
    out = [stat(np.concatenate([values_by_person[k] for k in rng.choice(keys, len(keys))])) for _ in range(n)]
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))

def split_by_person(person_ids, tune_ratio=0.5, seed=0):
    """같은 사람의 프레임이 임계값 조정용/최종 평가용에 섞이지 않게 분할. (tune_mask, final_mask)"""
    ids = np.asarray(person_ids); u = np.unique(ids)
    rng = np.random.default_rng(seed); rng.shuffle(u)
    tune = set(u[: int(round(len(u) * tune_ratio))])
    m = np.array([i in tune for i in ids]); return m, ~m

def rule_of_three(n_errors_zero_trials):
    """오류 0건일 때 95% 상한 ≈ 3/n. 표본 수 한계를 보고서에 함께 적기 위한 값."""
    return 3.0 / n_errors_zero_trials
