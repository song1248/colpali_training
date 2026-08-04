"""3개 병렬 평가 JSON 결과를 합쳐 최종 비교표 출력"""
import json
from pathlib import Path

FILES = {
    "output/vidore_colnetra.json": None,
    "output/vidore_colpali.json": None,
    "output/vidore_oursv2.json": None,
}

all_results = {}
for f in FILES:
    p = Path(f)
    if p.exists():
        data = json.loads(p.read_text())
        all_results.update(data)
    else:
        print(f"[MISSING] {f}")

if not all_results:
    print("No results yet."); exit()

ds_names = list(next(iter(all_results.values())).keys())
model_names = list(all_results.keys())

print("\n" + "="*85)
print("  ViDoRe 영어 벤치마크 — 최종 비교 (R@1 / NDCG@5)")
print("="*85)
print(f"  {'Dataset':<18}" + "".join(f"  {m[:22]:<24}" for m in model_names))
print(f"  {'':18}" + "".join(f"  {'R@1':>8}{'NDCG@5':>10}" for _ in model_names))
print("  " + "-"*83)

ndcg_sums = {m: 0.0 for m in model_names}
r1_sums   = {m: 0.0 for m in model_names}
count = 0

for ds in ds_names:
    row = f"  {ds:<18}"
    for mn in model_names:
        if mn in all_results and ds in all_results[mn]:
            m = all_results[mn][ds]
            row += f"  {m['R@1']:>7.4f} {m['NDCG@5']:>9.4f}"
            ndcg_sums[mn] += m["NDCG@5"]
            r1_sums[mn]   += m["R@1"]
        else:
            row += f"  {'N/A':>7} {'N/A':>9}"
    print(row)
    count += 1

n = count
print("  " + "-"*83)
avg_row = f"  {'AVG':<18}"
for mn in model_names:
    avg_row += f"  {r1_sums[mn]/n:>7.4f} {ndcg_sums[mn]/n:>9.4f}"
print(avg_row)

out = Path("output/eval_vidore_results.json")
out.write_text(json.dumps(all_results, ensure_ascii=False, indent=2))
print(f"\n[SAVED] {out}")
