"""Benchmark tables for cru3d-lab (exact fractions, stdlib only)."""
from fractions import Fraction as F
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from cru3d_lab.core import *  # noqa


def pct(x):
    return f"{float(x) * 100:.2f}%"


print("== 1. Canonical-frame ambiguity by symmetry order ==")
for g in (1, 2, 3, 4, 6, 8, 12, 24):
    print(f"  |G|={g:2d}  distinct frames={distinct_frames(g)}  "
          f"pairing-loss floor={pairing_loss_floor(g)} ({pct(pairing_loss_floor(g))})")

print("== 2. Axis-flip probability vs margin/noise ==")
for m in (F(0), F(1, 4), F(1, 2), F(3, 4), F(1), F(3, 2), F(2)):
    print(f"  margin={m}s  P(flip)={frame_flip_probability(m, 1)} "
          f"({pct(frame_flip_probability(m, 1))})")

print("== 3. Defect tilt vs eigengap (f=1/20, leverage=1) ==")
for g in (F(1), F(1, 2), F(1, 5), F(1, 10), F(1, 20), F(1, 100)):
    print(f"  eigengap={g}  tilt ratio={axis_tilt_ratio(F(1,20),1,g)}")

print("== 4. Exact AUROC of vote-count scores (n=10, p_normal=1/5) ==")
for pa in (F(1, 5), F(3, 10), F(2, 5), F(1, 2), F(3, 5), F(4, 5)):
    a = auroc_binomial(10, F(1, 5), pa)
    print(f"  p_anomaly={pa}  AUROC={float(a):.4f}")

print("== 5. TTA variance factor, k=8 subsamples ==")
for rho in (F(0), F(1, 8), F(1, 4), F(1, 2), F(3, 4), F(1)):
    print(f"  rho={rho}  var factor={tta_variance_factor(8,rho)} "
          f"effective samples={float(tta_effective_samples(8,rho)):.2f}")

print("== 6. Object-level FP from max pooling ==")
for p, n in ((F(1, 100), 100), (F(1, 1000), 1000), (F(1, 10000), 10000),
             (F(1, 100000), 10000)):
    v = object_false_positive(p, n)
    print(f"  p={p} N={n}  object FP={pct(v)}")

print("== 7. Small-defect object TP (per-point TP=1/2) ==")
for d in (1, 2, 4, 8, 16):
    print(f"  defect points={d:2d}  object TP={object_true_positive(F(1,2),d)} "
          f"({pct(object_true_positive(F(1,2),d))})")

print("== 8. Unified pooling variance ratio ==")
for c in (12, 40):
    for s in (F(1, 4), F(1, 2), F(3, 4), F(1)):
        print(f"  C={c} shared={s}  var ratio={variance_ratio_unified(c,s)} "
              f"({float(variance_ratio_unified(c,s)):.3f})")

print("== 9. Synthetic defect size census ==")
sizes = [1, 2, 4, 8, 16]
good, total = size_census(sizes, sizes)
print(f"  sizes {sizes}: detection>=1/2 in {good}/{total} cells")
for tr in sizes:
    row = " ".join(f"{float(detection_by_defect_size(tr, te)):.2f}" for te in sizes)
    print(f"  train={tr:2d}: {row}")

print("== 10. Frame-defect census + rotation budget ==")
ok, total = census_frame_defect(
    [F(1, 100), F(1, 50), F(1, 20), F(1, 10), F(1, 5)],
    [F(1, 100), F(1, 20), F(1, 10), F(1, 5), F(1, 2), F(1)])
print(f"  tilt<1/4 in {ok}/{total} (defect x eigengap) cells")
print(f"  rotation std 0.15pt on AUROC 85.5 = {rotation_std_budget(F(15,100), F(855,10))} "
      f"of headroom above chance")
print(f"  augmentation over 24 octahedral poses costs x{augmentation_cost(24)} "
      f"vs one canonicalization")
