"""Exact rational toy models around canonicalization for 3D anomaly detection.

Inspired only by the abstract of arXiv:2612.40301 (CRU3D-AD).  This module
does not reproduce the paper's data or measurements; it formalises the
surrounding mechanisms with exact ``fractions.Fraction`` arithmetic.
"""
from fractions import Fraction
from math import comb

F = Fraction


# --- 1. Octahedral rotations and canonical-frame ambiguity -----------------

def octahedral_rotations():
    """All 24 rotation matrices of the cube as tuples of tuples (ints)."""
    mats = []
    import itertools
    for perm in itertools.permutations(range(3)):
        # sign of permutation
        inv = sum(1 for i in range(3) for j in range(i + 1, 3) if perm[i] > perm[j])
        psign = -1 if inv % 2 else 1
        for signs in itertools.product((1, -1), repeat=3):
            if psign * signs[0] * signs[1] * signs[2] != 1:
                continue
            m = [[0] * 3 for _ in range(3)]
            for row, col in enumerate(perm):
                m[row][col] = signs[row]
            mats.append(tuple(tuple(r) for r in m))
    return mats


def distinct_frames(symmetry_order):
    """Distinct canonical frames of a shape with given rotational symmetry.

    The 24 octahedral poses collapse into 24/|G| visually distinct frames;
    a canonicalizer must pick one representative per orbit, so the residual
    ambiguity is exactly |G|-fold.
    """
    if 24 % symmetry_order:
        raise ValueError("symmetry order must divide 24 in this toy")
    return F(24, symmetry_order)


def frame_flip_probability(margin, noise_scale):
    """P(canonical axis flips) when two candidate axes differ by `margin`
    in score and each score carries uniform noise on [-noise_scale, noise_scale].

    Exact: difference of two independent uniforms is triangular on
    [-2s, 2s]; P(flip) = P(diff < -margin).
    """
    m, s = F(margin), F(noise_scale)
    if m >= 2 * s:
        return F(0)
    if m <= -2 * s:
        return F(1)
    # CDF of triangular distribution at -m
    x = -m
    if x < 0:
        return (x + 2 * s) ** 2 / (8 * s * s)
    return 1 - (2 * s - x) ** 2 / (8 * s * s)


# --- 2. Defect perturbation of a canonical frame ---------------------------

def centroid_shift(defect_fraction, defect_offset):
    """Centroid shift when a fraction f of points sits at offset d."""
    return F(defect_fraction) * F(defect_offset)


def axis_tilt_ratio(defect_fraction, defect_leverage, eigengap):
    """First-order PCA axis tilt ~ f * leverage / eigengap (exact ratio).

    A defect can only rotate the frame appreciably when the eigengap is
    small (near-symmetric shape): the same defect is harmless on an
    elongated shape and catastrophic on a near-cube.
    """
    return F(defect_fraction) * F(defect_leverage) / F(eigengap)


def pairing_loss_floor(symmetry_order):
    """Irreducible pairing loss: with |G|-fold frame ambiguity, two views of
    the same shape land in the same canonical frame with prob. 1/|G| if the
    tie-break is arbitrary, so expected frame mismatch is 1 - 1/|G|."""
    return 1 - F(1, symmetry_order)


# --- 3. AUROC with discrete exact score distributions ----------------------

def auroc(normal_scores, anomaly_scores):
    """Exact AUROC = P(A > N) + 1/2 P(A = N) for dicts score->weight."""
    total_n = sum(normal_scores.values())
    total_a = sum(anomaly_scores.values())
    acc = F(0)
    for a, wa in anomaly_scores.items():
        for n, wn in normal_scores.items():
            if a > n:
                acc += wa * wn
            elif a == n:
                acc += wa * wn * F(1, 2)
    return acc / (total_n * total_a)


def binomial_pmf(n, p):
    p = F(p)
    return {k: F(comb(n, k)) * p ** k * (1 - p) ** (n - k) for k in range(n + 1)}


def auroc_binomial(n, p_normal, p_anomaly):
    """AUROC when the score is a count of k defect-like votes out of n."""
    return auroc(binomial_pmf(n, p_normal), binomial_pmf(n, p_anomaly))


# --- 4. Test-time augmentation: averaging correlated subsamples ------------

def tta_variance_factor(k, rho):
    """Var(mean of k scores with pairwise correlation rho) / Var(single)."""
    return (1 + (k - 1) * F(rho)) / k


def tta_effective_samples(k, rho):
    return F(k) / (1 + (k - 1) * F(rho))


def implied_rho_from_gain(k, var_factor):
    """Invert tta_variance_factor: rho = (k*f - 1)/(k - 1)."""
    return (k * F(var_factor) - 1) / (k - 1)


# --- 5. Point-level to object-level: max pooling ---------------------------

def object_false_positive(per_point_fp, n_points):
    """P(at least one of N normal points exceeds threshold) = 1-(1-p)^N."""
    return 1 - (1 - F(per_point_fp)) ** n_points


def object_true_positive(per_defect_point_tp, defect_points):
    return 1 - (1 - F(per_defect_point_tp)) ** defect_points


def required_per_point_fp(object_fp_budget, n_points):
    """Exact per-point budget is irrational in general; return the rational
    Bonferroni bound budget/N, which is sufficient and nearly tight."""
    return F(object_fp_budget) / n_points


# --- 6. Unified pooling across categories ----------------------------------

def pooled_samples(categories, per_category):
    return categories * per_category


def variance_ratio_unified(categories, shared_fraction):
    """Var of a shared scorer trained on pooled data vs per-category.

    Fraction `shared_fraction` of the signal is category-independent and
    benefits from pooling C categories; the rest does not.
    Var ratio = shared/C + (1-shared).
    """
    s = F(shared_fraction)
    return s / categories + (1 - s)


def negative_transfer_threshold(categories):
    """Pooling helps iff shared_fraction > 0; but if pooled bias b (in units
    of per-category std) is added, pooling wins iff b^2 < 1 - var_ratio.
    Returns max tolerable squared bias at full sharing."""
    return 1 - F(1, categories)


# --- 7. Synthetic defect size mismatch -------------------------------------

def detection_by_defect_size(train_size, test_size, sharpness=1):
    """Toy: detection prob = min(train,test)/max(train,test) ** sharpness.

    Training on defects much larger than test defects (or vice versa)
    degrades detection multiplicatively in the size ratio.
    """
    r = F(min(train_size, test_size), max(train_size, test_size))
    return r ** sharpness


def size_census(train_sizes, test_sizes, threshold=F(1, 2)):
    """Count (train, test) cells with detection >= threshold."""
    good = sum(1 for a in train_sizes for b in test_sizes
               if detection_by_defect_size(a, b) >= threshold)
    return good, len(train_sizes) * len(test_sizes)


# --- 8. Rotation robustness budget -----------------------------------------

def rotation_std_budget(reported_std_points, auroc_points):
    """Relative rotation-induced std as a fraction of headroom above chance."""
    return F(reported_std_points) / (F(auroc_points) - 50)


def seeds_to_halve_std(current_std, target_std):
    """Averaging m independent rotation seeds scales std by 1/sqrt(m);
    exact m needed (ceiling of squared ratio)."""
    r = F(current_std) / F(target_std)
    m = r * r
    return -(-m.numerator // m.denominator)


# --- 9. Canonicalization vs augmentation census ----------------------------

def census_frame_defect(defect_fractions, eigengaps, leverage=1, tilt_limit=F(1, 4)):
    """Grid census: cells where defect-induced tilt stays below limit."""
    ok = total = 0
    for f in defect_fractions:
        for g in eigengaps:
            total += 1
            if axis_tilt_ratio(f, leverage, g) < tilt_limit:
                ok += 1
    return ok, total


def augmentation_cost(rotations, base_cost=1):
    """Brute-force rotation augmentation multiplies inference cost; a
    canonicalizer pays once.  Returns exact cost ratio."""
    return F(rotations * base_cost, base_cost)
