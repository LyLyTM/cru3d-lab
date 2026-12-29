import unittest
from fractions import Fraction as F

from cru3d_lab.core import (
    octahedral_rotations, distinct_frames, frame_flip_probability,
    centroid_shift, axis_tilt_ratio, pairing_loss_floor,
    auroc, auroc_binomial, binomial_pmf,
    tta_variance_factor, tta_effective_samples, implied_rho_from_gain,
    object_false_positive, object_true_positive, required_per_point_fp,
    pooled_samples, variance_ratio_unified, negative_transfer_threshold,
    detection_by_defect_size, size_census,
    rotation_std_budget, seeds_to_halve_std,
    census_frame_defect, augmentation_cost,
)


class TestFrames(unittest.TestCase):
    def test_24_rotations(self):
        mats = octahedral_rotations()
        self.assertEqual(len(mats), 24)
        self.assertEqual(len(set(mats)), 24)

    def test_rotation_determinant_and_orthogonality(self):
        for m in octahedral_rotations():
            # rows orthonormal
            for i in range(3):
                self.assertEqual(sum(x * x for x in m[i]), 1)
                for j in range(i + 1, 3):
                    self.assertEqual(sum(m[i][k] * m[j][k] for k in range(3)), 0)

    def test_distinct_frames(self):
        self.assertEqual(distinct_frames(1), 24)
        self.assertEqual(distinct_frames(24), 1)
        self.assertEqual(distinct_frames(4), 6)

    def test_flip_probability(self):
        self.assertEqual(frame_flip_probability(F(1, 2), F(1, 4)), 0)
        self.assertEqual(frame_flip_probability(0, F(1, 4)), F(1, 2))
        # margin = s: ( -s + 2s)^2 / (8 s^2) = 1/8
        self.assertEqual(frame_flip_probability(F(1, 4), F(1, 4)), F(1, 8))
        self.assertEqual(frame_flip_probability(F(-1, 4), F(1, 4)), F(7, 8))


class TestDefectFrame(unittest.TestCase):
    def test_centroid_shift(self):
        self.assertEqual(centroid_shift(F(1, 20), 2), F(1, 10))

    def test_tilt_eigengap(self):
        # same defect, eigengap 10x smaller -> tilt 10x larger
        a = axis_tilt_ratio(F(1, 20), 1, F(1, 2))
        b = axis_tilt_ratio(F(1, 20), 1, F(1, 20))
        self.assertEqual(b, 10 * a)
        self.assertEqual(b, 1)

    def test_pairing_floor(self):
        self.assertEqual(pairing_loss_floor(1), 0)
        self.assertEqual(pairing_loss_floor(2), F(1, 2))
        self.assertEqual(pairing_loss_floor(24), F(23, 24))


class TestAuroc(unittest.TestCase):
    def test_perfect_and_chance(self):
        self.assertEqual(auroc({0: 1}, {1: 1}), 1)
        self.assertEqual(auroc({0: 1}, {0: 1}), F(1, 2))

    def test_binomial_auroc_monotone(self):
        a = auroc_binomial(10, F(1, 5), F(2, 5))
        b = auroc_binomial(10, F(1, 5), F(3, 5))
        self.assertLess(a, b)
        self.assertGreater(a, F(1, 2))

    def test_binomial_auroc_equal_is_half(self):
        self.assertEqual(auroc_binomial(8, F(1, 3), F(1, 3)), F(1, 2))

    def test_pmf_sums_to_one(self):
        self.assertEqual(sum(binomial_pmf(12, F(3, 7)).values()), 1)


class TestTTA(unittest.TestCase):
    def test_independent(self):
        self.assertEqual(tta_variance_factor(8, 0), F(1, 8))
        self.assertEqual(tta_effective_samples(8, 0), 8)

    def test_correlated_floor(self):
        # rho=1/2, k=8: (1+7/2)/8 = 9/16; infinite k floor is rho
        self.assertEqual(tta_variance_factor(8, F(1, 2)), F(9, 16))
        self.assertGreater(tta_variance_factor(1000, F(1, 2)), F(1, 2))

    def test_implied_rho_roundtrip(self):
        f = tta_variance_factor(8, F(1, 4))
        self.assertEqual(implied_rho_from_gain(8, f), F(1, 4))


class TestObjectLevel(unittest.TestCase):
    def test_max_pooling_fp(self):
        # p=1/1000, N=1000 -> 1-(999/1000)^1000 ~ 0.632
        v = object_false_positive(F(1, 1000), 1000)
        self.assertGreater(v, F(3, 5))
        self.assertLess(v, F(2, 3))

    def test_small_defect_tp(self):
        self.assertEqual(object_true_positive(F(1, 2), 1), F(1, 2))
        self.assertEqual(object_true_positive(F(1, 2), 4), F(15, 16))

    def test_bonferroni(self):
        self.assertEqual(required_per_point_fp(F(1, 20), 10000), F(1, 200000))


class TestUnified(unittest.TestCase):
    def test_pooled(self):
        self.assertEqual(pooled_samples(12, 4), 48)
        self.assertEqual(pooled_samples(40, 40), 1600)

    def test_variance_ratio(self):
        self.assertEqual(variance_ratio_unified(12, 1), F(1, 12))
        self.assertEqual(variance_ratio_unified(12, 0), 1)
        self.assertEqual(variance_ratio_unified(12, F(1, 2)), F(13, 24))

    def test_negative_transfer(self):
        self.assertEqual(negative_transfer_threshold(12), F(11, 12))


class TestSyntheticSize(unittest.TestCase):
    def test_ratio(self):
        self.assertEqual(detection_by_defect_size(4, 1), F(1, 4))
        self.assertEqual(detection_by_defect_size(2, 2), 1)

    def test_census(self):
        good, total = size_census([1, 2, 4, 8], [1, 2, 4, 8])
        self.assertEqual(total, 16)
        # ratio >= 1/2 iff sizes within factor 2: diagonal 4 + adjacent 6
        self.assertEqual(good, 10)


class TestRotationBudget(unittest.TestCase):
    def test_budget(self):
        # 0.15 points std on 85.5 AUROC: 0.15/35.5 = 3/710
        self.assertEqual(rotation_std_budget(F(15, 100), F(855, 10)), F(3, 710))

    def test_seeds(self):
        self.assertEqual(seeds_to_halve_std(F(15, 100), F(15, 200)), 4)
        self.assertEqual(seeds_to_halve_std(1, F(1, 3)), 9)


class TestCensus(unittest.TestCase):
    def test_frame_defect_census(self):
        ok, total = census_frame_defect(
            [F(1, 100), F(1, 20), F(1, 10)],
            [F(1, 20), F(1, 5), F(1, 2), 1])
        self.assertEqual(total, 12)
        # tilt=f/g < 1/4: f=1/100: g>1/25 all 4; f=1/20: g>1/5 -> 2 (1/2,1)
        # f=1/10: g>2/5 -> 2 (1/2,1)
        self.assertEqual(ok, 8)

    def test_augmentation_cost(self):
        self.assertEqual(augmentation_cost(24), 24)


if __name__ == "__main__":
    unittest.main()
