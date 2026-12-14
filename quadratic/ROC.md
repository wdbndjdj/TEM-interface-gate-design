# A range of false-alarm levels for the same score

This corollary uses the fixed 2 m Bernstein model with ±0.5% gain and the known white Gaussian noise law in [PROOF.md](PROOF.md). All fitted coefficients, the nuisance sets and all four projections remain unchanged. Let B(α) denote the largest guaranteed power at size at most α, with the supremum over every randomized test. Let H(α) restrict the class to single one-sided affine thresholds. Write z = Φ⁻¹(1−α).

For every α in [0.04,0.09] the same score T, thresholded at z + 0.00001, satisfies

    H(α) ≤ Φ(1.6953336165464 − z)
    Φ(2.49693 − z) ≤ inf_H1 P(T > z + 0.00001) ≤ B(α) < Φ(2.496950315 − z).

The width of the bracket for B(α) is less than 0.00000614 throughout this interval. The tuning of the quadratic score at one operating point does not restrict its witness to that point. Each threshold corresponds to a specified size level. These guarantees do not calibrate selection of a size, displacement or model after seeing the observation.

**Proof.** The original distributional bound uses η = φ(1)/2 < 0.121. The only step depending on α is monotonicity in the quadratic-noise variance ν. Since 1.340 < z < 1.751 and 0 ≤ ν ≤ 0.012,

    1.5 φ(z + 1.5ν) ≥ 1.5 φ(1.751 + 0.018) > 0.12516,
    0.6 φ(2.49693 − z + 0.6ν) ≥ 0.6 φ(2.49695 − 1.340 + 0.0072) > 0.12155.

Both arguments are positive. Thus the null bound decreases and the power bound increases in ν, as in the original proof. Neither the pair distance bound nor the linear margin bound depends on the choice of α. The Gaussian density on the interval between the two all-test arguments is bounded by φ(2.49693−1.751). The mean value theorem yields the stated width. The original bound at α = 0.05 remains sharper.

| Prespecified size | Single half-space upper | Quadratic lower | Any-test upper |
|---:|---:|---:|---:|
| 4% | 0.477929 | 0.772240 | 0.772246 |
| 5% | 0.520130 | 0.802914 | 0.802920 |
| 6% | 0.555891 | 0.826944 | 0.826949 |
| 7% | 0.586886 | 0.846406 | 0.846411 |
| 8% | 0.614192 | 0.862552 | 0.862557 |
| 9% | 0.638547 | 0.876195 | 0.876199 |

Entries are illustrative and rounded to nearest. Use the inequalities above for directed bounds. Run python -B roc_check.py to verify the additional numerical inequalities using rational arithmetic after establishing the [quadratic](certificate.py) and [linear](linear_bounds.py) certificates. The script checks their recorded summary inputs and model digest. It does not rerun the polynomial verification.
