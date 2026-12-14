# Separate extension to unknown projected Gaussian covariance

This extension changes the noise family and threshold. It relies on the deterministic polynomial inequalities already checked in [PROOF.md](PROOF.md). Write P = [uᵀ; V] and Y = P(X−o). Suppose that for every mean the projected noise is Gaussian with mean zero and covariance 0 ≼ K ≼ I₄. K may be singular and may depend on the state and hypothesis. This is a spectral upper bound after the original, fixed scaling. Marginal variance upper bounds alone cannot justify it. In particular a correlation matrix with diagonal entries all one obeys K ≼ I only if it equals I. No constraint outside the four projections enters the proof of the lower bound.

Reject if **Y₁ − Y₂:₄ᵀ A Y₂:₄ > h**, where h = 1.64786362695148. This expression omits tr(A). Equivalently the original T in the paper has cutoff h + tr(A). The false-alarm probability is below **0.04999789** and the guaranteed power exceeds **0.80171444**. For the enlarged family containing the original 20-dimensional identity-covariance experiment, the previous all-test and single-half-space upper bounds still apply by restriction. The old tight minimax bracket is specific to the old model.

## Proof

Let m = r − wᵀAw, ν = 2‖A‖²_F + 4‖Aw‖² and ε = 0.00001. In side i, put

    (t₀,t₁) = (h−ε, 2.49695−h−ε),
    (k₀,k₁) = (1.5,0.6),
    (a₀,a₁) = (1.65,0.86),
    (c₀,c₁) = (0.00080,0.00048),
    (r₀,r₁) = (1,2).

By the original polynomial certificate h−m ≥ t₀+k₀ν on the null and m−h ≥ t₁+k₁ν on the alternative. Set D = diag(0,A), p = (1,−2Aw) and represent projected noise as Bξ with BBᵀ = K and ξ a standard four-dimensional Gaussian. Each side's error event implies

    (−1)ⁱ pᵀBξ + (−1)ⁱ⁺¹ ξᵀBᵀDBξ ≥ tᵢ + kᵢν.

The matrix A has one negative and two positive eigenvalues because det A < 0 and its first diagonal entry is positive. Both A+c₀I and c₁I−A are positive definite by Sylvester's criterion. Hence the adverse quadratic form is bounded by cᵢ‖EᵢBξ‖², with Eᵢ the orthogonal projector onto the positive eigenspace of (−1)ⁱ⁺¹ D, of rank rᵢ.

Write v = ‖Bᵀp‖ and choose the unit vector e along (−1)ⁱBᵀp if v > 0, or any unit vector if v = 0. Take a subspace F of dimension 1+rᵢ containing both e and the range of BᵀEᵢ, adding orthogonal directions as needed. The contraction EᵢB annihilates F⊥, so

    ‖EᵢBξ‖² ≤ ‖Proj_F ξ‖² = Z² + R,

where Z = eᵀξ is standard normal and R is independent chi-square with rᵢ degrees of freedom. Also v ≤ ‖p‖ ≤ √(1+ν). Thus an error requires

    vZ + cᵢ(Z²+R) ≥ tᵢ+kᵢν.

For Z < 0 this requires Z²+R > 800. Its probability is at most γ = 3·2⁻²⁰⁰ by the chi-square moment generating function at 1/4 and 1+rᵢ ≤ 3. For Z ≥ 0 use tᵢ ≤ 2kᵢ to get tᵢ+kᵢν ≥ tᵢ√(1+ν). Dividing by √(1+ν) shows that an error implies Z+cᵢ(Z²+R) ≥ tᵢ. When 0 ≤ Z ≤ aᵢ the square is bounded by aᵢ². When Z > aᵢ the event Z+cᵢ(aᵢ²+R) ≥ tᵢ already holds since aᵢ > tᵢ. Consequently the error probability is bounded by

    γ + E Φ(−tᵢ + cᵢ(aᵢ²+R))
      ≤ γ + Φ(−tᵢ+cᵢ(aᵢ²+rᵢ)) + 0.121 · 2rᵢcᵢ².

The last step uses the same global second-derivative bound as the paper. The numerical claims follow by exact rational checks in [unknown_covariance.py](unknown_covariance.py) alongside [roc_check.py](roc_check.py). Execute python -B unknown_covariance.py in this directory. Both depend only on Python's standard library and the recorded summaries of the original coefficient certificates.

The argument accommodates covariance uncertainty inside a stated envelope. It provides no evidence that the field equipment satisfies that envelope. A covariance model scaled to exceed this cap needs a different calculation.
