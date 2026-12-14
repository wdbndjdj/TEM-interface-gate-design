# What transfers when the quadratic TEM score is frozen?

**Model names.** The legacy label B in this note denotes the alternative fit F at 60 m in the manuscript, not the 30 m model B of the four-model sweep.


## Main result

A feasible pair of direct forward responses is enough to refute performance
transfer. Take background B with resistivities (12.95, 82.83, 19.82, 7.26)
ohm m and interfaces at (5, 25, 60) m. Set both differential timing and
gain errors to zero. With fractional conductivity changes
(-0.03, -0.03, +0.03, +0.03) under the null, the fixed test has false-alarm
probability 0.0535013. With the opposite changes and a 2 m rise, its power
is 0.7760455, giving a miss probability of 0.2239545. The threshold would
have to be at least 1.677955 for the first case and at most 1.562090 for
the second. These intervals do not intersect. Even the conservative analytical
cutoffs leave a gap of 0.115857. For the identical conductivity changes
in A, false alarm is 0.0107342 and power is 0.9730581. See the rows named
`two_blocks_3pct` in `physics_witnesses.csv`.

A simpler change in B affects only layer three. Increasing its conductivity
by 10% without a rise gives false-alarm probability 0.1941773. Decreasing
it by 10% with a rise gives power 0.7740597. Both examples have perfect
relative timing and gain. The full-box examples below allow instrument drift.

## Selected adverse points

Every row uses separate feasible nuisance points for the two hypotheses.
Each false-alarm value is a lower bound on worst-case false alarm. Each
power value is an upper bound on worst-case power. Searching only a finite
set cannot establish validity over a continuous box.

| True baseline and acquisition | Baseline RMS (%) | False alarm | Power | Miss |
| --- | ---: | ---: | ---: | ---: |
| A, point gates | 1.732 | 0.0499994 | 0.8029172 | 0.1970828 |
| A, unrounded fit | 1.730 | 0.0497486 | 0.8023046 | 0.1976954 |
| A, 10% fixed aperture | 1.801 | 0.0534443 | 0.7999901 | 0.2000099 |
| A, 20% scaled aperture | 2.428 | 0.0650882 | 0.7784529 | 0.2215471 |
| A, 20% fixed aperture | 2.428 | 0.0653615 | 0.7779081 | 0.2220919 |
| 10% fixed aperture, baseline fitted | 1.734 | 0.0501770 | 0.7968003 | 0.2031997 |
| 20% fixed aperture, baseline fitted | 1.749 | 0.0517285 | 0.7718418 | 0.2281582 |
| A, common delay +0.05 us | 1.860 | 0.0509084 | 0.7978580 | 0.2021420 |
| A, common delay +4 us | 31.975 | 0.2482550 | 0.3999857 | 0.6000143 |
| Same depths as A, free common delay fit | 1.453 | 0.1520516 | 0.6650887 | 0.3349113 |
| B, point gates | 2.478 | 0.6744195 | 0.0246735 | 0.9753265 |
| C, point gates, deepest interface 65 m | 2.074 | 0.9978536 | 0.0014960 | 0.9985040 |

The A and unrounded-A examples are consistent with the intended operating
point. An additional threshold increment of 0.005 also passes the sampled
2.5%-aperture and both common 0.01 us shift examples. At 5% scaled width
it already permits a false-alarm probability of 0.0503042. For 10% and
20% apertures and either sign of a 0.05 us common shift the adverse
points exclude every single threshold for this score. These comparisons
are discrete stress tests. They give no uniform tolerance interval.

## Physical and statistical conventions

* The baseline RMS is 100 times the RMS of predicted amplitude divided by
  the gatewise median of the 775 available values minus one, over gates
  1 through 20. It measures similarity to the recorded curve. It neither
  ranks geological plausibility nor supplies a statistical confidence set.
  The +4 us origin change interprets times relative to the end of the
  final ramp, instead of its start. Its poor absolute fit makes it an
  illustrative convention check only.
* Both epochs share each scenario's actual background, source waveform,
  phase and aperture convention. The reference is the direct response
  for that same scenario with no changes. Taking a differential log
  removes a common amplitude bias. A changed sensitivity to a perturbation
  can remain. All examples hold the 20-gate whitening, the origin, the
  four projection rows, the quadratic matrix and the primary threshold
  1.64486362695148 fixed. The same independent unit Gaussian noise law
  applies to each whitened mean. All probabilities are model calculations.
* The deepest boundary moves up by 2 m under the alternative. Boundaries
  in the table are initial depths. The independent relative conductivity
  changes are in [-0.1, 0.1]. Each resistivity is divided by one plus its
  conductivity change. The second epoch alone has additional timing
  offset in [-0.1, 0.1] us and log gain log(1+g), |g| <= 0.005.
* Widths denote a synthetic rectangular aperture averaged in amplitude
  before taking logs. The scaled option follows `forward.py` and sets
  full width to the stated fraction of the shifted centre. Fixed width
  uses the same fraction of the tabulated time in both epochs. A 20%
  aperture overlaps some adjacent early gates, whereas 10% avoids overlap.
  The assumed noise law is held fixed to isolate mean effects. Actual
  apertures and any induced noise correlations would require calibration.
* The `width_*_fit` cases estimate four resistivities from the absolute
  median by log least squares at (4, 20, 60) m. Other fitted backgrounds
  are read from `results/fit/models.csv`. B follows the approximate values
  used by `study.py`. These operations select hypothetical truths. The
  quadratic rule remains unchanged throughout. Results for a newly
  optimized detector are a different experiment.

## Probability evaluation and checks

A tensor interpolant supplies starting points for search over the six
nuisance coordinates. Each reported probability uses a direct call to the
Green function and waveform convolution at a feasible point. The search
uses the published pair, the origin and separated grid seeds, followed by
constrained optimization and direct refinement. Its global optimality is
immaterial for a counterexample.

For projected mean (r,w), symmetric A and independent standard normal
G in three dimensions, the rejection probability at threshold h is

    E Phi(r - (w+G)' A (w+G) + tr(A) - h).

The fourth, independent scalar Gaussian noise has been integrated out.
The primary calculation uses 16 Gauss-Hermite nodes per axis, with a
second calculation at 8. The largest absolute difference over all 202
points was 1.56e-15. Refining the numerical forward calculation with the
Werthmueller filter, doubled log-time sampling, higher spatial orders and
16 waveform nodes changed any rejection probability by at most 6.51e-7.
These are numerical sensitivity checks.

An analytical check requires no quadrature over G. Write m = r - w'Aw,
a = -2Aw, s = sqrt(1 + a'a), Q = tr(A) - G'AG and z = (m-h)/s. Expand
Phi(m-h+a'G+Q) to first order in Q. The constant term averages to Phi(z).
Applying Gaussian integration by parts twice to the linear term gives

    p = Phi(z) - (a'Aa / s^3) (z^2 - 1) phi(z) + R,
    |R| <= phi(1) ||A||_F^2 < 2.099e-7.

Indeed E[(G_i G_j - I_ij) f(a'G)] = a_i a_j E[f''(a'G)] for the smooth
Gaussian density used here. The remainder follows from E[Q^2] = 2||A||_F^2
and sup |Phi''| = phi(1). The two probability columns `p_lower` and
`p_upper` use this bound. For a uniform bound over h, set

    e = 0.242 ||A||_F^2 + 0.4 |a'Aa| / s^3.

Since sup |phi''| < 0.4, the threshold achieving rejection probability q
lies between m - s Phi^{-1}(q+e) and m - s Phi^{-1}(q-e). At q = 0.05
for the null point and q = 0.80 for the alternative point, a positive
`conservative_gap` means that the lower endpoint for the null exceeds the
upper endpoint for the alternative. No threshold on this score then
meets both targets. The analytical bounds condition on the numerical
means. They do not enclose forward or floating-point error.

## Reproduction and data files

Use Python with NumPy, SciPy and libdlf. First generate the fit table
with `fit_falster.py` if needed. Run both scripts from the directory
holding the scripts. They find the adjacent code and quadratic
directories automatically.

    python physics_stress.py
    python verify_physics.py

Both commands accept `--output PATH`. The default output directory in the archive is results/physics_stress.

* `physics_stress.csv` holds the 23 baseline definitions, adverse pairs of
  rejection probabilities and threshold checks. The `guard005` columns
  evaluate the very same physical points with a threshold increment of
  0.005. No new optimization is used for these columns.
* `physics_witnesses.csv` provides 202 explicit parameter points. The
  columns `c1` through `c4` and `relative_gain` are fractions. Blank false
  alarm or power fields identify the inapplicable hypothesis. The rows
  `published_pair` use the same inputs as the stored polynomial witness
  under the given physical scenario. The `zero` rows set all six nuisance
  coordinates to zero. The `adverse` rows generated the summary table.
* `verify_physics.py` replays every parameter point through
  `decision.predict` and checks the projected means. The largest absolute
  difference was 1.27e-10. For 18 selected rows, it generates one million
  independent 20-dimensional normal vectors and uses `statistic.reject`
  directly. The maximum standardized difference from quadrature was
  3.19. The simulation reuses random vectors across scenarios, so errors
  between rows are correlated. `physics_mc.csv` records the counts.
