# A date-free Falster mTEM reference curve

**Model names.** The legacy label B in this note denotes the alternative fit F at 60 m in the manuscript, not the 30 m model B of the four-model sweep.


For a field-inspired synthetic benchmark, use **10.23, 176.45, 21.62 and 6.91 Ω m**
from the surface downward, with interfaces at **4, 20 and 60 m**. Pass thicknesses
`[4, 16, 40]` m to `forward.Square.predict`. The last layer is a half-space.
This example reproduces the scale and broad shape of the 20-gate median with
unit gain and zero timing adjustment. The interface depths were chosen after
exploring the same data. The resistivities were fitted to these data and rounded
to two decimals for reproducibility. These choices define a synthetic test
case and provide no independent geological or instrument calibration.

## Inputs and conventions

The [Falster v3 release](https://doi.org/10.6084/m9.figshare.30464183.v3),
[data description](https://doi.org/10.1038/s41597-025-06386-7) and
[column audit](code/field_scale.py) motivate the following choices.

- Only the released Rx1 channel is used. Each table contains 21 gates by 775
  numeric records and 762 header labels. Each gate median uses all 775 records.
  The median vector need not equal any single record. No dates, record ordering,
  seasons or independent sample counts enter the calculations.
- We compare the released positive response with the signed negative
  time derivative of the vertical field per unit transmitter current. The normalized units
  are V/(m² A), equivalent to T/(s A). The CSV suffix `V_m2_A` denotes these
  units. The forward output already includes the area of the single-turn 5 m
  square transmitter and averages the field over the 4 m square receiver at a
  14.5 m offset. No extra current, transmitter moment or receiver area factor
  is applied.
- Times in the two text files are in seconds. The full 43-segment bipolar
  waveform and tabulated gate centres share an assumed time origin at the
  start of the final turn-off. The final current reaches zero at +4 µs. Gates
  1–20 span 9.254–747.7 µs, or 5.254–743.7 µs after zero current. Gate 21 at
  982.2 µs is excluded throughout the fits because its median reported relative
  uncertainty is 22.4%. The files do not independently establish the time origin.
- The air–earth interface calculation approximates buried loops (reported
  depth 0.4 m) by surface loops. Sampling at gate centres omits finite gate
  weights and receiver filtering. Their coefficients are unavailable in the
  release. A free filter could trade against early-time resistivity or timing.

## Results

With prediction P and gate median D, the reported relative RMS is
`100 sqrt(mean((P/D − 1)²))`. The peak is the maximum absolute percentage
residual. Each gate carries equal weight in these summaries.

| Case | Interface depths (m) | Relative RMS (%) | Peak (%) |
|---|---|---:|---:|
| Teaching example, 25 / 100 / 5 Ω m | 5, 60 | 58.881 | 74.125 |
| Same example with best relative-RMS multiplier 2.02371 | 5, 60 | 34.933 | 58.804 |
| Three fitted resistivities | 5, 60 | 10.660 | 21.736 |
| Three resistivities and two thicknesses fitted | 4, 42.86 | 5.728 | 11.423 |
| Four fitted resistivities, case A | 4, 20, 60 | 1.730 | 3.170 |
| **Rounded case A benchmark** | **4, 20, 60** | **1.732** | **3.154** |
| Four fitted resistivities, case B | 5, 25, 60 | 2.479 | 6.001 |
| Four fitted resistivities, case C | 5, 25, 65 | 2.074 | 4.741 |
| Five fitted resistivities | 4, 20, 55, 80 | 1.322 | 3.158 |

The teaching example falls below the smallest recorded response at each of
the 20 gates. Its prediction-to-median ratio ranges from 0.259 to 0.785.
Even its best scalar multiplier leaves considerable curvature error. The
rounded four-layer prediction lies within the observed range at all 20 gates.
Its relative RMS against individual records has 10th, 50th and 90th percentiles
of 2.143%, 3.153% and 4.399%. This comparison includes genuine record variability.
It does not measure instrument precision.

The four-layer choice keeps the number of layers small and preserves a deep
interface at 60 m for comparison with the teaching case. An extra layer
improves the RMS. Alternative four-layer fits with adjustable thicknesses
and second-layer resistivity caps of 100 and 200 Ω m give 1.776% and 1.660%.
Both solutions reach the cap and the 4 m lower thickness bound. These trade-offs
preclude assigning a unique physical interpretation to the fitted layers.

Adding one gain parameter to case A gives a multiplier of 1.0443 and an RMS
of 1.712%. Adding one timing parameter instead gives −0.537 µs and 1.453%,
while the second-layer resistivity changes from 176.45 to 98.94 Ω m. A
positive timing adjustment evaluates a later response. A separate test
interpreting gate times as measured from the end of turn-off (+4 µs) gives
12.102% after fitting four resistivities, with one bound active. These are
conditional sensitivity tests. The fitted shift cannot establish clock drift.

## Reproduction and checks

Run `python -B code/fit_falster.py` from the package root. The output directory is results/fit.
The script loads the existing `code/forward.py`, the four data files
in `data`, and libdlf from the Python environment.
The reference run used Python 3.12.14, NumPy 2.3.5, SciPy 1.16.3 and libdlf 0.3.0.

- The default objective is the sum over gates of squared natural log ratios.
  Bounded least squares uses log resistivities, thicknesses and free gains,
  and linear timing in µs. The script tries the stated initial model and
  the midpoint of the transformed bounds, keeping the lower objective.
  `--starts N` adds deterministic trials for N greater than two. The ranges
  in `Case.ranges` are exploratory numerical choices. No global optimum is claimed.
- `benchmark.csv` compares the teaching case and rounded case A gate by gate.
  `models.csv` lists 16 models, parameter values, active bounds, starting-point
  checks and diagnostics. `fitted_parameters` counts continuous fitted values
  including the four inherited by rounded A. It excludes exploratory choices of
  geometry. `gate_residuals.csv` contains all per-gate residuals. `inputs.csv`
  records SHA-256 checksums.
- The analytic multiplier for the nominal relative-RMS test equals
  `sum(P/D) / sum((P/D)²)`. For squared log ratios the best multiplier is
  `exp(−mean(log(P/D)))`, giving 2.44943 and a relative RMS of 40.110%.
- `rms_ln_over_u` divides each log residual by the corresponding median
  fractional uncertainty before taking the RMS. This diagnostic is 2.87
  for rounded A. Only the weighted variant optimizes this diagnostic.
  The reported uncertainties include a common 0.5% floor. Their gate
  covariance and the sampling uncertainty of a median remain unknown.
  This statistic supports no chi-square or significance interpretation.
- Deleting any 13 records puts a gate median between the averages of order
  statistics (381, 382) and (394, 395), indexed from one. The nearest and
  farthest points of each interval bound the absolute relative error of a
  fixed positive prediction. Combining these bounds gives a conservative
  RMS interval of 1.6546–1.8080% for rounded A and 58.851–58.915% for the
  teaching case. The bounds allow different deletions across gates. No records
  were actually dropped and the models were held fixed.
- `alternating_gates.csv` fits odd or even gates and scores the complement.
  Case A gives withheld RMS values of 2.313% and 1.874%, respectively.
  Gate dependence and exploratory geometry selection limit this to an
  interpolation check within the same curve.
- `max_alt_forward_rel` compares each prediction with a denser quadrature,
  doubled log-time grid density and the alternate `wer_201_2018` Fourier
  filter in the same code. The largest relative change for rounded A is
  3.56 × 10⁻⁷ or less. This tests numerical stability under the adopted
  physics. Receiver electronics were not changed.
