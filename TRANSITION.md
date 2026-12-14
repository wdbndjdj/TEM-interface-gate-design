# Translating a diffuse deep contact

## What the calculation tests

The two hypotheses have the same prescribed transition shape and full width.
The null center is 60 m deep. The alternative moves the whole band up by
1 or 2 m. The upper two boundaries stay at 4 and 20 m. The nominal endmember
resistivities are 10.23, 176.45, 21.62 and 6.91 ohm m. This is a sensitivity
experiment around the four-layer model. The profiles have no new field fit.

For each shift and gain constraint, the two states use the exact conductivity
perturbations, delays and log gains in the matching row of **main.csv**.
Each endmember conductivity is $(1+c_i)/\rho_i$. The allowed relative changes
are ±10%, and the timing range is ±0.1 microsecond. No nuisance parameter
is reoptimized. The band cells introduce no independent changes.

Let $a$ and $b$ be the perturbed third and fourth conductivities in a given
state. Let $t$ be fractional depth in the band, from zero at its top to one
at its base. For a band of width $w$, the primary ramp is
$\sigma(t)=(1-t)a+tb$. Its horizontal sheet conductance is $w(a+b)/2$,
exactly equal to that of the centered sharp step. Equal midpoint cells also
preserve this integral exactly. A second ramp uses $\sigma(t)=a^{1-t}b^t$.
This choice varies conductivity by a constant factor per unit depth and
changes the integral to $w(b-a)/\log(b/a)$ for unequal endmembers.
The two ramps therefore probe different physical assumptions.

The geometry is a 5 m square transmitter and a 4 m square receiver with
14.5 m center separation. The full 43-segment waveform and the first 20 gate
centers (9.254 to 747.7 microseconds) are retained. Each gate has independent
Gaussian log-difference error with standard deviation $s_i$ equal to
$\sqrt{2}$ times its median uncertainty. For the two positive modeled
responses $f_{0i},f_{1i}$ and log gains $b_0,b_1$, compute

$$
d^2=\sum_{i=1}^{20}\left[
\frac{\log(f_{1i}/f_{0i})+b_1-b_0}{s_i}\right]^2,\qquad
U=\Phi\big(d-\Phi^{-1}(0.95)\big).
$$

The simple-pair Neyman–Pearson test reaches power $U$ at size 0.05.
Every test controlling size across all null states also controls it at
this null. Its worst-case power is at most its power at this alternative,
which is bounded above by $U$. This argument covers nonlinear tests and
requires only a feasible pair. An upper bound above 0.8 leaves the 80%
target unresolved. The calculation supplies no attainability result.

## Results

The primary gain half-range is 0.005. Each table entry is a power bound
for the transferred pair, rounded to six decimals. The two rightmost
columns fix gain exactly while retaining the other nuisance parameters.

| Conductivity profile | Width (m) | 1 m, ±0.5% | 2 m, ±0.5% | 1 m, fixed | 2 m, fixed |
|---|---:|---:|---:|---:|---:|
| Sharp | 0 | 0.217304 | 0.802921 | 0.293727 | 0.858547 |
| Linear | 5 | 0.214074 | 0.793995 | 0.288720 | 0.850086 |
| Linear | 10 | 0.204844 | 0.766375 | 0.274407 | 0.823257 |
| Linear | 20 | 0.174412 | 0.645883 | 0.227594 | 0.697565 |
| Log-linear | 5 | 0.217707 | 0.804790 | 0.294652 | 0.860012 |
| Log-linear | 10 | 0.212409 | 0.790773 | 0.286853 | 0.846469 |
| Log-linear | 20 | 0.187411 | 0.709192 | 0.249856 | 0.764564 |

At ±0.5% gain, either 10 or 20 m ramp excludes 80% worst-case power for
a 2 m rise. The 5 m result depends on interpolation. The linear ramp
excludes 80%, while the log-linear pair leaves that target unresolved.
For a 20 m band, even the fixed-gain pairs exclude 80% for either profile.
Their feasibility at zero gain error also bounds all larger gain intervals
containing zero. For a 1 m rise, the largest bound among the 35 evaluated
cases is 0.294652.

For a 2 m rise the 20 m linear ramp increases the nominal distance from
6.462 to 6.543, while the ±0.5% witness distance falls from 2.497 to 2.019.
The reduced bound therefore coexists with a slightly larger nominal signal.
The comparison concerns these specified ramps and transferred witnesses.
It does not establish monotonicity of optimal power with width.

## Numerical checks

- Recomputing each sharp reference reproduces all ten distances in
  **main.csv** to within $3\times10^{-13}$ in this run.
- Across all 60 diffuse cases, maximum absolute changes in $U$ on halving
  cell width from 1 to 0.5, 0.25 and 0.125 m were 0.00065880, 0.00016462
  and 0.00004115, respectively (rounded upward). At ±0.5%, the last change
  was at most 0.00003821. The figures show empirical convergence of the
  layered approximations. There is no certified continuum error bound.
- The wavenumber cutoff is unchanged because the top-layer correction
  carries the attenuation factor $\exp(-2u_1h_1)$ with $h_1=4$ m.
  The local subclass checks this top thickness and requires positive
  interior cells. The original forward module is unchanged.
- For the 12 diffuse cases at ±0.5%, increasing the wavenumber quadrature
  from 16 to 28, angular samples from 128 to 384, footprint quadrature
  from 4 to 7, log-grid density by a factor of two and waveform quadrature
  from 10 to 16 changed the upper bounds by at most $8.23\times10^{-8}$.
- A standard-library reconstruction of all 70 bounds from 1,400 exported
  gate pairs and the raw uncertainty file agreed within $1.3\times10^{-13}$.
- The independent wire-integral and fixed-Talbot solver checked the two
  5 m ramps and the log-linear 10 m ramp for a 2 m displacement and
  ±0.5% gain. On matched cells, the largest difference in the power bound
  was $8.71\times10^{-8}$. Maximum relative response differences were below
  $2.28\times10^{-7}$. Both solvers put the three bounds on the same sides
  of the 80% target.

## Reproduction

From the archive root run python -B code/transition.py after code/study.py.
Then run python -B code/transition_wire.py for the independent wire and
Talbot calculation, followed by python -B code/audit_transition.py for
the checks of the gate calculations. All outputs are under results/.

- **transition.csv** gives the finest standard-grid results, the nominal
  comparison, the sharp reference and the indicator for $U<0.8$. A gain of
  0.005 is a half-range of 0.5%. All shifts, widths and cell sizes are metres.
- **transition_gates.csv** stores each raw response in T/(A s), the two log
  gains, the standard deviation of the log difference and its whitened value.
  Use shift and gain to retrieve the remaining parameters from **main.csv**.
- **transition_refinement.csv** compares each grid with the preceding one
  for the same shift, gain, interpolation and width. The refined-engine row
  uses the final standard cell mesh as its reference.
- **transition_wire.csv** compares independent solvers on identical cell
  meshes near the 80% target. Its 5 m profiles use 0.25 m cells and its
  10 m profile uses 0.5 m cells.
