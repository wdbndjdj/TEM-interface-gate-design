# Independent numerical check of the offset TEM calculation

## Scope and result

Two horizontal square wire loops with parallel sides lie on the air–earth interface. The transmitter and receiver side lengths are 5 m and 4 m. Their centres are 14.5 m apart along a side direction. Both loop normals point upward. The output is the receiver-area average of $-dB_z/dt$ per ampere in T/(A s). The calculation assumes isotropic, horizontally stratified conductors, vacuum permeability throughout, and negligible displacement current.

The comparison uses the first 20 gate centres (9.254 to 747.7 μs) and the 43 segments of `Waveform.txt`. Time zero is the start of the final 4 μs turn-off. No gate-width averaging, gain correction or timing offset is applied in the tables.

| Model | Resistivities (Ω m) | Baseline thicknesses (m) | Shifted thicknesses (m) |
|---|---|---|---|
| Three layers | 25, 100, 5 | 5, 55 | 5, 54.5 |
| Four layers | 10.23, 176.45, 21.62, 6.91 | 4, 16, 40 | 4, 16, 39 |

The final layer is a half-space. The upper contact of that layer rises from 60 m depth to 59.5 m or 59 m, respectively. All resistivities remain fixed.

| Maximum absolute relative discrepancy over 20 gates | Baseline | Shifted | Shifted minus baseline |
|---|---:|---:|---:|
| Three layers, production n = 10 | 3.7823e-7 | 3.7807e-7 | 1.4358e-6 |
| Four layers, production n = 10 | 2.7080e-7 | 2.7079e-7 | 6.4662e-6 |
| Three layers, production n = 16 | 1.0444e-8 | 1.0345e-8 | 3.1046e-7 |
| Four layers, production n = 16 | 1.5761e-8 | 1.6538e-8 | 6.2088e-6 |

For each quantity $q$, the reported metric is $\max_i |q_{\mathrm{main},i}-q_{\mathrm{wire},i}|/|q_{\mathrm{wire},i}|$. Each solver forms the difference from its own two predictions before comparison. All denominators are nonzero. The first gate gives the largest discrepancy in all six production n = 10 comparisons. Here n is the production waveform quadrature order.

Differences between nearly equal responses amplify rounding and quadrature errors. For example, the first four-layer differential response is about −2.10e−11 T/(A s). Changing the wire solver settings changes this differential by 4.56e−6 in relative terms. The comparisons test numerical consistency for these models and gate times. They do not establish a general error bound or validate field geometry, material assumptions, waveform calibration or the noise model.

## Reproduction

Place `offset_validation.py` alongside `forward.py` in `code/`, with `data/Waveform.txt` and `data/Gate_times.txt` under the same project root. Run from that root.

```sh
python code/offset_validation.py
```

The independent engine uses Python, NumPy and libdlf. The comparison also imports SciPy through `forward.py`. The supplied tables used NumPy 2.3.5, SciPy 1.16.3 and libdlf 0.3.0. The optional flags `--forward`, `--data-dir` and `--output` override the paths. The comparison checks that both solvers read identical pulse segments. The usual outputs are `results/offset_validation.csv` with 120 per-gate rows and `results/offset_summary.csv` with six summary rows.

For model pairs with individual resistivities, thicknesses and common shifts of all gate times, import the engine from the code directory.

```python
from offset_validation import WireTalbot

solver = WireTalbot()
baseline = solver.predict([25, 100, 5], [5, 55], delay_us=0.0)
shifted = solver.predict([25, 100, 5], [5, 54.5], delay_us=0.0)
difference = shifted - baseline
```

Positive `delay_us` samples later. The optional constructor argument `times` accepts gate centres in seconds. Pass absolute resistivities in Ω m, finite layer thicknesses in metres and no gain. A conductivity perturbation $c_j$ relative to baseline resistivity $\rho_j$ corresponds to input resistivity $\rho_j/(1+c_j)$.

## Independent calculation

For Laplace variable $s$ and horizontal wavenumber $k$, let $u_j=(k^2+\mu_0 s/\rho_j)^{1/2}$ with the square root chosen to have nonnegative real part. Start the scaled TE admittance at $Y_N=u_N$. Recurse toward the surface using

$$
Y_j=u_j\frac{Y_{j+1}+u_j\tanh(u_jh_j)}
                   {u_j+Y_{j+1}\tanh(u_jh_j)},
\qquad R(k,s)=\frac{k-Y_1}{k+Y_1}.
$$

The reflected magnetic flux per ampere divided by receiver area $A_R$ follows from the vector potential integrated around the receiving loop,

$$
H(s)=\frac{\mu_0}{4\pi A_R}
\oint_{C_T}\oint_{C_R}
d\boldsymbol{\ell}_T\!\cdot d\boldsymbol{\ell}_R
\int_0^\infty R(k,s)J_0(k|\mathbf x_T-\mathbf x_R|)\,dk .
$$

The direct air term contributes only while current is changing and vanishes at these post-turn-off samples. The closed horizontal circuits select the transverse component. Orthogonal side pairs have zero dot product, leaving eight parallel pairs with orientation signs. Each side uses eight Gauss–Legendre nodes. The full reflection coefficient enters a 401-point $J_0$ digital Hankel transform from [Key (2009)](https://doi.org/10.1190/1.3058434), available as `libdlf.hankel.key_401_2009`. The code accumulates the geometric weights onto a uniform log-wavenumber grid of spacing 0.04 using local 16-node Lagrange interpolation. It never subtracts an analytic half-space field.

The inverse Laplace transform $f(t)$ of $H(s)$ is the post-switch-off response to a unit current drop. A piecewise-linear segment starting at $a$ and ending at $b$ contributes

$$
\frac{I(a)-I(b)}{b-a}\int_{t-b}^{t-a} f(v)\,dv .
$$

The calculation subdivides each positive age interval until the ratio of its largest to smallest age is at most 1.15. A subinterval centred at $m$ with half-width $d$ has mean inversion kernel $e^{sm}\sinh(sd)/(sd)$. The code uses this analytic average in the [Abate and Valkó (2004) fixed Talbot rule](https://doi.org/10.1002/nme.995) with 20 terms in double precision. The 42 nonconstant segments contribute signed current drops. The constant segment contributes zero. The independent method uses no Fourier time filter, time spline, angular footprint kernel or production waveform matrix.

The alternate wire calculation changes the side order to 10, log-wavenumber spacing to 0.03, Talbot order to 21 and maximum age ratio to 1.08. Its maximum single-model relative change is 1.24e−8 or less. For the model differences, the maximum relative changes are 4.22e−7 and 4.56e−6. The alternate calculation checks sensitivity to settings. Increasing Talbot order in double precision can increase cancellation.

## Optional check of the wavenumber interpolation

The following check compares complex transfer functions before time inversion. It bypasses the projection for 16 Laplace samples per baseline model. The supplied settings gave maximum relative changes below 1.1e−11 at these samples. Bypassing projection for every gate is considerably slower.

```python
import numpy as np
from offset_validation import CASES, WireTalbot

wire = WireTalbot()
direct = WireTalbot(spacing=0)
ages = np.array([5.254e-6, 57e-6, 0.0007477, 0.0027847])
s = (wire.delta[[0, 6, 12, 15]] / ages[:, None]).ravel()
for name, rho, h0, h1 in CASES:
    reference = direct._transfer(s, rho, h0)
    projected = wire._transfer(s, rho, h0)
    print(name, np.max(np.abs((projected - reference) / reference)))
```
