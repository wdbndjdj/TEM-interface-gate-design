# Direct checks of attribution bounds for the offset-loop experiment

## Main findings

At 2 m of uplift and a gain half-range of 0.5%, the stored physical pair limits the worst-case power of any level-0.05 attribution test to approximately 0.802921. The weighted physical states limit any single one-sided linear threshold to approximately 0.520133. The gap between upper bounds alone says nothing about the performance attained by a nonlinear test. Proving an advantage requires a lower bound for a specified competing procedure in the same experiment.

The table reports numerical Gaussian power bounds. Values are rounded to the nearest displayed digit. Every row uses a 2 m uplift.

| Gain half-range | Single-pair distance | Any-test upper bound | Centroid distance | Half-space upper bound |
|---:|---:|---:|---:|---:|
| 0% | 2.718666 | 0.858547 | 2.013809 | 0.643920 |
| 0.2% | 2.626368 | 0.836830 | 1.879074 | 0.592593 |
| 0.5% | 2.496953 | 0.802921 | 1.695340 | 0.520133 |
| 1% | 2.307807 | 0.746320 | 1.435634 | 0.417138 |
| 2% | 2.064131 | 0.662493 | 0.961053 | 0.247051 |

Even at zero gain uncertainty, a single half-space cannot guarantee 80% power at this uplift. Conductivity and timing uncertainty remain in the experiment.

## Reconstruction

The predictor uses resistivities $(10.23,176.45,21.62,6.91)/(1+c)$ in ohm metres with componentwise division, finite thicknesses $(4,16,40-jh)$ m, and delay $\tau$ in microseconds. Here $j=0$ fixes the interface and $j=1$ raises it by $h$. Both hypotheses allow $|c_i|\le0.10$ and $|\tau|\le0.10$ microseconds. Let $F_j$ be the vector of the first 20 positive gate responses and $F_*$ the zero-nuisance baseline. The log-ratio mean for hypothesis $j$ is

$$
\mu_j=f_j+b_jv,\qquad f_j=D^{-1}\log(F_j/F_*),\qquad v=D^{-1}\mathbf1.
$$

The matrix $D$ used locally in this note is the inverse of the whitening matrix in the article. The diagonal of $D$ equals $\sqrt2$ times the gatewise median of the supplied relative uncertainties. This uses the stipulated independent equal-noise epochs and diagonal log-noise model. The statistical calculation assumes $X\sim N(\mu_j,I_{20})$. Unknown or misspecified noise laws require a separate analysis.

### Optimizing the gain of one feasible physical pair

Each hypothesis permits its own $b_j\in[L,U]$, where $L=\log(1-g)$ and $U=\log(1+g)$. This expresses separate nuisance choices in the two uniform performance constraints. It does not impose a probability distribution on gain or model two additional independent random epoch errors. If an experiment supplies paired gain information, these bounds must be rederived under that constraint.

For $r=f_1-f_0$, the log-gain difference $q=b_0-b_1$ ranges from $L-U$ to $U-L$. Minimizing $\|r-qv\|^2$ gives

$$
 q^*=\operatorname{clip}\left(\frac{v^\top r}{v^\top v},L-U,U-L\right),\qquad
 b_0=\frac{U+L+q^*}{2},\quad b_1=\frac{U+L-q^*}{2}.
$$

At 2 m and 0.5%, the unconstrained optimum is 0.0101582219181 and the available width is 0.0100000833346. Thus $b_0=0.00498754151104$ and $b_1=-0.00501254182354$. Of the 40 positive-gain grid cells, 39 use opposite endpoints. At 0.5 m and 2% the fitted difference 0.02560303555 is interior. Zero gain fixes both values to zero.

The critical_g column concerns the specific earth and timing pair on that row. A value of 1 indicates that even unrestricted gain compensation for that pair cannot exclude 80% power. A value of −1 indicates exclusion even with zero gain error. The marker 1 at 2 m and 0.5% gives no general gain tolerance. A different feasible pair below rules out 80% at 0.53%.

### What the two bounds prove

Write $M_j$ for all feasible means on side $j$ and $z=\Phi^{-1}(0.95)$. For any test $\varphi$ with $\sup_{M_0}E_\mu\varphi\le0.05$, every feasible pair satisfies

$$
 \inf_{M_1} E_\mu\varphi \le E_{\mu_1}\varphi
 \le \Phi(\|\mu_1-\mu_0\|-z).
$$

The last inequality follows by testing the two Gaussian means alone. Their log likelihood ratio is affine in the projection onto their difference, which has unit noise after normalization. A feasible pair suffices. The pair search need not have found a global minimum.

For $a^\top X>t$ with $\|a\|=1$, uniform size requires $t\ge z+\sup_{M_0}a^\top\mu$. Choose any finite convex means $\bar\mu_j$ from the two sides, with potentially different weights. Since the minimum projected alternative is no larger than its average and the maximum projected null is at least its average,

$$
 \inf_{M_1}P_\mu(a^\top X>t)
 \le \Phi\!\left(a^\top(\bar\mu_1-\bar\mu_0)-z\right)
 \le \Phi\!\left(\|\bar\mu_1-\bar\mu_0\|-z\right).
$$

The centroid calculation averages physical log-response means. A centroid need not be a physical state. A mixture of Gaussian laws need not be Gaussian. Neither step allows the second inequality to cap a general nonlinear test or a two-sided test on a linear projection.

In the saved mixtures, a sign $s$ means $b_0=\log(1+sg)$ and $b_1=\log(1-sg)$. For a specified contrast the extremal choices maximize the projected null and minimize the projected alternative, with $s=\operatorname{sign}(a^\top v)$ when nonzero. For the centroid upper bound any feasible endpoint pairing works.

## Change detection and attribution

Under the simple no-change null $\mu=0$, the statistic $\|X\|^2$ has a central chi-square law with 20 degrees of freedom. Under a witness mean it has noncentrality $\|\mu\|^2$. For the stored 2 m pair at 0.5%, the respective norms are 78.654451 and 78.700212. Both change-detection powers round to 1 in double precision. Projecting the failure ball onto the mean direction bounds its probability by $\Phi(\sqrt{\chi^2_{20,0.95}}-\|\mu\|)$, below $10^{-1161}$ for both states.

The fixed-interface witness itself exhibits a large change. A change detector would therefore reject almost surely under this admissible fixed-interface null. Its simple-null significance level does not control attribution false alarms. The nominal matched filter has nominal power 0.99999927 and a false-alarm probability $\Phi(9.855974)$ at that same fixed-interface witness. These are conditional examples. They provide no uniform sensitivity guarantee.

## Numerical checks and threshold correction

The three input tables contain 50 grid cells, 301 weighted pairs and 1,000 gate rows. Independent reconstruction agreed with the saved single-pair distances to $3.8\times10^{-13}$ and centroid distances to $3.2\times10^{-13}$. The corresponding maximum absolute power discrepancies were below $1.6\times10^{-13}$ and $9.3\times10^{-14}$. These are implementation checks under the same forward solver.

A second wire-loop and Talbot solver reproduced the five saved weighted pairs at 2 m and 0.5%. The centroid distances were 1.695340065186 and 1.695340508852. The difference of the two centroid vectors had norm $1.56\times10^{-6}$. The resulting caps were 0.520132621828 and 0.520132798600. The independent solver checks numerical consistency at these points. It supplies no uniform discretization bound.

The polynomial lower bound exceeded the physical half-space cap in 24 cells, by as much as $3.20\times10^{-6}$ at 1.8 m and 0.5%. In 11 cells the polynomial threshold yielded a direct null rejection probability above 0.05 even on the finite saved states, reaching 0.050000353525 at 4 m and 0.5%. At 2 m and 0.5% the saved-support maximum size and minimum power were 0.049999995118 and 0.520128666410. The latter is below the polynomial lower bound of 0.520129846290.

For a fixed contrast, an exact finite-set threshold is $z+\max_i a^\top\mu_{0i}$, maximizing over both gain endpoints. This corrects size on that finite set only. For a continuous family, suppose independent uniform bounds $\epsilon_j$ are available on the absolute projected discrepancy between the direct and polynomial means. Then increase the polynomial threshold by $\epsilon_0$ and report the lower bound $\Phi(m_{\rm poly}-\epsilon_0-\epsilon_1-z)$ for that contrast, where $m_{\rm poly}$ is its certified polynomial margin. Without uniform error control, keep the polynomial lower bound separate from the physical upper bound.

## Two short supplementary checks

At 2 m, form each side's nuisance vector from 94% of the primary 0.5% row and 6% of the 1% row. Recompute the forward responses at the interpolated parameters and choose gains $+0.0053$ and $-0.0053$. The direct area and wire pairs give distances 2.48463925 and 2.48463940, both below $z+\Phi^{-1}(0.8)=2.48647486$. Their power caps are 0.79948570 and 0.79948574. By nesting, 80% worst-case power is impossible for gain half-ranges of 0.53% or greater in this numerical experiment. This argument alone leaves the 0.5% case open for general tests. For the defined finite quadrature the comparison and tighter gain bounds are given in Text S1, Section S6.

A compact half-space check at 0.5% requires five physical states. Apply the upper gain endpoint to all fixed states and the lower endpoint to all raised states. Each side's weights sum to one independently.

| Side | Weight | $c_1$ | $c_2$ | $c_3$ | $c_4$ | $\tau$ in microseconds |
|---|---:|---:|---:|---:|---:|---:|
| Fixed | 0.39495 | −0.1 | −0.1 | −0.1 | 0.1 | 0.1 |
| Fixed | 0.60505 | 0.1 | −0.1 | 0.1 | −0.1 | −0.03281 |
| Raised | 0.24620 | 0.1 | 0.1 | −0.05488 | −0.1 | −0.1 |
| Raised | 0.23307 | 0.1 | 0.1 | −0.05488 | −0.1 | 0.1 |
| Raised | 0.52073 | −0.08936 | 0.1 | 0.03994 | −0.1 | −0.1 |

The area and wire caps are 0.52013257 and 0.52013273. This compact construction was derived by merging nearby nuisance states and rounding their coordinates, then evaluating each new physical state directly. Its small numerical improvement over the original support has no practical interpretation.

## Reproduction

Run the following commands from the archive root with NumPy, SciPy and libdlf installed.

~~~sh
python code/linear_audit.py
python code/linear_wire.py
python code/linear_short.py
~~~

The first script writes linear_audit.csv and linear_support.csv under results. The next two write linear_wire.csv and linear_short.csv. None imports study.py, envelope.py or decision.py. The audit reads the original three CSV files and the gate and uncertainty data. The two supplementary scripts also use the separate wire solver.

