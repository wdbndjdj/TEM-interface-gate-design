# Known noise scale and bounded mean errors

Run the following command from the directory containing the quadratic test.

~~~sh
python -B scale_theorem.py
~~~

Python and NumPy suffice. The script calls the full frozen verification in
certificate.py and uses its rational Gaussian enclosures. It writes JSON to
standard output. All probabilities and critical intervals in that output
are rounded outwards.

## Scope

Use the 2 m rise, the original 20 whitened coordinates and the original
polynomial means in PROOF.md. The false alarm limit here is 0.05 only. Keep
the coordinates fixed and let the covariance be \(s^2 I\), with a *known*
standard deviation multiplier \(1\le s\le1.005\). Enlarge each mean set by
adding every Euclidean perturbation of norm at most \(\delta\), independently
on the two sides, where \(0\le\delta\le0.006\). The ball radii are in the
original whitened units. Write \(P_*(s,\delta)\) for the optimal worst-case
power against these enlarged sets and \(z=\Phi^{-1}(0.95)\). Then

\[
 \Phi\!\left(\frac{2.49693-2\delta}{s}-z\right)
 \ \le P_*(s,\delta) <
 \Phi\!\left(\frac{2.496950315-2\delta}{s}-z\right).
\]

The bounds are uniform on the stated rectangle. Their difference is below
\(5.76\times10^{-6}\), since the smaller normal argument exceeds 0.827
and \(0.000020315\,\phi(0.827)<0.00000576\).

## Test and proof of the lower bound

Retain the fixed rows, matrix, origin and deterministic inequalities (1)
of PROOF.md, including \(\nu\le0.012\). With
\(Y=u^T(X-o)\) and \(W=V(X-o)\), reject when

\[
 T_s=Y-W^T A W+s^2\operatorname{tr}(A)
       > s z+\epsilon+\delta,\qquad \epsilon=10^{-5}.
\]

For an unperturbed polynomial mean with projected coordinates \((r,w)\),
the expansion using independent standard normal \(Z,G\) gives

\[
 \frac{T_s-(r-w^TAw)}s = Z + U_s,\qquad
 U_s=-2w^TAG-s(G^TAG-\operatorname{tr}(A)).
\]

The independent correction has mean zero and variance
\(4\|Aw\|^2+2s^2\|A\|_F^2\le s^2\nu\) for \(s\ge1\).
With \(\eta=\phi(1)/2\), the Taylor remainder for the conditional
Gaussian probability is at most \(\eta s^2\nu\). Set
\(a=z+\delta/s\), \(c=(2.49693-\delta)/s-z\).
By (1) the rejection probabilities at unperturbed polynomial means obey

\[
 p_0\le\Phi(-a-k_0\nu/s)+\eta s^2\nu,\qquad
 p_1\ge\Phi(c+k_1\nu/s)-\eta s^2\nu.
\]

Throughout the rectangle, \(0<a+k_0\nu/s<1.669\) and
\(0<c+k_1\nu/s<0.860\). Therefore

\[
 (1.5/1.005)\phi(1.669)>0.147,\qquad
 (0.6/1.005)\phi(0.860)>0.164,\qquad
 \eta(1.005)^2<0.123.
\]

Differentiating with respect to the original variance bound \(\nu\)
shows that the null upper bound decreases and the alternative lower
bound increases. Evaluating both at zero gives \(\Phi(-a)\) and
\(\Phi(c)\). A mean shift of length at most \(\delta\) changes the
normal quantile of any event probability by at most \(\delta/s\).
This is the simple Gaussian pair comparison in PROOF.md after division
by \(s\). Thus the size is at most \(\Phi(-z)\) and power is at least
\(\Phi(c-\delta/s)\), as claimed.

This test also works for any target means whose projections onto the
four score rows are within \(\delta\) of same-side polynomial projections,
provided the projected errors are Gaussian with covariance \(s^2 I_4\).
Application to another solver requires that separate uniform condition.

## Upper bound and critical values

Take the feasible polynomial pair verified in certificate.py. Its distance
\(d_p\) exceeds \(2\delta\) and is strictly below 2.496950315. Move the two
means towards one another by \(\delta\) each along their joining line.
The enlarged sets contain this pair. Its distance in noise units is
\((d_p-2\delta)/s\), giving the upper bound by the simple Gaussian test.
For positive radii this construction depends on inclusion of the full
balls. It does not imply that a particular response solver admits the
adverse shifts.

The optimal power is non-increasing in each parameter. Increasing the
radius enlarges the hypotheses. Increasing the known scale is equivalent
to adding independent Gaussian noise before applying a possibly
randomized test. For \(q=\Phi^{-1}(0.8)\), the 80 per cent target is
attainable whenever \(s(z+q)+2\delta\le 2.49693\), and impossible whenever
\(s(z+q)+2\delta\ge 2.496950315\), within the stated rectangle. Taking the
supremum of the admissible scale at zero radius, or the admissible radius
at unit scale, gives the respective intervals below.

| Parameter varied | Lower endpoint | Upper endpoint |
| --- | ---: | ---: |
| Common standard deviation multiplier, zero radius | 1.004204804014 | 1.004212974216 |
| Euclidean mean radius per side, unit multiplier | 0.005227569737 | 0.005237727238 |

These are decision limits for a defined numerical experiment. They do
not estimate an instrumental accuracy or a forward modelling error.
