# A quadratic test for a 2 m interface rise

## Model and witness

Let X be the 20-dimensional vector of differential log signals after subtracting
the same reference and applying the same whitening as in decision.Problem.
Conditionally on a fixed mean m its law is N(m,I). Use field_spec(), h = 2 m,
and Design() with no gain reference. Let C_i be the stored, whitened, tensor
Bernstein coefficients in hypothesis i (0 or 1). The declared numerical model
uses these binary64 coefficients as exact constants. Its mean is

\[
 m_i(a,b) = \sum_{j\in\{0,\ldots,4\}^5}
 C_{ij}\prod_{\ell=1}^5 B^4_{j_\ell}(a_\ell) + b v,
 \qquad 0\le a_\ell\le1,\quad
 \log(199/200)\le b\le\log(201/200).
\]

Here \(B_j^n\) denotes a Bernstein basis polynomial on [0,1]. Each
\(2a_\ell-1\) is the corresponding normalized change in conductivity or
timing. The vector \(v\) is the whitened vector of ones. All statements are
uniform over this whole box, independently under each hypothesis.

The file witness.json defines a fixed origin o, a symmetric 3 by 3 matrix A,
and four seed rows. Interpret these numbers as the exact values of the binary64
inputs. Apply Gram-Schmidt in row order in exact real arithmetic to obtain the
unit direction u and the three rows of V. Thus \(Vu=0\) and \(VV^T=I_3\).
The observed statistic is

\[
 T(X)=u^T(X-o) - \{V(X-o)\}^T A \{V(X-o)\}+\operatorname{tr}(A).
\]

Take \(d=2.49695,\ k_0=3/2,\ k_1=3/5,\ \epsilon_0=\epsilon_1=10^{-5}\),
\(z=\Phi^{-1}(0.95)\). The rejection event is
\(T>z+\epsilon_0+\delta\). Here \(\delta=0\) is the default. A nonzero
\(\delta\) allows a separate deterministic bound on mean errors.

## Continuous inequalities to verify

For any model mean m in hypothesis i, set
\(w=V(m-o), r=u^T(m-o), s_i=(-1)^i\). The certificate checks

\[
 \nu(w)=2\|A\|_F^2+4\|Aw\|^2\le 0.012,\qquad
 s_i\{r-i d-w^TAw\}+k_i\nu(w)\le\epsilon_i.                 \tag{1}
\]

Here d is a convenient fixed reference separation. It need not equal the
distance between any exact pair. Neither the choice of the seeds nor successful
optimization is an assumption of the certificate.

The variance bound follows from convexity of \(\nu\) and evaluation on every
whitened control at both gain endpoints. For the second inequality the left
side is a polynomial of multidegree (8,8,8,8,8,2), with the gain linearly
mapped to [0,1]. To construct its coefficients let \(p=(r,w)\) and use

\[
 L_i(p,p')=s_i\{(r+r')/2-i d\}+2k_i\|A\|_F^2
       +w^T(-s_i A+4 k_i A^2)w'.
\]

For each sum index \(h\), average \(L_i(p_j,p_{j'})\) over all ordered pairs
with \(j+j'=h\), using tensor weights
\(\prod_{\ell=1}^5 \binom4{j_\ell}\binom4{j'_\ell}/\binom8{h_\ell}\).
The two gain controls in each factor give three output levels. The mixed
level uses one endpoint in each factor because L is symmetric and all
ordered pairs are included. This identity follows from multiplication of
Bernstein basis polynomials. Split any cell with insufficient coefficient
bounds by midpoint de Casteljau subdivision. On every resulting cell the
polynomial is bounded above by its largest control because the basis terms
are nonnegative and sum to one. No claim about unsampled parameters depends
on a training grid.

### Numerical enclosure

The default certificate reads the exact binary64 inputs from model.npz and
witness.json. A second run regenerates the model and compares its hash. The
certificate uses ordinary IEEE 754 binary64 arithmetic with gradual underflow,
correctly rounded basic operations and square root, and no fast-math
reassociation. Gram-Schmidt, projections and bilinear expressions use
interval arithmetic with one outward representable step after every elementary
operation. Log-gain endpoints are enclosed by a degree-14 Taylor sum at zero
and the rational tail bound \(|x|^{15}/[15(1-|x|)]\).

Each upper bilinear value is rounded up on a \(2^{-27}\) grid. After removing
the common denominator, the tensor weights for index h are positive integers
whose sum is \(\prod_\ell\binom8{h_\ell}\le 70^5\). The runtime check that
the absolute bilinear upper value is below 32 ensures every integer sum stays
within the signed 64-bit range, since \(32\cdot2^{27}\cdot70^5<2^{63}-1\).
The weighted average rounds upward again. Midpoint subdivision uses integer
binomial numerators and ceiling division by \(2^8\) or \(2^2\). The
inequality comparison uses the exact rational threshold \(10^{-5}\).

| Hypothesis | Variance upper bound, rounded up | Final cells | Maximum depth | Largest upper control |
| --- | ---: | ---: | ---: | ---: |
| Null | 0.011286369 | 10 | 7 | \(1276/2^{27}\) |
| Alternative | 0.011402988 | 12 | 8 | \(1268/2^{27}\) |

The complete subdivision tree and upper bound on every leaf appear in
certificate.json. The reported probability inequalities use rational
alternating-series enclosures of the Gaussian density and distribution.
Machin's arctangent identity brackets the normalizing constant. The resulting
quantile bracket is \(1.64485362695147<z<1.64485362695148\). The practical
threshold may use the upper endpoint. All stated numerical lower bounds
already allow this substitution.

## Distributional proof

Writing \(Z=u^T(X-m)\), \(G=V(X-m)\), we have independent standard normal
coordinates. In particular,

\[
 T=r-w^TAw + Z + U,\qquad
 U=-2w^TAG-G^TAG+\operatorname{tr}(A).
\]

The centered term U is independent of Z, with variance \(\nu(w)\). This
uses vanishing odd Gaussian moments and
\(\mathrm{Var}(G^TAG)=2\operatorname{tr}(A^2)\). For every real t, Taylor's
theorem and \(\sup|\Phi''|=\phi(1)\) imply

\[
 |\mathbb E\Phi(t+U)-\Phi(t)|\le\eta\nu(w),\qquad
 \eta=\phi(1)/2<0.121.
\]

This is a global bound. It does not require U to be Gaussian or bounded.
Let \(a=z+\delta\) and \(c=d-z-\epsilon_0-\epsilon_1-\delta\). Under the
null, conditioning on U and applying (1) gives a rejection probability at
most \(\Phi(-a-k_0\nu)+\eta\nu\). Under the alternative it gives a rejection
probability at least \(\Phi(c+k_1\nu)-\eta\nu\). For every
\(0\le\delta\le0.006\), \(0\le\nu\le0.012\), both \(a,c\) are positive,
\(a<1.651,\ c<0.86\), and

\[
 k_0\phi(1.651+0.012 k_0)>0.148>\eta,\qquad
 k_1\phi(0.86+0.012 k_1)>0.164>\eta.
\]

Thus the null upper bound decreases with variance, and the alternative
lower bound increases. Their least favorable values occur at variance zero,
even though the actual variance can be strictly positive. The test has size
at most \(\Phi(-a)\) and power at least \(\Phi(c)\) on the declared
polynomial model. At \(\delta=0\) these bounds are 0.05 and 0.8029141477.

## Upper bound over all tests in the same model

Select the normalized pair stored in witness.json and the two respective
log-gain endpoints \(\log(201/200)\) and \(\log(199/200)\). Interval
de Casteljau evaluation gives a pair separation \(D_p<2.496950315\).
Every randomized test satisfying all size constraints must satisfy the size
constraint at this one null mean. Its worst-case power cannot exceed its
power at this alternative. The Neyman-Pearson lemma bounds the latter by
\(\Phi(D_p-z)<0.802919785\). Therefore, for the numerical polynomial,

\[
 0.8029141477 \ \le\
 \sup_{\psi:\sup_{H_0}\mathbb{E}\psi\le0.05}
 \inf_{H_1}\mathbb{E}\psi
 \ <\ 0.802919785.
\]

The bracket width is 0.0000056373 in probability. A feasible mixture in
this model cannot imply an upper bound below 0.80. The upper bound uses a
feasible pair and does not assume global minimization of pair distance.

## Conditional transfer to a different forward map

Suppose every target mean has a same-hypothesis polynomial mean within
Euclidean distance \(\delta\) after whitening, with identical noise covariance.
For every rejection event of probability p at the polynomial mean, the
probability at the target mean is between
\(\Phi(\Phi^{-1}(p)-\delta)\) and \(\Phi(\Phi^{-1}(p)+\delta)\).
This follows by applying the Neyman-Pearson lemma to the two Gaussian means,
and to the complementary event. Hence the above test with the increased
threshold has size at most 0.05 and power at least

\[
 \Phi(d-z-\epsilon_0-\epsilon_1-2\delta).
\]

At \(\delta=0.005\) this lower bound is 0.8001273973. The supremal radius
giving at least 80 percent by this argument is about 0.00522757. These
numbers are conditional. A finite check of interpolation errors, even a
large one, does not prove the required uniform bound on the true forward map.
The numerical enclosure starts at the stored coefficients, so upstream
quadrature, numerical forward evaluation and tensor interpolation errors
all lie outside the certificate.

Only the four coordinates \([u^T; V]X\) enter the statistic. Consequently
the transfer proof also works if the error bound holds only after projection
onto those four rows. Separate radii \(\delta_0,\delta_1\) are allowed.
Increase the threshold by \(\delta_0\) and subtract
\(\delta_0+\delta_1\) in the power argument. The derivative calculation
requires \(0\le\delta_0\le0.006\), while \(\delta_1\ge0\) is unrestricted.

