# Uniform comparison with a finite TEM quadrature

The target is a real-arithmetic model with frozen spatial, pulse, spline and filter constants. It is a finite quadrature model, with analytic layered recursion, a non-polynomial half-space term and quintic time splines, evaluated directly for every parameter vector. None of its conductivity, log-amplitude or timing maps is replaced in the definition by a polynomial interpolant. It is distinct from the finite polynomial experiment, from any particular floating-point evaluation of a forward solver and from the limiting Maxwell integral.

## Finite model

Write normalized conductivity and timing coordinates as \(x=(x_1,\ldots,x_4)\), \(t\), each in [-1,1], and take \(c_j=x_j/10\), positive sampling delay \(t\,10^{-7}\) s. Let the reference be zero change, zero delay, the stationary interface. Set \(i=0,1\) for the stationary state or the 2 m rise. Thicknesses are \(4,16,40-2i\). The input file contains binary64 constants interpreted as real numbers.

Use \(p_j=\sqrt{k^2+\mathrm{i}\omega_\mu(1+c_j)/R_j}\), where the \(R_j>0\) are the four model A resistivities and \(\omega_\mu=\omega\mu\) is tabulated. Choose the square root of positive real part. The reflection recursion in forward.py gives \(\Delta R\), the TE reflection less the homogeneous-earth reflection. For time knot \(\ell\) form the scaled step response
\[
G_\ell=H(1+c_1)^{3/2}\sum_j w_j f(z_{\ell j}(1+c_1))
 +d_\ell\sum_f s_f\sum_m b_m\,\mathrm{Im}\Delta R_{m,I_{\ell f}},
\quad
 f(y)=4e^{-y}-6\int_0^1 u^{3/2}e^{-yu}\,du .
\]
Here \(H=\mu L^2(\mu/(4R_1))^{3/2}/(4\pi\sqrt{\pi})\), \(z_{\ell j}=r_j^2\mu/(4t_\ell R_1)\), \(d_\ell=-\mu L^2 t_\ell^{3/2}/(2\pi^2)\), \(L=5\) m. The \(w_j\) are footprint weights, \(b_m\) include the angular average and horizontal wavenumber quadrature, \(s_f\) are sine coefficients and I reuses frequencies. These three prefactors and grids are frozen once using the same settings as forward.py.

For gate k and pulse quadrature point j take positive unperturbed age a, signed current drop times Gauss weight w, and frozen constants \(\lambda=\log a,\ e=10^{-7}/a,\ W=w a^{-5/2}\). Let \(S\) be the vector-valued degree-five B-spline with the frozen knot vector and interpolation coefficients of the identity matrix of Green knots. Its dot product with G gives the log-time spline with those fixed coefficients. Rounding in the tabulation of the coefficients is not removed. The response is
\[
 F_k(x,t)=\sum_j W_{kj}(1+e_{kj}t)^{-5/2}
   S(\lambda_{kj}+\log(1+e_{kj}t))^{\mathsf T}G(x).
\]
The reported mean uses \(v_k\{\log(F_k/F_{*,k})+b\}\) for the same stored v as the polynomial model. We prove positivity on the whole box along with the comparison. Gain b cancels.

## Conductivity interpolation

A real point of the 13-point Chebyshev extrema grid is \(\cos(j\pi/12)\), \(0\le j\le 12\). For each component of G, use the tensor interpolant on this four-dimensional grid. On the product of four Bernstein ellipses of radius \(\rho=18\), each \(1+x_j/10\) lies in the disk centred on 1 of radius \((18+1/18)/20\), less than 0.903. Consequently all layer conductivities have positive real parts and arguments of magnitude at most \(\theta=\arcsin(0.903)\).

To bound reflection, consider the decaying solution of the scalar TE equation \(u''=(k^2+\mathrm{i}\omega_\mu\sigma(z))u\) with u and its derivative continuous through the contacts. Integration by parts gives
\[
 -u'(0)\overline{u(0)}
 =\int_0^\infty (|u'|^2+k^2|u|^2+\mathrm{i}\omega_\mu\sigma |u|^2)\,dz .
\]
The imaginary part is strictly positive for a non-zero decaying solution. Hence \(u(0)\ne 0\) and the admittance \(Y=-u'(0)/u(0)\) lies in the sector with arguments between 0 and \(\pi/2+\theta\). Apply the same identity at the top of each layer. In the reflection recursion, let \(Y_{j+1}\) be the admittance at the top of the lower stack and \(q_j=\exp(-2p_jh_j)(p_j-Y_{j+1})/(p_j+Y_{j+1})\), with layer thickness \(h_j\). The sums \(p_j+Y_{j+1}\) are nonzero since both terms have positive imaginary parts. Moreover \(1+q_j\ne0\) because the field at the upper contact is nonzero. With \(r=(p_{j-1}-p_j)/(p_{j-1}+p_j)\) one has \(1+r q_j=(1+q_j)(p_{j-1}+Y_j)/(p_{j-1}+p_j)\). This also covers air with \(p_0=k\). Thus the internal divisions are well defined. The decaying bottom solution and its propagation through fixed finite layers depend analytically on the conductivities in a neighbourhood of the closed product. Neither \(u(0)\) nor \(k+Y\) vanishes there. Therefore \(R=(k-Y)/(k+Y)\) is analytic. If \(\Re Y\ge0\) its modulus is at most one. More generally
\[
 |R|^2 \le (1+\sin\theta)/(1-\sin\theta).
\]
This follows from \(2k |Y|\le k^2+|Y|^2\). For both reflection coefficients together a bound 10 suffices. Continue imaginary parts by replacing \(\mathrm{Im}B\) with \((B(x)-\overline{B(\bar x)})/(2\mathrm{i})\). The integral expression for the homogeneous term gives \(|f|\le6.4\). Thus one can use
\[
 M_\ell=20H\sum_j|w_j|+10|d_\ell|\|s\|_1\|b\|_1 .
\]

For an analytic scalar function on a product of d Bernstein ellipses with maximum modulus M, the coefficient of Chebyshev index h is bounded by \(2^{\#\{h_j>0\}}M\rho^{-|h|_1}\). This follows by the Laurent substitution \(x_j=(z_j+1/z_j)/2\) in each coordinate. Extrema-grid interpolation aliases every Chebyshev term to a term with all indices at most 12, of supremum at most one. Sum the omitted tail by a union bound over the d axes and multiply by two. The uniform interpolation error is at most
\[
 B_d(\rho)M=\frac{4d}{\rho^{13}(1-1/\rho)}
 \left(\frac{\rho+1}{\rho-1}\right)^{d-1} M .
\]
For G we use \(d=4,\rho=18\). A verified univariate Lebesgue constant \(L\le2.6\) amplifies the maximum componentwise errors in the computed Green nodes by at most \(L^4\).

## Time interpolation and knot crossings

On the span containing \(\lambda\) expand the active spline branch exactly as \(\sum_{d=0}^5 P_d y^d\) where \(y=\log(1+et)\). Use the weighted univariate Taylor series of \(h_d(s)=(1+s)^{-5/2}\log^d(1+s)\). The coefficients obey \(a_{d,0}=[d=0]\) and \(n a_{d,n}=-(n+3/2)a_{d,n-1}+d a_{d-1,n-1}\). For \(|s|\le1/2\), \(|\log(1+s)|\le\log 2<1\) and \(|h_d(s)|<6\). With \(e<0.02\) the Taylor tail beyond 12 is at most \(6(2e)^{13}/(1-2e)\). Sum with the absolute weights, absolute branch coefficients and uniform Green bounds.

For every interior knot \(\kappa\) satisfying \(|\lambda-\kappa|\le r=e/(1-e)\), add the possible branch change. A quintic spline with simple interior knots is C4, so the difference of adjacent branches is \(J(y+\lambda-\kappa)^5\), where J is the difference in their degree-five coefficient vectors. For this term bound \(|J^{\mathsf T}G|\) by \(L^4\) times the largest absolute contraction of J against a computed Green node plus \(\sum_\ell|J_\ell|E_\ell^G\). Multiply by \(|W|(1-e)^{-5/2}(r-|\lambda-\kappa|)^5\). This exploits the small finite differences of the scaled step response and covers crossings at arbitrarily small offsets.

## Comparing with the frozen polynomial

Let P be the polynomial whitened mean excluding gain, divided componentwise by v. The exact Bernstein-to-Chebyshev transformation in the five coordinates permits the bound
\[
 |P|\le \sum_h |P_h|\prod_{j=1}^5 \tfrac12(6^{h_j}+6^{-h_j}) < 1
\]
on the radius-6 product ellipses. Thus the 13-point tensor interpolant of \(\exp(P)\) has error below \(3B_5(6)\). On the real box the maximum absolute Bernstein control is below 0.22.

Let \(\widehat G\) be the conductivity interpolant of the computed Green nodes, and \(\widehat M(t)\) the computed degree-12 timing matrix. For positive numerical normalizers D, evaluate the 5-dimensional Chebyshev coefficient array of the polynomial
\[
 \widehat M(t)\widehat G(x)/D - I_{13}^{\otimes5}\exp(P).
\]
The sum of absolute coefficients is a uniform bound. Add the conductivity error, spline remainder, timing matrix numerical uncertainty, exp interpolation bound and the numerical errors in the coefficient calculation. If their sum is \(E_k\) at gate k then \(|F_k/D_k-\exp(P_k)|\le E_k\). A separate bound \(E_{*,k}\) is obtained at the exact stationary reference node. Therefore
\[
 \left|\log(F_k/F_{*,k})-P_k\right|
 \le \frac{1.25E_k}{1-1.25E_k}+
     \frac{E_{*,k}}{1-E_{*,k}}.
\]
Here \(\exp(0.22)<1.25\). Both denominators are verified positive. Whiten these componentwise bounds using v and take the Euclidean norm.

## Numerical enclosures

### Scope and assumptions

The proof starts at the distributed binary64 constants in quadrature.npz, model.npz and the degree-12 Chebyshev nodes given by exact cosines of multiples of \(\pi/12\). The program checks both array digests. Its numerical certificate assumes IEEE 754 binary64 round-to-nearest for real addition, subtraction, multiplication, division and square root, ordinary componentwise complex products, gradual underflow, and rounded Python integer ratios. It allows fused multiply-add and arbitrary ordinary binary64 summation order for dot products. It excludes low-precision accumulation, fast-math reassociation, overflow, and matrix multiplication algorithms involving additional cancellation such as Strassen multiplication. The verifier enables all NumPy floating-point exceptions. The proof phase does not call special functions, logarithms or trigonometric library functions. The separate make_inputs.py script uses standard scientific software to define and reproduce the fixed inputs.

Write \(u=2^{-53}\) and \(\gamma_n=nu/(1-nu)\). In n ordinary rounded products or sums the multiplicative errors along any one path are bounded by \(\gamma_n\), from the product of factors in \([1-u,1+u]\). A length-n dot product with absolute input products summing to V has absolute error at most \(\gamma_{2n}V\). Shorter bounds are possible by counting only one multiplication and at most \(n-1\) additions on a path. All bounds in the code use explicit multiplication for positive integer powers.

The function up adds a relative padding \(2^{-36}>130\,000 u\) and an absolute \(10^{-135}\) to non-negative error expressions. These expressions contain short lines of products and non-negative sums. The largest simple sums here have at most 1000 terms. Nested dot products determining a Green error have lengths 128 and 201. Each elementary bound uses fewer than 5000 roundings on any path even with separate products and additions. A quotient denominator that subtracts a disk radius has radius less than 1 per cent of the central modulus. In the final rational TE bound the difference of moduli is greater than 0.1 and their sum less than 4, with an additional factor 0.999999 on the lower bound. The subtraction determining a possible spline crossing is protected by explicit small absolute and relative allowances. Thus a conservative amplification of 2 for the ordinary radius expressions suffices, apart from the separately protected differences. The positive sum of \(13^5\) coefficient moduli uses a separate factor \(1+10^{-9}\), greater than \(1+\gamma_{371293}\).

### Disks and exponential factors

A disk stores a centre c and bounds the modulus of its total error by r. Radii add under addition. For multiplication of centres c,d the input radii contribute at most \(r_c(|d|+r_d)+|c|r_d\). Addition and complex multiplication of the centres incur additional errors at most \(2u\) and \(4u\) times the resulting computed modulus respectively. For the latter each real component has absolute error at most \(\gamma_2 |c||d|\), including either product in the component, so the Euclidean error is at most \(\sqrt2\gamma_2|c||d|\). For \(z=c/d\) the program uses conjugation, squared modulus, reciprocal and multiplication. These operations contribute less than \(14u|\widehat z|\) in modulus. This follows by combining the complex product error, a relative \(\gamma_2\) for the non-negative squared modulus, and a reciprocal and final scaling. The change due to the input disks is at most
\[
 (r_c+(1+14u)|\widehat z|r_d)/(|d|-r_d).
\]
For a positive real input the square root uses \(r_c/(1.99\sqrt c)+2u\sqrt c\), valid for \(r_c<c/100\) by factoring a difference of squares. At the conductivity nodes the program forms the complex root of \(a+\mathrm{i}b\) using \(s=\sqrt{(\sqrt{a^2+b^2}+a)/2}\) and \(s+\mathrm{i}b/(2s)\), with \(a,b>0\).

For \(\exp(-p)\) the centre p is in the first quadrant and \(r_p<10^{-7}\). When its real part exceeds 50 use zero with error \(2.1\,10^{-22}\). Otherwise round its real and imaginary parts to the nearest half-integers. Subtract those half-integers. The remainder h passes the computed modulus check at 0.355, so its exact modulus is below 0.356. Even if a half-way decision is affected by rounding, the subtraction error is at most \(2u\) in modulus because the half-integers are exact and the residual components are small. The lookup table for each half-integer argument is obtained by exact integer arithmetic through degree 256. The remaining exponential tail has modulus at most \(2\cdot50^{257}/257!<10^{-68}\). The final ratio conversions contribute at most u relatively to each real number, in addition to the tail. Phase errors use absolute error in the unit complex factor.

For \(\exp(-h)\) use the degree-18 series in nested form \(c\gets1-(h c)/j\) starting at 1, for j from 18 to 1. The Taylor tail is less than \(10^{-24}\). Every exact intermediate modulus is below \(\exp(0.356)<1.43\). Under the inductive bound \(1.44\) for computed intermediates, the complex product, reciprocal, scaling and addition contribute at most \(6u\) in absolute value per step. Accumulation multiplies this by at most \(\exp(0.356)\) because subsequent factors have modulus bounded by \(0.355/j\). This also establishes the inductive bound. The relative error is below \(13u\), using \(\exp(-0.356)>0.70\). The residual argument error, conversion of table values, two further products and all series errors are covered by \(32u\) times the final centre modulus. Input uncertainty contributes at most \(1.000001 r_p\) times this modulus, by \(\exp(r_p)-1\). For the homogeneous half-space term use
\[
 f(y)=\sum_{j\ge0}\left(4-\frac{12}{2j+5}\right)\frac{(-y)^j}{j!}.
\]
For \(0\le y<6\) the omitted tail after degree 60 has magnitude less than \(8\cdot6^{61}/61!<10^{-34}\). All retained series operations in this term use disks.

### Fused reflection and quadrature

Set \(r_j=(p_j-p_{j+1})/(p_j+p_{j+1})\) with air index 0 and \(E_j=\exp(-2 h_j p_j)\). Let \(x=E_2(r_2+E_3r_3)/(1+r_2 E_3 r_3)\). The implemented upper-layer formula is
\[
 \Delta R=P(r+x)/(D_0+D_1 x),\qquad
 P=(1-r_0^2)E_1,\quad r=r_1,\quad
 D_0=1+r_0 E_1 r,\quad D_1=r+r_0 E_1.
\]
This follows by subtracting the homogeneous reflection \(r_0\) after applying the final fractional linear recursion. The coefficients \(P,r,D_0,D_1\) and all the lower-layer values x are enclosed by disks. To limit computational cost the bound for the last fraction groups lower-layer nodes while keeping the central calculation at every node.

In the following display, letters denote computed centres and \(r_\bullet\) their radii. Use X and R to bound \(|x|\) and \(r_x\) over grouped points. Put \(T=|r|+X,\ H=|D_0|+|D_1|X,\ l=0.999999(|D_0|-|D_1|X),\ B=|P|T/l\). The input perturbations have numerator and denominator effects bounded by
\[
 N'=r_P T+(|P|+r_P)(r_r+R),\qquad
 D'=r_{D_0}+r_{D_1}X+(|D_1|+r_{D_1})R .
\]
The program verifies \(|D_0|-|D_1|X>0.1,\ H<4,\ D'<10^{-8}\). Thus l is below both the exact and rounded denominator moduli, with allowance for forming H and l. The mathematical error is at most \((N'+BD')/l\). The rounded numerator and denominator at their centres contribute at most \(8u|P|T\) and \(8uH\). The explicit imaginary part of the final quotient uses two real length-two dot products and division, adding at most \(12uB\). This yields the error used by bound_fraction. A further allowance of \(700u\) times the absolute quadrature envelope covers both dot products of lengths 128 and 201 and the final scaling, since \(\gamma_{2(128+201)+1}<660u\). The homogeneous term and its final addition are separately enclosed.

### Time coefficients and transform arithmetic

The polynomial coefficients of each spline branch are computed by the de Boor recurrence with polynomial arguments, using the disks above. The radii for the local change of origin, all Taylor coefficients and waveform summation are propagated by the same operations. The jump dot products of length 56 use the bound \(128u\) on the absolute-product sum. In the reference calculation \(D=\widehat M(0)\widehat G(0)\) is evaluated in binary64. If \(e_\ell\) bounds Green error directly at the origin and \(r_\ell\) bounds the error in the gate's constant coefficient, the relative error \(|F_*/D-1|\) is at most
\[
 \frac{\sum_\ell \left(|\widehat M_\ell(0)| e_\ell
   + r_\ell(|\widehat G_\ell(0)|+e_\ell)
   +128u|\widehat M_\ell(0)\widehat G_\ell(0)|\right)}{D}.
\]
Neither Chebyshev interpolation nor a spline crossing is needed at this node.

The 13 Chebyshev nodes are computed from radicals \(\sqrt2,\sqrt3,\sqrt6\) with absolute errors at most \(4u\), by the exact cosine addition identities. The following estimates justify the node and coefficient allowances in finite_check.py.

- For the timing polynomial, node rounding changes a power of degree at most 12 by less than \(49u\). Horner rounding contributes at most \(\gamma_{24}\) times the sum of absolute terms. Including a real dot product of length 56 and division gives an error below \(220u\) times the normalized absolute-product envelope. The numerical envelope is checked below 10, so using 11 permits the rounding of the check itself.
- In the degree-four Bernstein matrix each of the four factors \((1\pm x)/2\) has absolute error at most \(4u\), including its own rounding. A product with the binomial multiplier has absolute error below \(150u\), using the multiplier bound 6. A row has sum one at the exact nodes. Thus each of five matrix applications has absolute row error below \(800u\), including its dot products. With the controls bounded by 0.22, initial division and all five applications change P by less than \(1000u\). The degree-18 nested exponential calculation at \(|P|<0.221\) adds less than \(30u\) in absolute error by the same recurrence argument as for complex decay. The exact exponential amplifies the input error by less than 1.25. Including the final subtraction and timing polynomial, the node error is below \(2\,10^{-12}\) in normalized amplitude.
- The extrema-grid coefficient matrix has absolute row sum at most two. Using the same radicals gives entry errors below \(4u\). Including real dot products of length 13 bounds the operator perturbation in the sup norm by \(128u\) per axis. The computed node residual is checked below \(10^{-6}\). Hence the error in a five-axis coefficient is below \(5(2+128u)^4(128u)10^{-6}<3\,10^{-18}\). This covers rounding of the transform itself. The earlier node error is amplified separately by the tensor interpolation norm \(L^5\).

The independent integer computations in transforms.py verify the analytic bound for P and \(L\le2.6\). For L they evaluate the cardinal basis by integer Chebyshev recurrences over a mesh on [0,1], enclose each cosine by integer square roots, and use \(|T_j'|\le j^2\) and symmetry. The mesh derivative bound for the Lebesgue function is 1156. For P the program converts the tensor Bernstein coefficients to Chebyshev coefficients using an integer matrix with denominator 256, then takes their weighted absolute sum using rational arithmetic.
