# Direct point bounds in the finite quadrature

Run python -B finite/finite_pairs.py from the unpacked data root. The script prints finite_pairs.json. It uses the same quadrature constants and arithmetic assumptions as THEORY.md. It does not use the comparison radius, any conductivity interpolation, or the uniform lower bounds. The programs finite_check.py and finite_pairs.py address different parts of the argument. The first controls transfer of fixed tests throughout the two parameter families. The second gives sharper upper bounds from a few explicitly feasible points.

The four pair definitions for the full design and the three inclusion-minimal designs are the normalized binary64 entries of quadratic/witness.json and quadratic/gate_rules.json. The two exclusion pairs P and Q and the additional early-deletion example use the exact decimal inputs printed in the code. Their gain fractions are +0.005 on the fixed side and −0.005 on the rising side. Mixture states and weights are taken as exact decimals from quadratic/linear_inputs/mixtures.csv. The weights are normalized by their rational sum. The same endpoints of the gain range are used in every mixture pair. The nominal example has all nuisance parameters zero.

## Direct computation

For each admissible parameter vector, state computes the layered reflection bottom-up with complex disks and encloses both contributions to the 56 scaled Green values as in THEORY.md. Decimal-to-binary input conversions are allowed absolute error \(2u\), with \(u=2^{-53}\). The temporal coefficients are evaluated by disk Horner arithmetic at the specified delay. The analytic series remainder and every possible knot crossing are added to the gate radii. For each crossing the signed jump vector is contracted directly with the Green vector before taking a modulus bound.

The common reference cancels in a pair difference. For two positive responses Y and X form
\[
 t=(Y-X)/(Y+X),\qquad
 \log(Y/X)=2\sum_{j=0}^{18}\frac{t^{2j+1}}{2j+1}+R .
\]
The script checks \(|t|<1/4\), hence \(|R|<2(1/4)^{39}/[39(1-1/16)]<10^{-24}\). The disk is converted to an outward binary64 interval. Gain endpoints, whitening, Euclidean separations and Gaussian probabilities are enclosed using the operations of quadratic/certificate.py. A power bound uses the upper separation and the lower 95 per cent quantile bound. The upward rounding in the printed intervals is applied after evaluating each inequality.

| Case | Upper distance | Upper power |
| --- | ---: | ---: |
| All 20, arbitrary test | 2.49695353 | 0.80292068 |
| All 20, one linear threshold | 1.69534018 | 0.52013267 |
| Design I, compulsory gates plus 1 and 5 | 2.48865421 | 0.80060958 |
| Design II, compulsory gates plus 1 and 2 | 2.48725503 | 0.80021835 |
| Design III, compulsory gates plus 2, 3 and 5 | 2.48761792 | 0.80031986 |
| Maximum over 17 exclusions | 2.48538968 | 0.79969605 |
| Dropping gates 1 to 6 | 2.14314377 | 0.69086023 |

The linear row uses the distance of two feasible centroids. Its upper bound applies only to single linear thresholds. The 17 exclusions cover all mandatory gates and each forbidden pair of omissions. Pair P gives the greatest upper bound among these when gates 2 and 5 are omitted. The nominal first-six share of squared separation is between 0.001113251 and 0.001113253 per cent.

## A sufficient inequality that needs modification

For the alternative state with normalized coordinates \((0.4344542,1,1,-1,-1)\), the first coordinate is an exact decimal and the differential gain is −0.005. The same finite quadrature routine computes the common zero-change reference. The polynomial control array is separately evaluated at the identical parameters using interval de Casteljau recursions. At the alternative the signed loss is \(d-r+w^{\mathsf T}Aw+0.6\nu\). The exact rows are enclosed using interval Gram–Schmidt. The resulting polynomial loss lies between \(6.45228\,10^{-6}\) and \(6.45230\,10^{-6}\). The finite quadrature loss lies between \(1.12687\,10^{-5}\) and \(1.14820\,10^{-5}\). Thus the polynomial auxiliary inequality with its unmodified tolerance \(10^{-5}\) fails in this finite quadrature example. This is a statement about one sufficient inequality. The threshold-adjusted probability guarantee uses a separate comparison of Gaussian means.
