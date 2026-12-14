# Optional cross-checks of the finite quadrature enclosure

These checks are separate from the main certificate. The four arb_ programs check independent formulations and specific direct-response bounds. They require NumPy and python-flint 0.9.0. The arithmetic budget check requires only standard Python. Place the programs beside quadrature.npz and run with assertions enabled and one BLAS thread. An alternative is to pass the path to the folder containing quadrature.npz to each of the four arb_ scripts as its positional argument.

~~~sh
python -B arb_timing.py
python -B arb_nodes.py
python -B arb_pairs.py
python -B arb_table.py
python -B arithmetic_bounds.py
~~~

The three arb_ programs use Arb real or complex balls at precision 192 bits. Binary64 quadrature constants are transferred exactly. These are checks of a frozen finite model. The programs neither evaluate the error of replacing continuous integrals by quadrature nor establish a bound on the differences between equipment and that model.

## Spline coefficients

The direct calculation of the timing coefficients uses component disks, polynomial de Boor evaluation, shifts and recurrences. The independent calculation in arb_timing.py instead starts with one active basis function of degree zero and uses the Cox–de Boor recurrence to recover the basis of degree five with the local argument represented by a power series. This series uses the logarithm of the shifted age factor directly. The pulse terms include an inverse power of the same factor. Weighted terms are summed as series before multiplication by the matrix of B-spline coefficients.

The comparison covers all 13 × 20 × 56 = 14,560 timing coefficients and 50 × 56 = 2800 coefficients of changes in the highest-order term at interior knots. The reference implementation found 140 possible knot crossings. Independent interval checks on the shifted log ages confirm 140 crossings and verify the sums of the upper weights for each gate and knot. All absolute discrepancies divided by the corresponding enclosure radius were below 0.01043 for the timing coefficients and 0.04837 for the jumps.

## Time-domain Green values

The second script regenerates both Green tensors and independently computes all 56 components at selected conductivity nodes using complex admittance recursion involving hyperbolic tangents. It subtracts the homogeneous-air interface reflection only after the complete reflection is known. The homogeneous kernel uses the incomplete gamma function expressed through the error function. This formulation uses no merged upper-layer fraction and no exponential lookup table. It shares the frozen quadrature nodes and weights.

The checked nodes include all 16 corners, the centre and three noncentral interior points for each of the two hypotheses, for a total of 2240 real comparisons. At each of these entries the independent interval is contained in the computed disk. The largest ratio of absolute difference to the stated radius is below 0.00498. The untested nodes and the continuous domains still require the main error calculation.

## Direct evaluation of feasible pairs

The third script uses the same admittance and homogeneous kernel checks at selected arbitrary conductivity values. For every shifted age it evaluates the logarithm, identifies the active knot interval, verifies strict inclusion and evaluates the B-spline basis there. It therefore uses neither a truncated timing expansion nor bounds on changes of branch. No interpolation is used in the conductivity variables. The Gaussian quantile is computed with the inverse error function. For the example of a loss exceeding its nominal tolerance, the polynomial calculation has four exact endpoint coordinates and one free Bernstein coordinate. Both lost and retained gate numbers are one-based.

The interval named bound_interval encloses the Gaussian power limit imposed by the specified feasible pair or by the specified centroid for a single linear threshold. Neither endpoint of this interval establishes attainability. The script verifies each distance against finite_pairs.json and checks that each Gaussian limit is below the corresponding reported ceiling. For the loss witness the 192-bit calculation gives a polynomial loss of approximately 0.00000645228917 and a finite quadrature loss of approximately 0.00001137535092. These two values straddle the sufficient tolerance of 0.00001.

## Checks of Table 1 and additional feasible pairs

The fourth script uses the same 192-bit admittance and B-spline functions. It varies the finite third-layer thickness with the prescribed rise, recomputes the nominal states, and forms the direct pair and weighted centroid differences for each of the ten primary displacements. The selected parameters in table_inputs/ are frozen decimal values from the reference search. At each rise the null gain is +0.005 and the alternative gain is −0.005. The centroid weights are divided by their exact sum. For the other cases the inputs are specified in arb_table.py, including the sign of the 2 per cent contrast, the construction with a 0.53 per cent gain range, and the more restrictive 0.5256 per cent upper example. The file arb_table.json gives the resulting distances and probability intervals. These are individual bounds for the given pairs or centroids, with the nominal column denoting simple-pair power.

## Arithmetic budgets

The standard-library script uses exact rational inequalities to check conservative allowances for the last rational reflection, dot products and exponential range reduction, followed by the node arithmetic and the five-dimensional coefficient transform. These algebraic bounds are conditional on the stated ordinary binary64 arithmetic assumptions. They do not inspect hardware, compiler options or linked libraries. The bound assumes exact-cosine nodes within 4 units of round-off in absolute value. The same bound holds for the half-shifts of those cosines. The row sum of errors in an unrounded Bernstein matrix constructed with perturbed shifts is at most (1+8u)^4 − 1, by expanding the products and using that the exact shifts are nonnegative and sum to one. The script adds multiplication and dot product errors. It gives conservative bounds below 2.58 × 10⁻¹³ for the normalized comparison at a grid node and 5.51 × 10⁻¹⁹ per residual coefficient. The main calculation uses 2 × 10⁻¹² and 3 × 10⁻¹⁸.
