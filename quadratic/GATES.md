# Which sets of TEM gates suffice?

The experiment is the 2 m rise with the binary64 polynomial in model.npz.
A design retains a prespecified subset of the 20 coordinates. Each retained
gate keeps its original noise variance and the retained errors are independent.
The target is worst-case power at least 0.80 at size at most 0.05. A design
may use any test based on those gates. Reallocating acquisition time, changing
gate windows or selecting gates after observing data would change the experiment.

## Reproduction

Run from the directory containing model.npz. The first three commands require
only Python and NumPy. The last one uses the exploratory search dependencies
in the parent directory's requirements.txt.

~~~sh
python -B gate_design.py
python -B gate_subset.py
python -B gate_statistic.py
python -B gate_search.py
~~~

The outputs of gate_design.py, gate_subset.py and gate_search.py are recorded
in the corresponding JSON files. The proof requires the first two scripts.
The search is optional. Exact reproduction of the search in the reference
environment used one thread for OpenBLAS, MKL and OpenMP. BLAS and solver
versions can affect the choice of cuts and singular vectors.

## Gates 1 to 6 and the role of the nuisance parameters

The nominal comparison fixes every nuisance parameter at zero. Its squared
whitened separation is the sum of 20 squared mean differences. Gates 1 to 6
account for between 0.001113252058 and 0.001113252059 per cent of the sum.
For an admissible competing pair, use normalized null parameters
(0.941, -1, 1, -0.143, -1) and alternative parameters (1, 1, 0.72, -1, 1).
Normalization divides each of the four fractional changes by 0.10 and the
time shift in microseconds by 0.10. Gains are +0.005 and -0.005, respectively.
The separation is 9.29917521 over all gates, 9.04884566 in the first six and
2.14314063 in the last fourteen. Values here are rounded. Using the last
fourteen, the simple pair theorem gives an upper bound of 0.690859117222
on the best possible worst-case power. With all gates the main certificate
gives a lower bound of 0.8029141477. The gain in guaranteed power exceeds
11.2 percentage points. An early gate can distinguish nuisance effects even
when its response to a displacement alone is very small.

As a separate comparison, set all conductivity changes to zero under both
hypotheses and retain the full timing and gain ranges. Use the sum of
whitened coordinates 15, 16, 17 and 18, which has standard deviation 2.
The four conductivity axes contract with Bernstein weights
(1, 4, 6, 4, 1) / 16. The five remaining timing coefficients and the
adverse log-gain endpoints bound the null mean above by 2.419 and the
alternative mean below by 9.084. Reject above 5.71. The size is at most
0.049933371333 and the worst-case power is at least 0.954198324021.
This is a sufficient rule in the restricted experiment.

## Exclusions for the full nuisance box

Define B = {6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 19, 20}.
Two pairs suffice. Both use gains +0.005 and -0.005 under the null and
alternative. The parameters are normalized as above.

| Pair | Null | Alternative |
| --- | --- | --- |
| 1 | (1, -1, 1, -0.145, -0.539) | (0.861, 1, 0.780, -1, -1) |
| 2 | (1, -1, 1, -0.144, -0.620) | (0.868, 1, 0.778, -1, -1) |

For each j in B, pair 1 on all but gate j has separation less than
2.485388. The same holds on deleting the two gates in any of {1, 2},
{1, 5} and {2, 5}. Pair 2 covers deletion of {1, 3}. In all 17 cases,
the best worst-case power is less than 0.799696 by the simple pair bound.
Removing additional gates can only reduce a pair distance. The proof
takes rational enclosures of the log-gain endpoints, computes the mean
differences by exact contractions and encloses every squared component
before summing. See the exclusions field of gate_subset.json.

Consequently every successful design contains B. If it keeps gate 1 it
must keep 2 or 5. If it omits gate 1 it must keep 2, 3 and 5. This gives
three candidate minimal sets under inclusion. The next step proves all
three attainable.

## Attainability and optimality among the 15-gate designs

Each row adds gates to B. The power interval is for the best worst-case
power of the indicated set. Bounds are rounded outwards.

| Added | Reference separation | Null and alternative leaf counts | Power lower | Power upper |
| --- | ---: | --- | ---: | ---: |
| 1, 5 | 2.48865 | 9 and 16 | 0.800602809662 | 0.800608490465 |
| 1, 2 | 2.48725 | 15 and 12 | 0.800211343111 | 0.800217709049 |
| 2, 3, 5 | 2.48761 | 12 and 11 | 0.800312050068 | 0.800319411812 |

Each row uses its own seed vectors, origin and symmetric matrix from
gate_rules.json. All omitted columns of the seed vectors are zero. Exact
Gram-Schmidt orthonormalization preserves the zeros. Consequently the
statistics use only the prescribed coordinates. The upper bounds come
from the feasible pair stored in each row, evaluated on those coordinates.
The lower bounds use the full parameter domain and the method in PROOF.md.
The loss tolerance is 0.00001, the variance bound is 0.012 and the two
multipliers are 1.5 and 0.6. The threshold is 1.64486362695148 in all
three cases. In certificate.prepare the loss parameter D enters only the
alternative constant. The verifier adds the difference between the new
reference separation and the stored full-design D to this constant. It
then recomputes both complete Bernstein covers and the derivative bounds.

Any superset of a successful design can ignore extra outputs. Enumerating
the 128 choices for gates outside B and testing containment gives 56
successful subsets out of 1,048,576. The counts at sizes 15 through 20
are 2, 10, 19, 17, 7 and 1. No smaller set attains the target. The
15-gate design B plus {1, 5} is uniquely optimal among all designs of
that size. Its lower bound exceeds the upper bound for B plus {1, 2},
and all other 15-gate designs fail the target. The classification concerns
feasibility only at the specified noise model, rise and error rates.

## Using a stored rule

Gate IDs run from 1 through 20 in original gate order. Supply the whitened
log differences in the same order as the IDs passed to the function.
The functions support a batch of rows. This example uses a zero vector.

~~~python
from gate_statistic import select, score, reject
gates = [1, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 19, 20]
x = [0.0] * len(gates)
print(select(gates), score(x, gates), reject(x, gates))
~~~

select returns None on infeasible designs. For a design containing multiple
certified subsets it chooses the one with the largest stored lower bound
and ignores unused coordinates. This does not optimize how extra gates
are used. For a complete 20-gate observation the original statistic.py
has a stronger guarantee. Numeric evaluation is in binary64 arithmetic.
The proof describes a real-arithmetic statistic with the stored numeric
constants interpreted exactly.

## Exploratory construction of the three rules

The search starts at the stored full-design pair and fixes the opposing
gain endpoints. It fits the other five coordinates on each side by bounded
least squares on the retained gates. The local direction joins the fitted
means. It uses the same projected controls and gain weight of 65 as
search.py, replacing omitted coordinates by zero. For the two 15-gate
designs the transverse directions are the first three right singular
vectors. For the design omitting gate 1, orient the first four singular
vectors to have a positive second component. The transverse rows are the
first two and the normalized sum of the third and 0.8 times the fourth.
This choice was made after exploring transverse rotations to reduce the
variance of the correction. The three designs use the same cutting-plane
optimization and subsequent search for violated loss bounds. The proof
is independent of the exploratory choices and the convergence of the search.
