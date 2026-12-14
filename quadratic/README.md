# Reproducing the four-coordinate quadratic TEM test

The stored model uses four independent conductivity changes of up to 10%,
a timing change of up to 0.10 microseconds and a 0.5% relative gain half-range.
The interface rises 2 m under the alternative. The 20 whitened differential
log observations have independent standard normal errors. The proof applies
to the entire numerical tensor-polynomial experiment. A statement about any
other forward map requires a separate error bound.

## Commands

Run these in this directory. Python 3 and NumPy suffice for the first two
commands. The regeneration and search commands additionally require the
dependencies of the adjacent research code, including SciPy and libdlf.
The programs locate decision.py in ../code or on PYTHONPATH.

~~~sh
python certificate.py
python statistic.py
python certificate.py --from-source
python search.py
python search.py --frozen-pair
~~~

* certificate.py reads witness.json and model.npz, then checks continuous
  Bernstein bounds and distributional inequalities with outward rounding,
  integer arithmetic and rational series. Its recorded output is
  certificate.json. The ordinary numerical model uses the exact binary64
  arrays C and v. The SHA-256 input concatenates their flattened little-endian
  binary64 values in this order.
* statistic.py provides score(x), threshold(delta0) and reject(x, delta0).
  Its command-line example evaluates noiseless means and prints the expected
  scores. For observed data x must be the 20 whitened differential log
  observations. The forward mean convention is
  W @ (log(response[inds]) - log(reference[inds])) + b*v, with the same
  reference, indices and whitening as decision.Problem. If the measured
  response already includes the gain, omit the extra b*v term.
* The --from-source option rebuilds the coefficients using
  Problem(field_spec(), 2.0, Design()) and repeats the full check. The
  recorded regenerated.json has the same model hash as certificate.json.
  Changes in floating-point libraries may change this hash. A successful
  new verification then pertains to the regenerated polynomial.
* search.py reconstructs the heuristic choice of quadratic coefficients
  and reports a candidate, training history and comparison with the
  published witness. The full run first fits a feasible pair from 50
  deterministic starts. The --frozen-pair option skips this fit and uses
  the recorded normalized pair and coefficients. search.json is the full
  run, which recovered all witness fields exactly in the reference environment.
  For a closer replay set OPENBLAS_NUM_THREADS, MKL_NUM_THREADS and
  OMP_NUM_THREADS to 1. Different software builds can choose different
  linear-programming cuts or singular vectors. No search output is required
  to validate the fixed witness.

## Why a quadratic correction

The direction u joins two nearly indistinguishable feasible means. Projection
along u is powerful for that pair. At distant nuisance settings the response
curvature changes the projection enough to damage a single linear test.
Three leading transverse directions account for much of this variation.
The symmetric quadratic term estimates the shift in the projected mean from
these transverse coordinates. Its noise bias is removed by adding tr(A).
The conditional distribution argument in PROOF.md accounts for its remaining
variance without treating that term as Gaussian.

## How the witness was selected

1. Use the nearest pair found by bounded least squares to define the
   direction u. During training, center the two log-gain endpoints around
   zero. Restore the common log-gain shift when storing the null origin.
2. Project both sets of whitened Bernstein controls, each referenced to its
   own selected endpoint mean, onto the orthogonal complement of u. Append
   65 times the projected full log-gain span as an additional row. Take the
   leading three right singular vectors. The weight and rank were numerical
   design choices. The certificate needs only the resulting fixed rows.
3. Start from a tensor grid containing the five Lobatto points in each of
   the five normalized variables and the corresponding coordinate of the
   selected pair. Include both gain endpoints. For each fixed training mean
   the loss in equation (1) of PROOF.md is convex in A. Minimize the sum of
   two nonnegative worst-loss slacks by repeatedly adding tangent-plane cuts
   at the most violating grid points and solving a linear program.
4. Build floating-point degree-eight loss controls and subdivide near the
   largest controls. Refine candidates by bounded local optimization. Add
   the suggested points to the training sets and solve again. The stored
   history uses gain coordinate 0 at the chosen endpoint and 1 at the
   opposite endpoint. The verifier always orders gain from low to high.
5. Freeze the selected rows, origin and quadratic matrix. Run the separate
   certificate with a fixed separation of 2.49695 and two loss budgets of
   0.00001. All inequalities are checked anew, independently of training.

The guaranteed power interval in this experiment is
[0.8029141477, 0.802919785]. The conditional lower bound for a uniform
whitened mean error of 0.005 is 0.8001273973. The latter uses an increased
threshold and requires a separate uniform bound. See PROOF.md for details. The finite quadrature result uses the stronger uniform radius 0.00025 verified in [the finite comparison](../finite/THEORY.md). The default command in gates.py at the root uses that radius.

