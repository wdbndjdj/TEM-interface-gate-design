"""Inputs shared by training and independent verification of the four profiles."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "sweep" / "inputs"
OUT = ROOT / "results" / "sweep"
for folder in ("code", "quadratic", "finite"):
    sys.path.insert(0, str(ROOT / folder))

# (resistivities in ohm m, depths in m, upward displacement in m).
# 'B' here is the new shallow regime, not the archived alternative fit fixed4_B.
PROFILES = {
    "A": ((10.23, 176.45, 21.62, 6.91), (4., 20., 60.), 2.),
    "B": ((12., 120., 18., 4.), (4., 12., 30.), 1.),
    "C": ((12., 180., 30., 7.), (4., 25., 90.), 3.),
    "D": ((6., 200., 30., 4.), (4., 20., 60.), 2.),
}
ALL = tuple(range(1, 21))
LATE = ALL[6:]
DESIGN_I = tuple(i for i in ALL if i not in (2, 3, 4, 9, 18))


def thickness(key):
    return tuple(np.diff((0., *PROFILES[key][1])))


def save(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_bytes((json.dumps(obj, indent=2, allow_nan=False) + "\n").encode())


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(C, v):
    return hashlib.sha256(np.r_[C.ravel(), v].astype("<f8").tobytes()).hexdigest()


def quadrature(key):
    """Reuse fixed instrument constants, recomputing only rho, z, H for B-D."""
    from finite_check import read_inputs
    a, _, _ = read_inputs()
    if key != "A":
        file = INPUT / (key + ".npz")
        with np.load(file, allow_pickle=False) as z:
            for field in ("rho", "z", "H"):
                a[field] = z[field]
        assert np.array_equal(a["rho"], PROFILES[key][0])
    return a


def model(key):
    file = ROOT / "quadratic" / "model.npz" if key == "A" else INPUT / (key + ".npz")
    with np.load(file, allow_pickle=False) as z:
        C, v = z["C"], z["v"]
    assert C.shape == (2, 5, 5, 5, 5, 5, 20) and v.shape == (20,)
    assert np.isfinite(C).all() and np.all(v > 0)
    return C, v


def rebuild(key, freeze=False):
    """Recreate the tensor from the area solver; never change the reference A."""
    from forward import Square, MU
    from decision import Design, Problem, Spec
    rho, depth, rise = PROFILES[key]
    p = Problem(Spec(rho=rho, depth=depth), rise, Design())
    C, v = np.asarray(p.C), p.v
    s = Square()
    more = dict(rho=np.asarray(rho),
                H=np.array(MU*s.tx**2/(4*np.pi*np.sqrt(np.pi))*(MU/(4*rho[0]))**1.5),
                z=s.r[None, :]**2*MU/(4*s.knots[:, None]*rho[0]))
    if freeze and key != "A":
        INPUT.mkdir(exist_ok=True, parents=True)
        np.savez_compressed(INPUT / (key + ".npz"), C=C, v=v, **more)
    ref, w = model(key)
    a = quadrature(key)
    for name, val in more.items():
        np.testing.assert_allclose(val, a[name], rtol=5e-14, atol=0)
    assert np.max(abs(C - ref)) < 2e-6
    np.testing.assert_allclose(v, w, rtol=2e-14, atol=0)
    return dict(profile=key, exact_match=digest(C, v) == digest(ref, w),
                max_abs_control_difference=float(abs(C-ref).max()),
                frozen_sha256=digest(ref, w), rebuilt_sha256=digest(C, v))


def compare(key):
    """Full S6 comparison with profile-specific thicknesses and explicit budgets."""
    from fractions import Fraction as F
    import finite_check as fc
    import arithmetic_bounds
    a = quadrature(key)
    C, v = model(key)
    top, middle, bottom = thickness(key)
    rise = PROFILES[key][-1]
    ext = key != "A"
    # Integral thicknesses and displacements are exactly representable.
    assert all(x == int(x) and x > 0 for x in (top, middle, bottom, rise))
    assert bottom > rise
    assert all(np.isfinite(x).all() for x in a.values())
    assert np.all(a["rho"] > 0) and np.all(a["z"] > 0) and a["H"] > 0
    assert np.exp(.25) < 1.29
    with np.errstate(all="raise"):
        r = dict(profile=key, model_sha256=digest(C, v), instrument_sha256=fc.QUAD,
                 rho=a['rho'].tolist(), thickness=[top, middle, bottom],
                 rise=rise, budget=arithmetic_bounds.budget(ext),
                 polynomial=fc.check_transform(C, v, F(1, 4) if ext else F(22, 100)),
                 lebesgue=fc.check_lebesgue(), cases=[])
        m, end, extra = fc.timing(a)
        r["crossing_count"] = len(extra[1])
        setup = fc.inputs(a, top)
        for side in (0, 1):
            t, eg = fc.nodes(a, setup, side, middle, bottom, rise)
            if not side:
                D, dh = fc.reference(m, t, eg)
            r["cases"].append(fc.assess(a, C, v, side, m, end, extra, t, eg, D, dh, ext))
    return r
