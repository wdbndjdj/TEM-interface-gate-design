"""Reproduce the regime and covariance extensions of the TEM gate study.

Run from any directory. The proof is independent of numerical search success.
No network, inputs from other projects, calendar assignments or labelled events.
"""
import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMBA_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from time import perf_counter
from sweep.models import ALL, DESIGN_I, INPUT, LATE, OUT, PROFILES, ROOT, compare, load, rebuild, save
from sweep.correlation import prepare
from sweep.report import TOKENS, check, summarize


def batch(function, seq, jobs):
    """Parallelism is confined to one stage; each child is single-threaded."""
    if jobs == 1:
        return [function(a) for a in seq]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        return list(pool.map(function, seq))


def uniform(key):
    t = perf_counter()
    r = compare(key)
    if key == "A":
        src = load(ROOT/"results"/"finite_check.json")
        assert r["model_sha256"] == src["model_sha256"]
        for i, x in enumerate(r["cases"]):
            assert x["delta"] < .00025
            assert max(abs(a-b) for a, b in zip(x["upper_by_gate"],
                      src["cases"][i]["upper_by_gate"])) < 1e-10
        # All subsequent transfers must use the bounds actually verified.
        for i, x in enumerate(r["cases"]):
            src["cases"][i] = x
        save(ROOT/"results"/"finite_check.json", src)
    else:
        save(OUT/f"uniform_{key}.json", r)
    print("Uniform comparison", key, [x["delta"] for x in r["cases"]],
          "seconds", round(perf_counter()-t, 1), flush=True)


def certify(name):
    from sweep.verify import proof
    r = proof(name)
    print("Verified", name, "finite interval", r["quadratic"]["finite"]["power_lower"],
          r["finite"]["all_test"]["power_upper"], flush=True)


def refit(name):
    """Replay proposal generation on frozen inputs. Never overwrite a rule."""
    from sweep.design import train_case
    rec = load(INPUT/(name+".json"))
    key, noise, tag = name.split("-")
    x = train_case(key, noise, tag, rec["gates"])
    print("Proposal", name, "exact replay:", x == rec, flush=True)
    return dict(name=name, matches_frozen=x == rec, training=x["training"],
                linear_margin=x["linear"]["search_margin"])


def redesign(jobs):
    from sweep.design import screen
    tensors = batch(rebuild, list(PROFILES), jobs)
    screens = {}
    for name in ("ar", "emp", "four"):
        r = screen("emp" if name == "four" else name, size=4 if name == "four" else 15)
        screens[name] = dict(matches_frozen=r == load(INPUT/f"rank_{name}.json"),
                             leading_gates=r["top"][0]["gates"], searches=r["searched"])
    new = batch(refit, TOKENS, jobs)
    save(OUT/"search_replay.json", dict(tensors=tensors, screening=screens, proposals=new))


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    modes = arg.add_mutually_exclusive_group()
    modes.add_argument("--check-only", action="store_true", help="Read and check the distributed tables.")
    modes.add_argument("--plot-only", action="store_true", help="Draw Fig. 6 from the verified tables.")
    modes.add_argument("--proofs", action="store_true", help="Verify rules using stored uniform forward bounds.")
    modes.add_argument("--full", action="store_true", help="Also regenerate models and replay all proposal searches.")
    arg.add_argument("--workers", type=int, choices=range(1, 5), default=1, help="1-4 single-threaded workers.")
    args = arg.parse_args()
    if not __debug__:
        raise ValueError("Do not run numerical proofs with -O")
    start = perf_counter()
    if args.check_only:
        check()
        return
    from sweep.plot import draw
    if args.plot_only:
        print(draw())
        return
    from sweep.checks import forward_checks, noise_checks
    from sweep.ranking import rankings
    print("Reference archive:", prepare()["used_R"], flush=True)
    if args.full:
        redesign(args.workers)
    if not args.proofs:
        batch(uniform, list(PROFILES), args.workers)
    batch(certify, TOKENS, args.workers)
    rankings("ar")
    rankings("emp")
    rankings("emp", four=True)
    noise_checks()
    forward_checks(wire=not args.proofs)
    regimes, noise = summarize()
    draw()
    check()
    print(json.dumps(dict(regimes=regimes[:4], covariances=noise[:3]), indent=2))
    print("Completed regime sweep in", round(perf_counter()-start, 1), "seconds.")


if __name__ == "__main__":
    main()
