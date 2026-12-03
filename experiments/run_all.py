"""Run every experiment and write results/*.csv, results/*.md and results/figs/*.png.

    python -m experiments.run_all          # about a minute on a laptop
"""
import logging
import time

from . import algorithm1, deployment, recovery, serving, synthesis

logging.disable(logging.WARNING)   # "no coverage -> BS" notices of the drift runs


def main():
    t0 = time.time()
    serving.main()
    algorithm1.episode()
    algorithm1.a1()
    algorithm1.a2()
    deployment.main()
    synthesis.main()
    for f in recovery.ALL.values():
        f()
    print("done in %.1f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
