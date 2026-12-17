"""Run pychopper as LAMP needs it. Executed by the Python pychopper is installed in, so it imports nothing from LAMP.

- The random sampling of pychopper's cutoff tuning is seeded, so the same reads give the same result.
- pychopper's record count looks for "\\n+\\n" and finds none in FASTQ whose '+' lines repeat the read name (fastq-dump
  output); it then tunes on every read and processes one read per batch. Such files are counted by lines instead.
  Other files keep pychopper's own count, which the tuning sample depends on.
- The PDF report is not made: LAMP does not use it, and its plotting fails with pandas >= 3 (pychopper 2.7.10).
"""

import sys


def main() -> None:
    import numpy

    numpy.random.seed(0)
    import pychopper.scripts.pychopper as cli
    import pychopper.utils as utils

    count = utils.count_fastq_records

    def count_records(fname, size=128000000, opener=open):
        records = count(fname, size=size, opener=opener)
        if records == 0:
            with opener(fname, "r") as handle:
                records = sum(1 for _ in handle) // 4
        return records

    utils.count_fastq_records = count_records
    cli._plot_stats = lambda *args, **kwargs: None
    sys.argv[0] = "pychopper"
    cli.main()


if __name__ == "__main__":
    main()
