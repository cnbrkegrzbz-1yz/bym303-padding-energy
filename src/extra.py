"""Blocks P and D of protocol addendum 3, measured by the unmodified code in experiment.py.

P is block A at batch 16; D is block C on Yelp. Only the block name and the data file differ.
"""
import json
import sys

import experiment

BASE = {"P": "A", "D": "C"}


def main():
    i = sys.argv.index("--block") + 1
    block = sys.argv[i]
    sys.argv[i] = BASE[block]
    if block == "D":
        experiment.MODELS = {m: (hub, "yelp_bert") for m, (hub, _) in experiment.MODELS.items()
                             if m in ("bert", "distilbert")}
    # experiment.main prints the record; rename its block on the way out.
    experiment.print = lambda text, **kw: print(rename(text, block), **kw)
    experiment.main()


def rename(text, block):
    assert text.startswith("RECORD ")
    return "RECORD " + json.dumps(json.loads(text[7:]) | {"block": block})


if __name__ == "__main__":
    main()
