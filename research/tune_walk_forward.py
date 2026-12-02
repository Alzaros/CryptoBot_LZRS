"""Ensemble strategy settings on BTC, 2015 -> 2026, with walk-forward
validation (settings picked on the past, measured on what follows).

    python -m research.tune_walk_forward
"""
import scripts.walk_forward as wf

wf.HORIZONS = {"short": [5, 10, 20, 50], "medium": [10, 20, 50, 100], "long": [20, 50, 100, 200],
               "very long": [50, 100, 200, 300]}
wf.TARGET_VOL = [None, 0.5, 0.8]
wf.THRESHOLD = [0.1, 0.2, 0.3]
wf.BUFFER = [0.0, 0.02, 0.05]

if __name__ == "__main__":
    import sys
    sys.argv += ["--coins", "BTC", "--source", "bitstamp", "--train", "36", "--test", "12"]
    wf.main()
