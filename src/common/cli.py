"""
argparse type helpers shared across training entry points.
"""

import argparse


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('true', '1', 'yes', 'y'):
        return True
    if v.lower() in ('false', '0', 'no', 'n'):
        return False
    raise argparse.ArgumentTypeError('Boolean value expected.')


def n_folds_type(v):
    f = float(v)
    if 0.0 < f < 1.0:
        return f      # holdout train ratio (e.g. 0.8 -> 80/20 split)
    return int(f)     # -1=LOOCV, >=2=StratifiedKFold
