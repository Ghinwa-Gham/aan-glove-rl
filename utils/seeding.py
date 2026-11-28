"""Seeding helper. No global RNG anywhere in the project."""
import numpy as np


def make_rng(seed):
    return np.random.default_rng(seed)
