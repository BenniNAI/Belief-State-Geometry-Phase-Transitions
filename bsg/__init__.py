"""bsg: phase transitions in the learning of belief state geometry.

Modules
    processes  generating processes (Mess3, RRXOR, products with interactions, nonergodic mixtures)
    beliefs    sampling, exact Bayesian filtering, reference predictors, probe targets (torch)
    model      small transformer batched over an ensemble of seeds
    analysis   order parameters at each checkpoint (probes, KLs, dimensions, overlaps)
    unigram    is an early stage pure token-frequency guessing? (eval.unigram_stage)
    exact      exact noisy-product filter and the parts of the step from factored to Bayes (numpy)
    extras     fisher_split (by pair type and by pair), g_shortcut, noise and log-linear probes at every checkpoint (eval.extras)
    train      training script;  sweep  grids of runs;  plot / grid / summarize  figures and tables
"""
__version__ = "0.1.0"
