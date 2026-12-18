"""Sampling sets on graphs drawn from a graphon.

Code for the numerical experiments of
    A. Parada-Mayorga and A. Ribeiro, "Sampling and Uniqueness Sets in
    Graphon Signal Processing", IEEE Transactions on Signal Processing,
    vol. 73, pp. 2480-2495, 2025. doi:10.1109/TSP.2025.3577112
If you use this code, please cite this paper.

Modules
-------
graphons     the graphons W(u, v) used in the experiments
graphs       graphon -> adjacency matrix (equipartition, "GD1") -> Laplacian
sampling     the three sampling methods: Anis et al., Algorithm 1, uniform random
signals      bandlimited signals, additive noise, least-squares reconstruction
experiments  experiment settings, the main loop, saving and loading results
plotting     figures in the style of the paper
"""
