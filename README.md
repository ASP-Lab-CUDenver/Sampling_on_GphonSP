# Sampling sets on graphs from a graphon

Code for the numerical experiments of

> A. Parada-Mayorga and A. Ribeiro, "Sampling and Uniqueness Sets in Graphon Signal
> Processing," *IEEE Transactions on Signal Processing*, vol. 73, pp. 2480-2495, 2025.
> [doi:10.1109/TSP.2025.3577112](https://doi.org/10.1109/TSP.2025.3577112),
> [arXiv:2401.06279](https://arxiv.org/abs/2401.06279)

**If you use this code, please cite this paper** (see [Citation](#citation)).

The experiments ask whether a good sampling set found on a **small** graph can be
reused on **larger** graphs of the same graphon. Three ways of choosing the nodes
are compared by the error made when a bandlimited signal is reconstructed from
noisy samples:

| Name in code | Label in figures | Method |
|---|---|---|
| `anis` | Anis [12] | greedy method of Anis et al., run on every graph |
| `transfer` | Gphon-Alg | Algorithm 1: the set of the small graph, mapped to the larger one through [0, 1] |
| `random` | Random | nodes chosen uniformly at random |

## Getting started

```
pip install -r requirements.txt
python run_experiment.py bwm2 --sizes 100 200 300 400 --rate 0.1    # a few seconds
python run_experiment.py bwm2                                       # a few minutes
python plot_results.py results/FILE.npz --split                     # plot saved data again
python -m pytest tests
```

Each run writes a data file (`.npz`) and a figure (`.pdf`) to `results/`. Add
`--latex` for LaTeX fonts. `python run_experiment.py --help` lists all options.

## Files

```
run_experiment.py        run one experiment
plot_results.py          plot saved data
graphon_sampling/
    graphons.py          the graphons
    graphs.py            graphon -> adjacency matrix -> Laplacian
    sampling.py          the three sampling methods
    signals.py           test signals, noise, reconstruction
    experiments.py       settings (presets), main loop, files
    plotting.py          figure style
tests/                   automatic checks
CITATION.cff             citation data, read by GitHub
```

## One experiment, step by step

For each number of nodes N:

1. **Graph.** Integrate W(u,v) over each cell of the N x N equipartition of the unit
   square (GD1), scale the largest weight to 1, and symmetrise.
2. **Nodes.** Choose m = round(0.05 N) nodes with each method.
3. **Signals.** Draw a random unit-norm signal with bandwidth k in the basis of the
   Laplacian eigenvectors.
4. **Samples.** Read the signal at the chosen nodes and add noise (20 dB; see `awgn` in
   `signals.py` for the definition of the SNR).
5. **Reconstruction.** Least squares in the span of the first k eigenvectors, Eq. (33).
6. **Error.** Average ||x_rec - x|| / sqrt(N) over 50 signals and plot 20 log10 of it.

With noise on the edge weights (`edge-noise`), N is fixed and steps 1-6 are repeated for
10 independent noisy graphs at each SNR; the error is averaged over all of them
(`--graphs` changes the number). Algorithm 1 takes its sampling set from a noise-free
graph with N/2 nodes.

## Experiments

| Preset | Setting | Figures with this setting |
|---|---|---|
| `bwm1` | k = m | 6, 13 |
| `bwm2` | k = 0.9 m | 7, 10 |
| `bwm3` | k = 0.85 m | 8, 11 |
| `bwm4` | k = 0.9 m with an exponential tail | 9, 12 |
| `large` | BWM2 with N = 3000, 6000, 9000, 12000 | 14 |
| `edge-noise` | BWM2 with noise on the edge weights, SNR = 10, 15, 20, 25 dB | 15, 16 |

Figure numbers refer to the arXiv version. The default sizes are 500, 1000, 1500, 2000; use `--sizes 250 500 750 1000` for the
smaller graphs. Choose the graphon with `--graphon`:

| Name | W(u,v) |
|---|---|
| `sum` | (u + v) / 2 |
| `squares` | (u^2 + v^2) / 2 |
| `max` | 1 - max(u, v) |
| `minmax` | min(u, v) (1 - max(u, v)) |
| `sin100` | \|sin(100uv)\| |
| `sincos64` | \|sin(64uv)\|/2 + \|cos(64uv)\|/2 |
| `sincos10` | \|sin(10uv)\|/2 + \|cos(10uv)\|/2 |

`edge-noise` uses N = 1000 by default (use `--sizes 2000 2000 2000 2000` for other sizes). It
takes about 7 minutes per graphon; since the Anis method runs on every noisy graph,
N = 2000 and 3000 can take hours.

The preset `large` needs a machine with plenty of memory: one matrix with N = 12000
takes more than 1 GB.

## Citation

If you use this code, or parts of it, in your work, please cite:

```bibtex
@article{paradamayorga2025sampling,
  author  = {Parada-Mayorga, Alejandro and Ribeiro, Alejandro},
  title   = {Sampling and Uniqueness Sets in Graphon Signal Processing},
  journal = {IEEE Transactions on Signal Processing},
  volume  = {73},
  pages   = {2480--2495},
  year    = {2025},
  doi     = {10.1109/TSP.2025.3577112}
}
```

## Note on an earlier version

An earlier version of this code divided the averaged errors of some graphs more than
once. This was found with the help of Claude (Anthropic's AI assistant) and is corrected
here. It changed the level of the curves and their slope with respect to N. It did not
change the differences in dB between random sampling and the optimal and close-to-optimal
sampling sets, because at each N all methods were scaled by the same factor.
