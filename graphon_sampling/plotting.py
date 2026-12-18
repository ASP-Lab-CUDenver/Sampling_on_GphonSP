"""Figures in the style of the paper."""

from matplotlib import pyplot as plt

from .experiments import to_db

# Colours taken from the viridis palette.
STYLE = {
    "anis": dict(fmt="v-", linewidth=3, color="#fde725", label=r"$Anis~[12]$"),
    "transfer": dict(fmt="o--", linewidth=2, color="#3b528b", label=r"$Gphon-Alg$"),
    "random": dict(fmt="-", linewidth=3, color="#21918c", label=r"$Random$"),
}
GOLDEN_RATIO = 0.618


def use_latex():
    """Typeset all text with LaTeX, as in the paper (needs a LaTeX installation)."""
    plt.rcParams.update({"text.usetex": True, "font.family": "serif"})


def plot_errors(experiment, errors, methods=("anis", "transfer", "random")):
    """Plot the error in dB of the given methods and return the figure.

    The horizontal axis is the edge SNR for the experiment with noisy edges and
    the number of nodes N otherwise.
    """
    sweep_snr = experiment.edge_snr_db is not None
    x = experiment.edge_snr_db if sweep_snr else experiment.sizes
    percent = r"\%" if plt.rcParams["text.usetex"] else "%"
    title = f"Sampling rate: {100 * experiment.sampling_rate:.1f}{percent}"
    if sweep_snr:
        title += f", $N={experiment.sizes[0]}$"

    fig, ax = plt.subplots()
    for name in methods:
        if name in errors:
            style = dict(STYLE[name])
            ax.plot(x, to_db(errors[name]), style.pop("fmt"), **style)
    ax.set_title(title, fontsize=20)
    ax.set_xlabel(r"$SNR~[dB]$" if sweep_snr else "$N$", fontsize=20)
    ax.set_ylabel(r"MSE $[dB]$", fontsize=20)
    ax.tick_params(labelsize=20)
    ax.grid()
    ax.set_axisbelow(True)
    ax.set_box_aspect(GOLDEN_RATIO)
    ax.legend(prop={"size": 17})
    return fig
