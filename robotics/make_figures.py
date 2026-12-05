"""Recreate the two report figures from archived episode counts."""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .experiment import CONDITIONS, ROOT

RESULTS = ROOT / "results"
METHODS = ["Fixed physics", "Centralized randomization", "Federated training"]
COLORS = ["#566777", "#087c81", "#aa5428"]
SCENARIOS = {
    "nominal": "Usual physics",
    "edge_heavy_slippery": "Boundary · heavy, slippery",
    "edge_light_grippy": "Boundary · light, grippy",
    "outside_very_heavy": "Very heavy cube",
    "outside_very_light": "Very light cube",
    "outside_low_gravity": "Weaker gravity",
    "outside_high_gravity": "Stronger gravity",
    "outside_very_slippery": "Very slippery surface",
    "outside_combo_hard": "Combined shift",
}


def figure_physics():
    with (RESULTS / "physics.csv").open() as stream:
        rates = {(row["scenario"], row["condition"]): 100 * int(row["successes"]) / int(row["episodes"])
                 for row in csv.DictReader(stream)}
    values = np.array([[rates[scenario, method] for method in CONDITIONS] for scenario in SCENARIOS])
    fig, ax = plt.subplots(figsize=(7.3, 4.6))
    ax.imshow(values, cmap="Blues", vmin=15, vmax=40, aspect="auto")
    ax.set_xticks(range(3), ["Fixed", "Central", "Federated"])
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(SCENARIOS)), SCENARIOS.values())
    ax.tick_params(length=0, pad=6)
    for (row, col), value in np.ndenumerate(values):
        ax.text(col, row, f"{value:g}%", ha="center", va="center", weight="bold",
                color="white" if value >= 30 else "#102634")
    for boundary in (0.5, 2.5):
        ax.axhline(boundary, color="white", lw=3)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title("Success across nine physics settings", loc="left", pad=16, weight="bold")
    fig.text(.02, -.015, "200 matched episodes per cell · one training seed per method", fontsize=10)
    return fig


def figure_height():
    with (RESULTS / "height_counts.csv").open() as stream:
        counts = {(r["condition"], r["height_group"]): (int(r["successes"]), int(r["episodes"]))
                  for r in csv.DictReader(stream)}
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for i, method in enumerate(CONDITIONS):
        groups = [counts[method, label] for label in ("Table level", "Up to 5 cm", "Above 5 cm")]
        bars = ax.bar(np.arange(3) + (i-1)*.24, [100*n/total for n, total in groups],
                      .22, label=METHODS[i], color=COLORS[i])
        ax.bar_label(bars, labels=[f"{n}/{total}" for n, total in groups], fontsize=8, padding=3)
    ax.set_xticks(range(3), ["Table level", "Up to 5 cm above", "Over 5 cm above"])
    ax.set_ylim(0, 108)
    ax.set_ylabel("Success (%)")
    ax.set_title("How often did the robot reach each target height?", loc="left", weight="bold", pad=16)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(.5, -.12), frameon=False)
    return fig


if __name__ == "__main__":
    folder = ROOT / "outputs/figures"
    folder.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.spines.right": False, "axes.spines.top": False})
    for name, figure in [("physics_settings", figure_physics()), ("target_height", figure_height())]:
        figure.tight_layout()
        for extension in ("png", "pdf"):
            figure.savefig(folder / f"{name}.{extension}", dpi=220, bbox_inches="tight", facecolor="white")
        plt.close(figure)
    print(f"Saved figures to {folder}")
