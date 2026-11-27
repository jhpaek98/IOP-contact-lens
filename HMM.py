import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx

from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

INPUT_FILE = "state_sequences.xlsx"

N_STATES = 5
SLEEP_DURATION_MIN = 360

STATE_COLORS = {
    1: "#2E8CFF",
    2: "#E88EEE",
    3: "#F39800",
    4: "#138B00",
    5: "#FFDB54",
}

MIN_TRANSITION_PROB = 0.03
EDGE_WIDTH_SCALE = 6.0
EDGE_ALPHA = 0.30
NODE_SIZE = 1000

df = pd.read_excel(INPUT_FILE, sheet_name=0, index_col=0)

state_matrix = df.to_numpy()

if np.isnan(state_matrix.astype(float)).any():
    raise ValueError("State sequences contain missing values.")

if not np.all(np.isin(state_matrix, np.arange(1, N_STATES + 1))):
    raise ValueError("State labels must be integers from 1 to 5.")

state_matrix = state_matrix.astype(int)

n_subjects, n_windows = state_matrix.shape
subject_names = df.index.astype(str).tolist()

print(f"Number of subjects: {n_subjects}")
print(f"Number of windows: {n_windows}")


def calculate_occupancy(sequence):
    return np.array([
        np.mean(sequence == s) * 100
        for s in range(1, N_STATES + 1)
    ])


def calculate_transition_matrix(sequence):
    counts = np.zeros((N_STATES, N_STATES), dtype=float)

    for a, b in zip(sequence[:-1], sequence[1:]):
        counts[a - 1, b - 1] += 1

    P = np.zeros_like(counts)
    row_sums = counts.sum(axis=1)

    np.divide(
        counts,
        row_sums[:, None],
        out=P,
        where=row_sums[:, None] > 0
    )

    return P


occupancies = np.array([
    calculate_occupancy(seq)
    for seq in state_matrix
])

transition_matrices = np.array([
    calculate_transition_matrix(seq)
    for seq in state_matrix
])

cmap = ListedColormap([
    STATE_COLORS[i]
    for i in range(1, N_STATES + 1)
])

norm = BoundaryNorm(
    np.arange(0.5, N_STATES + 1.5, 1),
    cmap.N
)

fig, ax = plt.subplots(figsize=(14, 8))

ax.imshow(
    state_matrix,
    cmap=cmap,
    norm=norm,
    aspect="auto",
    interpolation="nearest",
    extent=[
        0,
        SLEEP_DURATION_MIN,
        n_subjects - 0.5,
        -0.5
    ]
)

ax.set_yticks(np.arange(n_subjects))
ax.set_yticklabels(subject_names, fontsize=12)
ax.set_xticks(np.arange(0, SLEEP_DURATION_MIN + 1, 50))

ax.set_xlabel(
    "Time after lying down (min)",
    fontsize=13
)

ax.set_title(
    "Individual HMM state timelines during 6-h sleep",
    fontsize=17,
    pad=14
)

ax.tick_params(axis="both", labelsize=12)

legend_handles = [
    Patch(
        facecolor=STATE_COLORS[s],
        edgecolor="black",
        linewidth=0.5,
        label=f"State {s}"
    )
    for s in range(1, N_STATES + 1)
]

ax.legend(
    handles=legend_handles,
    loc="upper center",
    bbox_to_anchor=(0.5, -0.10),
    ncol=5,
    frameon=False,
    fontsize=12
)

plt.tight_layout()

plt.savefig(
    "HMM_state_timelines.png",
    dpi=600,
    bbox_inches="tight"
)

plt.savefig(
    "HMM_state_timelines.pdf",
    bbox_inches="tight"
)

plt.show()


angles = np.deg2rad([90, 18, -54, -126, 162])

pos = {
    s: (
        np.cos(angles[s - 1]),
        np.sin(angles[s - 1])
    )
    for s in range(1, N_STATES + 1)
}


def draw_transition_network(
    ax,
    occupancy,
    transition_matrix,
    subject_label
):
    G = nx.DiGraph()

    for s in range(1, N_STATES + 1):
        G.add_node(s)

    for source in range(1, N_STATES + 1):
        for target in range(1, N_STATES + 1):

            if source == target:
                continue

            prob = transition_matrix[
                source - 1,
                target - 1
            ]

            if prob >= MIN_TRANSITION_PROB:
                G.add_edge(
                    source,
                    target,
                    weight=float(prob)
                )

    for source, target, data in G.edges(data=True):
        prob = data["weight"]
        edge_color = STATE_COLORS[source]

        width = max(
            0.5,
            prob * EDGE_WIDTH_SCALE
        )

        rad = 0.15 if source < target else -0.15

        nx.draw_networkx_edges(
            G,
            pos,
            edgelist=[(source, target)],
            ax=ax,
            edge_color=edge_color,
            width=width,
            alpha=EDGE_ALPHA,
            arrows=True,
            arrowstyle="-|>",
            arrowsize=13,
            node_size=NODE_SIZE,
            connectionstyle=f"arc3,rad={rad}",
            min_source_margin=5,
            min_target_margin=5
        )

    for s in range(1, N_STATES + 1):
        nx.draw_networkx_nodes(
            G,
            pos,
            nodelist=[s],
            node_color=[STATE_COLORS[s]],
            node_size=NODE_SIZE,
            edgecolors="black",
            linewidths=1.0,
            alpha=0.32,
            ax=ax
        )

    labels = {
        s: f"S{s}\n{occupancy[s-1]:.0f}%"
        for s in range(1, N_STATES + 1)
    }

    nx.draw_networkx_labels(
        G,
        pos,
        labels=labels,
        font_size=9,
        font_weight="bold",
        ax=ax
    )

    ax.set_title(
        subject_label,
        fontsize=12,
        fontweight="bold",
        pad=8
    )

    ax.set_xlim(-1.35, 1.35)
    ax.set_ylim(-1.30, 1.30)
    ax.set_aspect("equal")
    ax.axis("off")


ncols = 4
nrows = int(np.ceil(n_subjects / ncols))

fig, axes = plt.subplots(
    nrows,
    ncols,
    figsize=(16, 4.5 * nrows)
)

axes = np.asarray(axes).reshape(-1)

for i in range(n_subjects):
    draw_transition_network(
        ax=axes[i],
        occupancy=occupancies[i],
        transition_matrix=transition_matrices[i],
        subject_label=subject_names[i]
    )

for i in range(n_subjects, len(axes)):
    axes[i].axis("off")

fig.suptitle(
    "Individual HMM state-transition networks",
    fontsize=18,
    fontweight="bold",
    y=0.99
)

plt.tight_layout(rect=[0, 0, 1, 0.97])

plt.savefig(
    "HMM_transition_networks.png",
    dpi=600,
    bbox_inches="tight"
)

plt.savefig(
    "HMM_transition_networks.pdf",
    bbox_inches="tight"
)

plt.show()

print("State map and transition network figures saved.")
