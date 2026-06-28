import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch

from CloMu import MutationModel  # noqa: F401 - needed by torch.load pickle


DATASETS = {
    "breast": {
        "model": Path("Models/realData/savedModel_breast.pt"),
        "names": Path("data/realData/breastCancermutationNames.npy"),
        "top_n": 30,
    },
    "aml": {
        "model": Path("Models/realData/savedModel_AML.pt"),
        "names": Path("data/realData/categoryNames.npy"),
        "top_n": 22,
    },
}


def load_model(path):
    model = torch.load(path, map_location="cpu")
    model.eval()
    return model


def mutation_count(model):
    params = list(model.parameters())
    return params[3].shape[0]


def mutation_names(path, count):
    names = np.load(path, allow_pickle=True)[:count].astype(str)
    if len(names) != count:
        raise ValueError(f"{path} has {len(names)} names, expected {count}")
    return names


def predict_all(model):
    count = mutation_count(model)
    identity = torch.eye(count)
    empty = torch.zeros((1, count))

    with torch.no_grad():
        pred, _ = model(identity)
        pred_empty, _ = model(empty)

    pred_np = pred.numpy()

    flat_prob = torch.softmax(pred.reshape((1, -1)), dim=1).reshape(pred.shape).numpy()
    fitness = flat_prob.sum(axis=1)

    relative = torch.softmax(pred, dim=1).numpy()
    relative_adjusted = relative.copy()
    for col in range(relative_adjusted.shape[1]):
        relative_adjusted[:, col] = relative_adjusted[:, col] / np.mean(relative_adjusted[:, col])
    relative_adjusted = np.log(relative_adjusted)

    absolute = pred_np.copy()
    empty_np = pred_empty.numpy()
    for col in range(absolute.shape[1]):
        absolute[:, col] = absolute[:, col] - empty_np[0, col]
    np.fill_diagonal(absolute, 0)

    return fitness, relative_adjusted, absolute


def write_csvs(dataset, names, fitness, relative, absolute, out_dir):
    pd.DataFrame({"mutation": names, "fitness_score": fitness}).sort_values(
        "fitness_score", ascending=False
    ).to_csv(out_dir / f"{dataset}_fitness.csv", index=False)

    pd.DataFrame(relative, index=names, columns=names).to_csv(
        out_dir / f"{dataset}_causality_relative.csv", index_label="causes"
    )
    pd.DataFrame(absolute, index=names, columns=names).to_csv(
        out_dir / f"{dataset}_causality_absolute.csv", index_label="causes"
    )


def top_edges(matrix, names, n=12):
    data = matrix.copy()
    np.fill_diagonal(data, -np.inf)
    flat_order = np.argsort(data.ravel())[::-1]
    edges = []
    for flat_idx in flat_order:
        row, col = np.unravel_index(flat_idx, data.shape)
        value = data[row, col]
        if not np.isfinite(value):
            continue
        edges.append({"source": names[row], "target": names[col], "score": float(value)})
        if len(edges) == n:
            break
    return edges


def per_mutation_best_targets(matrix, names):
    data = matrix.copy()
    np.fill_diagonal(data, -np.inf)
    rows = []
    for row in range(data.shape[0]):
        col = int(np.argmax(data[row]))
        rows.append(
            {
                "source": names[row],
                "target": names[col],
                "score": float(data[row, col]),
                "outgoing_sum": float(np.sum(np.maximum(data[row], 0))),
            }
        )
    return sorted(rows, key=lambda item: item["outgoing_sum"], reverse=True)


def plot_fitness(dataset, names, fitness, out_dir, top_n):
    order = np.argsort(fitness)[::-1][:top_n]
    fig_height = max(6, top_n * 0.28)
    plt.figure(figsize=(9, fig_height))
    sns.barplot(x=fitness[order], y=names[order], color="#397367")
    plt.xlabel("Fitness score")
    plt.ylabel("")
    plt.title(f"{dataset.title()} mutation fitness ranking")
    plt.tight_layout()
    plt.savefig(out_dir / f"{dataset}_fitness_barplot.png", dpi=220)
    plt.close()


def plot_relative_heatmap(dataset, names, relative, fitness, out_dir, top_n):
    effect = np.sum(np.abs(relative), axis=1) + np.sum(np.abs(relative), axis=0)
    order = np.argsort(effect)[::-1][:top_n]
    data = pd.DataFrame(relative[np.ix_(order, order)], index=names[order], columns=names[order])
    plt.figure(figsize=(11, 9))
    sns.heatmap(data, cmap="vlag", center=0, linewidths=0.1, cbar_kws={"label": "log relative causality"})
    plt.xlabel("Later / promoted mutation")
    plt.ylabel("Earlier / conditioning mutation")
    plt.title(f"{dataset.title()} relative causality among strongest mutations")
    plt.tight_layout()
    plt.savefig(out_dir / f"{dataset}_causality_heatmap.png", dpi=220)
    plt.close()


def summarize(dataset, names, fitness, relative, absolute):
    fitness_order = np.argsort(fitness)[::-1]
    rel_rows = per_mutation_best_targets(relative, names)
    abs_rows = per_mutation_best_targets(absolute, names)
    rel_top_sources = rel_rows[:10]
    abs_top_sources = abs_rows[:10]
    rel_edges = top_edges(relative, names)
    abs_edges = top_edges(absolute, names)

    rel_pairs = {(edge["source"], edge["target"]) for edge in rel_edges}
    abs_pairs = {(edge["source"], edge["target"]) for edge in abs_edges}

    return {
        "dataset": dataset,
        "mutation_count": int(len(names)),
        "top_fitness": [
            {"mutation": names[idx], "fitness_score": float(fitness[idx])}
            for idx in fitness_order[:15]
        ],
        "lowest_fitness": [
            {"mutation": names[idx], "fitness_score": float(fitness[idx])}
            for idx in fitness_order[-10:][::-1]
        ],
        "relative_top_sources_by_positive_outgoing_sum": rel_top_sources,
        "absolute_top_sources_by_positive_outgoing_sum": abs_top_sources,
        "relative_top_edges": rel_edges,
        "absolute_top_edges": abs_edges,
        "top_edge_overlap": sorted([f"{a}->{b}" for a, b in rel_pairs & abs_pairs]),
    }


def main():
    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)
    summaries = {}

    for dataset, spec in DATASETS.items():
        model = load_model(spec["model"])
        count = mutation_count(model)
        names = mutation_names(spec["names"], count)
        fitness, relative, absolute = predict_all(model)

        write_csvs(dataset, names, fitness, relative, absolute, out_dir)
        plot_fitness(dataset, names, fitness, out_dir, spec["top_n"])
        plot_relative_heatmap(dataset, names, relative, fitness, out_dir, spec["top_n"])
        summaries[dataset] = summarize(dataset, names, fitness, relative, absolute)

    with (out_dir / "analysis_summary.json").open("w") as handle:
        json.dump(summaries, handle, indent=2)

    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
