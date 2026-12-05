"""Graphs and comparison report for the aligned experiment:
CPU FP32 (historical reference) vs GPU FP32 vs GPU FP16 AMP.

    python plot_aligned.py                          # newest full FP32 and AMP runs
    python plot_aligned.py --fp32-run <run_id> --amp-run <run_id>

Reads  results/{training_logs,test_evaluations,configs}
Writes graphs/aligned_01..08_*.png and
       results/reports/comparison_report_<stamp>.md
       results/reports/comparison_table_<stamp>.csv
CPU numbers come from config.CPU_REFERENCE / CPU_REFERENCE_EPOCHS (Aditya's run).
"""

import argparse
import glob
import json
import os
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import config

# Fixed colour per entity (checked for colour-blind separation). Text stays neutral.
COLORS = {"CPU": "#00b894", "FP32": "#257de0", "AMP_FP16": "#f47230"}
LABELS = {"CPU": "CPU FP32 (reference)", "FP32": "GPU FP32", "AMP_FP16": "GPU FP16 AMP"}
STYLE = {"CPU": "--", "FP32": "-", "AMP_FP16": "-"}
MARK = {"CPU": "s", "FP32": "o", "AMP_FP16": "^"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e5e5e5"
plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "font.size": 10,
    "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "xtick.color": MUTED, "ytick.color": MUTED, "legend.frameon": False,
})


def find_run(root, precision, run_id=None):
    cfgs = sorted(glob.glob(os.path.join(root, "configs", "aligned_*_config.json")))
    runs = []
    for p in cfgs:
        c = json.load(open(p))
        if c["precision"] == precision and "summary" in c and not c.get("smoke_test"):
            runs.append(c)
    if run_id:
        runs = [c for c in runs if c["run_id"] == run_id]
    if not runs:
        raise SystemExit(f"No finished {precision} run found in {root}/configs "
                         f"(smoke runs are ignored). Run train_aligned.py first.")
    c = runs[-1]                                     # newest by timestamped name
    ep = pd.read_csv(c["outputs"]["epoch_csv"] if os.path.exists(c["outputs"]["epoch_csv"])
                     else os.path.join(root, "training_logs", f"{c['run_id']}_epochs.csv"))
    te = pd.read_csv(os.path.join(root, "test_evaluations", f"{c['run_id']}_test.csv")).iloc[0]
    return c, ep, te


def cpu_frame():
    cols = ["epoch", "train_loss", "train_acc_pct", "epoch_train_time_s",
            "train_throughput_img_s", "val_loss", "val_acc_pct"]
    return pd.DataFrame(config.CPU_REFERENCE_EPOCHS, columns=cols)


def save(fig, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("saved", path)
    return path


def line_chart(frames, col, ylabel, title, out_dir, fname, logy=False, best=None):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for key, df in frames.items():
        ax.plot(df["epoch"], df[col], STYLE[key], marker=MARK[key], markersize=6,
                linewidth=2, color=COLORS[key], label=LABELS[key])
        if best and key in best:                     # ring the selected checkpoint epoch
            e = best[key]
            y = df.loc[df["epoch"] == e, col].iloc[0]
            ax.plot([e], [y], "o", markersize=13, markerfacecolor="none",
                    markeredgecolor=COLORS[key], markeredgewidth=2)
        if logy:                                     # end labels only where lines are far apart
            last = df.iloc[-1]
            v = last[col]
            ax.annotate(f"{v:,.0f}" if v >= 100 else f"{v:.1f}", (last["epoch"], v),
                        xytext=(6, 0), textcoords="offset points", va="center",
                        fontsize=8, color=TEXT)
    if logy:
        ax.set_yscale("log")
    ax.set_xticks(range(1, int(max(df["epoch"].max() for df in frames.values())) + 1))
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left")
    ax.legend(loc="best")
    return save(fig, out_dir, fname)


def bar_chart(names, values, colors, ylabel, title, out_dir, fname, fmt, subtitle=None,
              ylim=None):
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    bars = ax.bar(names, values, color=colors, width=0.55, edgecolor="white", linewidth=2)
    for b, v in zip(bars, values):
        ax.annotate(fmt.format(v), (b.get_x() + b.get_width() / 2, b.get_height()),
                    xytext=(0, 4), textcoords="offset points", ha="center",
                    fontsize=9, fontweight="bold", color=TEXT)
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", pad=18 if subtitle else 6)
    if subtitle:
        ax.text(0, 1.015, subtitle, transform=ax.transAxes, color=MUTED, fontsize=8, va="bottom")
    return save(fig, out_dir, fname)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=config.ALIGNED_RESULTS_DIR)
    ap.add_argument("--fp32-run", default=None)
    ap.add_argument("--amp-run", default=None)
    a = ap.parse_args()
    root = a.results_dir
    gdir = (config.ALIGNED_GRAPHS_DIR if os.path.abspath(root) == os.path.abspath(config.ALIGNED_RESULTS_DIR)
            else os.path.join(root, "graphs"))
    rdir = os.path.join(root, "reports")

    c32, e32, t32 = find_run(root, "FP32", a.fp32_run)
    c16, e16, t16 = find_run(root, "AMP_FP16", a.amp_run)
    cpu = cpu_frame()
    ref = config.CPU_REFERENCE
    frames = {"CPU": cpu, "FP32": e32, "AMP_FP16": e16}
    best = {"CPU": ref["best_val_epoch"], "FP32": int(t32["best_epoch"]),
            "AMP_FP16": int(t16["best_epoch"])}

    line_chart(frames, "train_loss", "Training loss (sample-weighted)",
               "1. Training loss by epoch", gdir, "aligned_01_training_loss.png")
    line_chart(frames, "val_loss", "Validation loss (5,000 images)",
               "2. Validation loss by epoch (ring = selected checkpoint)", gdir,
               "aligned_02_validation_loss.png", best=best)
    line_chart(frames, "train_acc_pct", "Training accuracy (%)",
               "3. Training accuracy by epoch", gdir, "aligned_03_training_accuracy.png")
    line_chart(frames, "val_acc_pct", "Validation accuracy (%)",
               "4. Validation accuracy by epoch (ring = selected checkpoint)", gdir,
               "aligned_04_validation_accuracy.png", best=best)
    line_chart(frames, "epoch_train_time_s", "Epoch training time (s, log scale)",
               "5. Epoch training time (45,000 images)", gdir,
               "aligned_05_epoch_training_time.png", logy=True)
    line_chart(frames, "train_throughput_img_s", "Training images / second (log scale)",
               "6. Training throughput = 45,000 / epoch time", gdir,
               "aligned_06_training_throughput.png", logy=True)

    # 7. memory: GPU only (the CPU run did not measure memory)
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    x = [0, 1]
    w = 0.36
    alloc = [e32["peak_mem_allocated_mb"].max(), e16["peak_mem_allocated_mb"].max()]
    resv = [e32["peak_mem_reserved_mb"].max(), e16["peak_mem_reserved_mb"].max()]
    for off, vals, hatch, lab in [(-w / 2, alloc, "", "Peak allocated (tensors in use)"),
                                  (w / 2, resv, "//", "Peak reserved (held by PyTorch's cache)")]:
        bars = ax.bar([i + off for i in x], vals, w, color=[COLORS["FP32"], COLORS["AMP_FP16"]],
                      hatch=hatch, edgecolor="white", linewidth=2, label=lab)
        for b, v in zip(bars, vals):
            ax.annotate(f"{v:.0f} MB", (b.get_x() + b.get_width() / 2, v), xytext=(0, 4),
                        textcoords="offset points", ha="center", fontsize=8, color=TEXT)
    ax.set_xticks(x, [LABELS["FP32"], LABELS["AMP_FP16"]])
    ax.set_ylabel("GPU memory during training (MB)")
    ax.set_title("7. Peak GPU memory: allocated vs reserved", loc="left")
    ax.legend(loc="upper right", fontsize=8)
    save(fig, gdir, "aligned_07_peak_gpu_memory.png")

    # 8. final test accuracy
    accs = [ref["test_acc_pct"], float(t32["test_acc_pct"]), float(t16["test_acc_pct"])]
    bar_chart([LABELS["CPU"], LABELS["FP32"], LABELS["AMP_FP16"]], accs,
              [COLORS["CPU"], COLORS["FP32"], COLORS["AMP_FP16"]], "Test accuracy (%)",
              "8. Final test accuracy (best-validation checkpoint, 10,000 images)",
              gdir, "aligned_08_final_test_accuracy.png", "{:.2f}%",
              subtitle="Each bar: one run, test set evaluated once after training",
              ylim=(0, 100))

    # ---------------------------------------------------------- report
    def row(name, best_ep, bvl, bva, tl, ta, tc, ti, tt, tth, mean_t, mean_thr, tot, pa, pr):
        return {"experiment": name, "best_val_epoch": best_ep, "best_val_loss": bvl,
                "best_val_acc_pct": bva, "test_loss": tl, "test_acc_pct": ta,
                "test_correct": tc, "test_images": ti, "test_eval_time_s": tt,
                "test_throughput_img_s": tth, "mean_epoch_train_time_s": mean_t,
                "mean_train_throughput_img_s": mean_thr, "total_train_time_s": tot,
                "peak_gpu_mem_allocated_mb": pa, "peak_gpu_mem_reserved_mb": pr}

    rows = [row(LABELS["CPU"], ref["best_val_epoch"], ref["best_val_loss"], ref["best_val_acc_pct"],
                ref["test_loss"], ref["test_acc_pct"], ref["test_correct"], ref["test_images"],
                ref["test_eval_time_s"], ref["test_img_s"], cpu["epoch_train_time_s"].mean(),
                cpu["train_throughput_img_s"].mean(), cpu["epoch_train_time_s"].sum(), None, None)]
    for key, c, e, t in [("FP32", c32, e32, t32), ("AMP_FP16", c16, e16, t16)]:
        rows.append(row(LABELS[key], int(t["best_epoch"]), float(t["best_val_loss"]),
                        float(t["best_val_acc_pct"]), float(t["test_loss"]), float(t["test_acc_pct"]),
                        int(t["test_correct"]), int(t["test_images"]), float(t["test_eval_time_s"]),
                        float(t["test_throughput_img_s"]), e["epoch_train_time_s"].mean(),
                        e["train_throughput_img_s"].mean(), e["epoch_train_time_s"].sum(),
                        e["peak_mem_allocated_mb"].max(), e["peak_mem_reserved_mb"].max()))
    table = pd.DataFrame(rows)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(rdir, exist_ok=True)
    table.to_csv(os.path.join(rdir, f"comparison_table_{stamp}.csv"), index=False)

    cpu_t, g32_t, g16_t = (r["mean_epoch_train_time_s"] for r in rows)
    cpu_thr, g32_thr, g16_thr = (r["mean_train_throughput_img_s"] for r in rows)
    mem_a = (1 - rows[2]["peak_gpu_mem_allocated_mb"] / rows[1]["peak_gpu_mem_allocated_mb"]) * 100

    def f(v, d=2):
        return "n/a" if v is None or (isinstance(v, float) and pd.isna(v)) else f"{v:,.{d}f}"

    md = [
        f"# Aligned comparison: CPU FP32 vs GPU FP32 vs GPU FP16 AMP",
        "",
        f"Generated {datetime.now().isoformat(timespec='seconds')} by `plot_aligned.py`.",
        f"GPU runs: FP32 `{c32['run_id']}`, AMP `{c16['run_id']}` on {c32['gpu_name']} "
        f"(PyTorch {c32['torch_version']}, CUDA {c32['cuda_version']}).",
        f"CPU run: `{ref['run_id']}` (Aditya, {ref['label']}), historical reference, not re-run.",
        "",
        "All three use the same model, the same 45,000 / 5,000 `random_split` procedure with seed 42, "
        "the same preprocessing, batch 128, 10 epochs, SGD (lr 0.1, momentum 0.9, weight decay 5e-4), "
        "validation after every epoch, checkpoint on strictly lower validation loss, and one test "
        "evaluation of that checkpoint.",
        "",
        "## Results",
        "",
        "| | CPU FP32 (reference) | GPU FP32 | GPU FP16 AMP |",
        "|---|---|---|---|",
    ]
    fields = [("Best validation epoch", "best_val_epoch", 0), ("Best validation loss", "best_val_loss", 6),
              ("Validation accuracy at that epoch (%)", "best_val_acc_pct", 2),
              ("Test loss", "test_loss", 6), ("Test accuracy (%)", "test_acc_pct", 2),
              ("Correct test predictions", "test_correct", 0), ("Test images", "test_images", 0),
              ("Test evaluation time (s)", "test_eval_time_s", 3),
              ("Test throughput (img/s, inference)", "test_throughput_img_s", 1),
              ("Mean epoch training time (s)", "mean_epoch_train_time_s", 2),
              ("Mean training throughput (img/s)", "mean_train_throughput_img_s", 1),
              ("Total training time, 10 epochs (s)", "total_train_time_s", 1),
              ("Peak GPU memory allocated (MB)", "peak_gpu_mem_allocated_mb", 0),
              ("Peak GPU memory reserved (MB)", "peak_gpu_mem_reserved_mb", 0)]
    for label, k, d in fields:
        md.append(f"| {label} | " + " | ".join(f(r[k], d) if r[k] is not None else "not measured"
                                               for r in rows) + " |")
    md += [
        "",
        "Training throughput (images per second while training, = 45,000 / epoch time) and test "
        "throughput (images per second during a forward-only pass over 10,000 test images) measure "
        "different operations and must not be compared with each other.",
        "Throughput is not GPU utilisation: it counts images processed, not how busy the GPU was.",
        "",
        "## 1. CPU FP32 vs GPU FP32: hardware at matching precision",
        "",
        f"Mean epoch training time {f(cpu_t)} s on the CPU vs {f(g32_t)} s on the GPU, "
        f"so the GPU trains **{cpu_t / g32_t:.1f}x faster** (throughput {f(cpu_thr, 1)} vs "
        f"{f(g32_thr, 1)} img/s). Precision, data, model and method match; what differs is the "
        f"processor and its software stack (Apple M4 CPU, 4 threads, PyTorch CPU kernels vs "
        f"{c32['gpu_name']} with cuDNN). Data loading also differs: the CPU run loaded batches in the "
        f"main process (0 workers), the GPU run used {c32['num_workers']} worker processes, pinned "
        f"memory and non-blocking copies. The CPU training loop also checked every gradient and "
        f"weight for NaN/Inf after every batch inside its timer; the GPU loop does not. So the "
        f"speed-up is a whole-system comparison, not a pure chip-versus-chip number.",
        f"Accuracy: test {f(rows[0]['test_acc_pct'])}% (CPU) vs {f(rows[1]['test_acc_pct'])}% (GPU). "
        f"These are not expected to be identical even with the same starting weights and data order: "
        f"the GPU adds numbers in a different order and cuDNN chooses convolution algorithms by speed, "
        f"so tiny rounding differences grow over 3,520 optimiser steps. Each figure is one run.",
        "",
        "## 2. GPU FP32 vs GPU FP16 AMP: precision on the same GPU",
        "",
        f"Same GPU, same session, same data pipeline settings; only precision changes. AMP epoch "
        f"time {f(g16_t)} s vs {f(g32_t)} s (**{g32_t / g16_t:.2f}x faster**), peak allocated memory "
        f"{mem_a:.0f}% lower. Test accuracy {f(rows[2]['test_acc_pct'])}% vs "
        f"{f(rows[1]['test_acc_pct'])}%. The T4's Tensor Cores run FP16 matrix maths much faster "
        f"than FP32, and FP16 activations take half the memory. GradScaler keeps small FP16 "
        f"gradients from rounding to zero.",
        "",
        "## 3. CPU FP32 vs GPU FP16 AMP: hardware and precision together",
        "",
        f"Mean epoch time {f(cpu_t)} s vs {f(g16_t)} s ({cpu_t / g16_t:.1f}x). Two things change at "
        f"once (the processor and the number format), so this figure cannot be credited to the GPU "
        f"alone. Read it as 'what the best GPU setting achieves against the CPU baseline', and use "
        f"comparisons 1 and 2 to split the gain into its hardware part and its precision part.",
        "",
        "## Caveats",
        "",
    ] + [f"* **Warning:** {LABELS[k]} had a non-finite validation loss in epochs {bad}; "
         f"those epochs were not eligible for checkpoint selection."
         for k, e in [("FP32", e32), ("AMP_FP16", e16)]
         for bad in [e.loc[~e.get("val_loss_finite", pd.Series("True", index=e.index)).astype(str).eq("True"), "epoch"].tolist()] if bad
    ] + [
        "* The CPU run did not save its split indices. The GPU runs use the same procedure "
        "(`random_split`, seed 42, same dataset order) and save their indices, but exact membership "
        "has not been independently verified against the historical CPU run.",
        "* One run per configuration; no error bars. Colab GPU speed varies between sessions.",
        "* GPU timing uses `torch.cuda.synchronize()` before starting and after stopping the timer. "
        "An untimed warm-up ran before epoch 1 and the weights were reset bit-for-bit afterwards.",
        "* The CPU epoch times vary from 571 s to 939 s (thermal and background load on a laptop), "
        "so the CPU mean carries more noise than the GPU means.",
        "",
        "## Graphs",
        "",
    ] + [f"* `{os.path.relpath(p, rdir)}`" for p in sorted(glob.glob(os.path.join(gdir, "aligned_*.png")))]
    path = os.path.join(rdir, f"comparison_report_{stamp}.md")
    with open(path, "x") as fh:
        fh.write("\n".join(md) + "\n")
    print("saved", path)


if __name__ == "__main__":
    main()
