import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent / "generated"
WORKLOADS = ("replace", "tetris", "abacus", "fbm")
IMPLEMENTATIONS = (
    "shared_numpy",
    "shared_pandas_numpy",
    "shared_polars_numpy",
    "independent_numpy",
    "independent_pandas",
    "independent_polars",
    "hybrid_pandas_numpy",
    "hybrid_polars_numpy",
)
LABELS = {
    "replace": "Global placement",
    "tetris": "Tetris",
    "abacus": "Abacus",
    "fbm": "FBM",
    "shared_numpy": "Shared NumPy",
    "shared_pandas_numpy": "Shared Pandas-NumPy",
    "shared_polars_numpy": "Shared Polars-NumPy",
    "independent_numpy": "Independent NumPy",
    "independent_pandas": "Independent Pandas",
    "independent_polars": "Independent Polars",
    "hybrid_pandas_numpy": "Hybrid Pandas-NumPy",
    "hybrid_polars_numpy": "Hybrid Polars-NumPy",
}
ABBREVIATIONS = {
    "shared_numpy": "SN",
    "shared_pandas_numpy": "SPa",
    "shared_polars_numpy": "SPo",
    "independent_numpy": "IN",
    "independent_pandas": "IPa",
    "independent_polars": "IPo",
    "hybrid_pandas_numpy": "HPa",
    "hybrid_polars_numpy": "HPo",
}
PHASES = (
    "construction_wall_s",
    "preprocess_wall_s",
    "conversion_wall_s",
    "kernel_wall_s",
    "writeback_wall_s",
)
PHASE_LABELS = {
    "construction_wall_s": "Construction",
    "preprocess_wall_s": "Preprocessing",
    "conversion_wall_s": "Conversion",
    "kernel_wall_s": "Kernel",
    "writeback_wall_s": "Write-back",
}


def summary(workload):
    return pd.read_csv(ROOT / f"{workload}_final_summary.csv")


def raw(workload):
    return pd.read_csv(ROOT / f"{workload}_final_raw.csv")


def comparisons(workload):
    return pd.read_csv(ROOT / f"{workload}_final_comparisons.csv")


def metric_table(frame, metric):
    return frame[frame.metric == metric].pivot(
        index="design", columns="implementation", values="median"
    )


def validity_rows():
    rows = []
    for workload in WORKLOADS:
        data = raw(workload)
        runtimes = summary(workload)
        runtimes = runtimes[runtimes.metric == "algorithm_phase_total_wall_s"]
        repetitions = "3; newblue4: 6" if workload == "replace" else "5"
        rows.append({
            "workload": LABELS[workload],
            "designs": data.design.nunique(),
            "configurations": data.implementation.nunique(),
            "repetitions": repetitions,
            "accepted_executions": len(data),
            "maximum_cv": runtimes.coefficient_of_variation.max(),
            "configurations_above_5_percent": int(
                (runtimes.coefficient_of_variation > 0.05).sum()
            ),
        })
    return rows


def phase_rows():
    result = {}
    for workload in WORKLOADS:
        data = raw(workload)
        rows = []
        for implementation in IMPLEMENTATIONS[:3]:
            selected = data[data.implementation == implementation].copy()
            design_shares = []
            for _, group in selected.groupby("design"):
                phase_total = group[list(PHASES)].sum(axis=1)
                shares = group[list(PHASES)].div(phase_total, axis=0)
                design_shares.append(shares.median())
            shares = pd.DataFrame(design_shares).median()
            row = {"implementation": LABELS[implementation]}
            row.update({PHASE_LABELS[p]: float(shares[p]) for p in PHASES})
            rows.append(row)
        result[workload] = rows
    return result


def kernel_rows():
    rows = []
    for workload in WORKLOADS:
        kernel = metric_table(summary(workload), "kernel_wall_s")
        ratios = kernel["shared_numpy"].to_numpy()[:, None] / kernel[
            list(IMPLEMENTATIONS)
        ].to_numpy()
        geometric = np.exp(np.log(ratios).mean(axis=0))
        rows.append({
            "workload": LABELS[workload],
            **{
                LABELS[implementation]: float(value)
                for implementation, value in zip(IMPLEMENTATIONS, geometric)
            },
        })
    return rows


def placement_quality():
    global_runs = raw("replace")
    hpwl = global_runs.pivot_table(
        index="design", columns="implementation", values="hpwl", aggfunc="median"
    )
    relative_hpwl = hpwl[["independent_pandas", "independent_polars"]].div(
        hpwl["shared_numpy"], axis=0
    ) - 1
    legalizers = {}
    for workload in WORKLOADS[1:]:
        data = raw(workload).groupby("design")
        legalizers[workload] = {
            "same_displacement_per_design": bool(data.displacement.nunique().eq(1).all()),
            "same_candidate_count_per_design": bool(data.candidate_checks.nunique().eq(1).all()),
        }
    return {
        "relative_median_hpwl_by_design": relative_hpwl.to_dict(orient="index"),
        "maximum_absolute_relative_median_hpwl": float(relative_hpwl.abs().to_numpy().max()),
        "minimum_final_overflow": float(global_runs.overflow.min()),
        "maximum_final_overflow": float(global_runs.overflow.max()),
        "legalizers": legalizers,
    }


def heatmap_rows():
    result = {}
    for workload in WORKLOADS:
        data = comparisons(workload)
        data = data[
            (data.comparison == "runtime_speedup_vs_shared_numpy")
            & (data.design != "GEOMETRIC_MEAN")
        ]
        table = data.pivot(index="implementation", columns="design", values="ratio")
        designs = list(table.columns)
        if workload != "replace":
            designs = (
                sorted(design for design in designs if design.startswith("ibm"))
                + sorted(design for design in designs if not design.startswith("ibm"))
            )
        rows = []
        for implementation in IMPLEMENTATIONS:
            row = {"implementation": LABELS[implementation]}
            row.update({design: float(table.loc[implementation, design]) for design in designs})
            rows.append(row)
        result[workload] = {"designs": designs, "rows": rows}
    return result


def work_rows():
    result = {}
    for workload in WORKLOADS:
        data = summary(workload)
        runtime = metric_table(data, "algorithm_phase_total_wall_s")
        work_metric = "wirelength_gradient_evaluations" if workload == "replace" else "candidate_checks"
        work = metric_table(data, work_metric)
        rows = []
        for design in runtime.index:
            for implementation in IMPLEMENTATIONS:
                count = float(work.loc[design, implementation])
                seconds = float(runtime.loc[design, implementation])
                rows.append({
                    "design": design,
                    "implementation": LABELS[implementation],
                    "abbreviation": ABBREVIATIONS[implementation],
                    "work_count": count,
                    "runtime_s": seconds,
                    "log10_work": float(np.log10(count)),
                    "log10_runtime": float(np.log10(seconds)),
                })
        result[workload] = {
            "work_metric": (
                "Wirelength gradient evaluations"
                if workload == "replace" else "Candidate-row checks"
            ),
            "rows": rows,
        }
    return result


def summary_rows():
    rows = []
    for implementation in IMPLEMENTATIONS:
        row = {
            "implementation": LABELS[implementation],
            "abbreviation": ABBREVIATIONS[implementation],
        }
        for workload in WORKLOADS:
            data = comparisons(workload)
            values = data[
                (data.design == "GEOMETRIC_MEAN")
                & (data.implementation == implementation)
            ].set_index("comparison").ratio
            row[f"{workload}_runtime"] = float(
                values["runtime_speedup_vs_shared_numpy"]
            )
            row[f"{workload}_memory"] = float(
                values["memory_reduction_vs_shared_numpy"]
            )
        rows.append(row)
    return rows


def absolute_rows():
    rows = []
    for workload in WORKLOADS:
        data = comparisons(workload)
        speedups = data[
            (data.comparison == "runtime_speedup_vs_shared_numpy")
            & (data.design == "GEOMETRIC_MEAN")
        ].set_index("implementation").ratio
        comparison = speedups.idxmax()
        medians = summary(workload)
        times = metric_table(medians, "algorithm_phase_total_wall_s")
        memory = metric_table(medians, "incremental_algorithm_peak_rss_bytes")
        process_memory = metric_table(medians, "process_incremental_peak_rss_bytes")
        designs = sorted(times.index, key=lambda design: (not design.startswith("ibm"), design))
        for design in designs:
            row = {
                "workload": LABELS[workload],
                "design": design.removesuffix("_mpl6_placed").removesuffix("_replace_global"),
                "comparison": LABELS[comparison],
            }
            for label, implementation in (("shared_numpy", "shared_numpy"), ("comparison", comparison)):
                row[f"{label}_runtime_s"] = times.loc[design, implementation]
                row[f"{label}_algorithm_rss_mb"] = memory.loc[design, implementation] / 1e6
                row[f"{label}_full_process_rss_mb"] = process_memory.loc[design, implementation] / 1e6
            rows.append(row)
    return rows


def main():
    kernels = kernel_rows()
    shared_columns = ["workload", *(LABELS[i] for i in IMPLEMENTATIONS[:3])]
    kernel_table = pd.DataFrame(kernels)
    shared = kernel_table[shared_columns]
    output = {
        "validity": validity_rows(),
        "phases": phase_rows(),
        "shared_kernel": shared.to_dict(orient="records"),
        "heatmaps": heatmap_rows(),
        "work": work_rows(),
        "summary": summary_rows(),
    }
    (ROOT / "section5_data.json").write_text(json.dumps(output, indent=2) + "\n")
    pd.DataFrame(output["validity"]).to_csv(ROOT / "table5_validity.csv", index=False)
    shared.to_csv(ROOT / "table6_shared_kernel.csv", index=False)
    pd.DataFrame(output["summary"]).drop(columns="abbreviation").to_csv(
        ROOT / "table7_workload_ratios.csv", index=False
    )
    pd.DataFrame(absolute_rows()).to_csv(ROOT / "absolute_results.csv", index=False)
    kernel_table.to_csv(ROOT / "kernel_speedups.csv", index=False)
    (ROOT / "placement_quality.json").write_text(json.dumps(placement_quality(), indent=2) + "\n")


if __name__ == "__main__":
    main()
