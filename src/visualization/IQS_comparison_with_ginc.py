import argparse
import glob
import os
from typing import List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm


# Stratify by WGS truth MAF so bins match across baseline vs GINC (not per-run IMPUTED_MAF).
MAF_COLUMN = "WGS_MAF"
METRIC_COLUMN = "IQS"

# Seven WGS MAF bins (%). Last bin: MAF > 30% through 100% (label 30-100).
DEFAULT_BINS = [0, 0.01, 0.05, 0.1, 0.15, 0.2, 0.3, 1]
DEFAULT_LABELS = ["0-1", "1-5", "5-10", "10-15", "15-20", "20-30", "30-100"]
# Palette sampled from docs/paper/.../images/ginc_architecture.png.
DEFAULT_COLORS = {
    "beagle": "#1588c1",
    "eagle": "#e3b631",
    "shapeit": "#afd9aa",
}

GINC_LABEL = "GINC"
# Typography for 6-panel paper figures (scaled down in layout).
FS_MAIN_TITLE = 28
FS_SUBTITLE_LINE = 17
FS_AXIS_LABEL = 22
FS_TICK = 20
FS_LEGEND = 18
FS_HEATMAP_TITLE = 20

TOOL_DISPLAY = {
    "beagle": "Beagle 5.5",
    "impute": "IMPUTE5",
    "minimac": "Minimac4",
}
PHASE_DISPLAY = {
    "beagle": "Beagle",
    "eagle": "Eagle",
    "shapeit": "SHAPEIT",
}


def display_tool(tool: str) -> str:
    return TOOL_DISPLAY.get(tool, tool)


def display_phase(phasing: str) -> str:
    return PHASE_DISPLAY.get(phasing, phasing.capitalize())


def bold_tool_label(tool: str) -> str:
    name = display_tool(tool).replace(" ", r"\ ")
    return rf"$\mathbf{{{name}}}$"


def set_panel_titles(ax_line, tool: str) -> None:
    ax_line.set_title(
        rf"Mean imputation IQS by WGS MAF ({bold_tool_label(tool)})",
        fontsize=FS_MAIN_TITLE,
        fontweight="normal",
        pad=32,
    )
    ax_line.text(
        0.5,
        1.01,
        f"Baseline (dashed) vs. {GINC_LABEL} (solid); colours denote phasing method",
        transform=ax_line.transAxes,
        ha="center",
        va="bottom",
        fontsize=FS_SUBTITLE_LINE,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare imputation IQS across phasing tools: baseline vs GINC, "
            "stratified by WGS_MAF (shared bins across imputation methods)."
        )
    )
    parser.add_argument(
        "--path",
        default="../data/GAsP_chr19",
        help=(
            "Cohort root with {tool}/{phasing}/[+ginc/], "
            "e.g. ../data/GAsP_chr19 when running from src."
        ),
    )
    parser.add_argument(
        "--file-name",
        default="GAsP_chr19_10kb_omni_filled_tags.imputed",
        help=(
            "File prefix / data_name used by evaluation.sh "
            "(e.g. GAsP_chr19_10kb_omni_filled_tags.imputed)."
        ),
    )
    parser.add_argument(
        "--tools",
        nargs="+",
        default=["beagle", "impute", "minimac"],
        help="Imputation tools to plot.",
    )
    parser.add_argument(
        "--phasing-tools",
        nargs="+",
        default=["beagle", "eagle", "shapeit"],
        help="Phasing tools to compare.",
    )
    parser.add_argument(
        "--ginc-dir",
        default="ginc",
        help=(
            "GINC folder name. Nested layout: {tool}/{phasing}/{ginc-dir}/ "
            "(default: ginc). Sibling layout: {ginc-dir}/{tool}/{phasing}/."
        ),
    )
    parser.add_argument(
        "--ginc-layout",
        choices=["auto", "nested", "sibling"],
        default="auto",
        help=(
            "Where GINC results live relative to --path. "
            "auto: prefer nested {tool}/{phasing}/ginc, else sibling gip-style."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=".",
        help="Directory to save output figures.",
    )
    return parser.parse_args()


def _is_double_imputed(path: str) -> bool:
    return ".imputed.imputed." in os.path.basename(path)


def find_result_file(folder: str, file_name: str, prefer_ginc: bool) -> Optional[str]:
    """Locate per-variant results written by evaluation.sh (or legacy names)."""
    if not os.path.isdir(folder):
        return None

    if prefer_ginc:
        patterns = [
            os.path.join(folder, f"{file_name}.imputed.vcf.gz_per_variant_results.txt"),
            os.path.join(folder, f"{file_name}.imputed.imputed.vcf.gz_per_variant_results.txt"),
            os.path.join(folder, f"{file_name}.imputed.vcf_per_variant_results.txt"),
            os.path.join(folder, f"{file_name}.imputed.imputed.vcf_per_variant_results.txt"),
            os.path.join(folder, f"{file_name}*.vcf.gz_per_variant_results.txt"),
            os.path.join(folder, f"{file_name}*.vcf_per_variant_results.txt"),
            os.path.join(folder, f"{file_name}.masked.vcf_per_variant_results.txt"),
            os.path.join(folder, f"{file_name}.imputed.masked.vcf_per_variant_results.txt"),
            os.path.join(folder, f"{file_name}*.masked*.vcf_per_variant_results.txt"),
        ]
    else:
        patterns = [
            os.path.join(folder, f"{file_name}.vcf.gz_per_variant_results.txt"),
            os.path.join(folder, f"{file_name}.vcf_per_variant_results.txt"),
            os.path.join(folder, f"{file_name}.imputed.vcf_per_variant_results.txt"),
            os.path.join(folder, f"{file_name}*.vcf.gz_per_variant_results.txt"),
            os.path.join(folder, f"{file_name}*.vcf_per_variant_results.txt"),
        ]

    candidates: List[str] = []
    for pattern in patterns:
        candidates.extend(sorted(glob.glob(pattern)))

    seen = set()
    unique: List[str] = []
    for path in candidates:
        if path not in seen:
            seen.add(path)
            unique.append(path)

    if not unique:
        return None

    if prefer_ginc:
        double = [p for p in unique if _is_double_imputed(p)]
        if double:
            return double[0]
        return unique[0]

    single = [p for p in unique if not _is_double_imputed(p)]
    return (single or unique)[0]


def resolve_subdir_case_insensitive(root_path: str, folder_name: str) -> str:
    cleaned = folder_name.strip("/\\")
    exact_path = os.path.join(root_path, cleaned)
    if os.path.isdir(exact_path):
        return cleaned

    try:
        for entry in os.listdir(root_path):
            if entry.lower() == cleaned.lower() and os.path.isdir(os.path.join(root_path, entry)):
                return entry
    except FileNotFoundError:
        pass

    return cleaned


def resolve_ginc_folder(
    root_path: str,
    tool: str,
    phasing: str,
    ginc_dir: str,
    layout: str,
) -> str:
    nested = os.path.join(root_path, tool, phasing, ginc_dir)
    sibling = os.path.join(root_path, ginc_dir, tool, phasing)

    if layout == "nested":
        return nested
    if layout == "sibling":
        return sibling

    if os.path.isdir(nested):
        return nested
    if os.path.isdir(sibling):
        return sibling
    return nested


def load_all_data(
    root_path: str,
    file_name: str,
    tools: List[str],
    phasing_tools: List[str],
    ginc_dir: str,
    ginc_layout: str,
) -> pd.DataFrame:
    ginc_dir_resolved = resolve_subdir_case_insensitive(root_path, ginc_dir)
    if ginc_dir_resolved != ginc_dir.strip("/\\"):
        print(f"[INFO] Using GINC directory name: {ginc_dir_resolved}")

    rows = []
    for tool in tools:
        for phasing in phasing_tools:
            base_folder = os.path.join(root_path, tool, phasing)
            ginc_folder = resolve_ginc_folder(
                root_path, tool, phasing, ginc_dir_resolved, ginc_layout
            )
            base_file = find_result_file(base_folder, file_name, prefer_ginc=False)
            ginc_file = find_result_file(ginc_folder, file_name, prefer_ginc=True)

            if base_file:
                df_base = pd.read_csv(base_file, sep="\t")
                if MAF_COLUMN not in df_base.columns:
                    raise ValueError(
                        f"{MAF_COLUMN} missing in {base_file}; "
                        f"columns: {list(df_base.columns)}"
                    )
                if METRIC_COLUMN not in df_base.columns:
                    raise ValueError(
                        f"{METRIC_COLUMN} missing in {base_file}; "
                        f"columns: {list(df_base.columns)}"
                    )
                df_base["tool"] = tool
                df_base["phasing_tool"] = phasing
                df_base["has_ginc"] = False
                rows.append(
                    df_base[[MAF_COLUMN, METRIC_COLUMN, "tool", "phasing_tool", "has_ginc"]]
                )
            else:
                print(f"[WARN] Missing baseline file for {tool}/{phasing}")

            if ginc_file:
                df_ginc = pd.read_csv(ginc_file, sep="\t")
                if MAF_COLUMN not in df_ginc.columns:
                    raise ValueError(
                        f"{MAF_COLUMN} missing in {ginc_file}; "
                        f"columns: {list(df_ginc.columns)}"
                    )
                if METRIC_COLUMN not in df_ginc.columns:
                    raise ValueError(
                        f"{METRIC_COLUMN} missing in {ginc_file}; "
                        f"columns: {list(df_ginc.columns)}"
                    )
                df_ginc["tool"] = tool
                df_ginc["phasing_tool"] = phasing
                df_ginc["has_ginc"] = True
                rows.append(
                    df_ginc[[MAF_COLUMN, METRIC_COLUMN, "tool", "phasing_tool", "has_ginc"]]
                )
            else:
                print(f"[WARN] Missing GINC file for {tool}/{phasing} ({ginc_folder})")

    if not rows:
        raise ValueError("No data loaded. Check --path and --file-name.")

    return pd.concat(rows, ignore_index=True)


def summarize_by_bin(df: pd.DataFrame, bins: List[float], labels: List[str]) -> pd.DataFrame:
    data = df.copy()
    data["MAF_bin"] = pd.cut(
        data[MAF_COLUMN],
        bins=bins,
        labels=labels,
        include_lowest=True,
        right=True,
    )
    summary = (
        data.groupby(["tool", "phasing_tool", "has_ginc", "MAF_bin"], observed=False)
        .agg(
            mean_iqs_pct=(METRIC_COLUMN, lambda x: x.mean() * 100),
            n_variants=(METRIC_COLUMN, "size"),
        )
        .reset_index()
    )
    return summary


def extract_series(
    summary: pd.DataFrame,
    tool: str,
    phasing: str,
    has_ginc: bool,
    labels: List[str],
) -> pd.Series:
    series = (
        summary[
            (summary["tool"] == tool)
            & (summary["phasing_tool"] == phasing)
            & (summary["has_ginc"] == has_ginc)
        ]
        .set_index("MAF_bin")["mean_iqs_pct"]
        .reindex(labels)
    )
    return series


def build_delta_matrix(
    summary: pd.DataFrame,
    tool: str,
    phasing_tools: List[str],
    labels: List[str],
) -> Tuple[np.ndarray, np.ndarray]:
    delta_matrix = []
    valid_rows = []
    for phasing in phasing_tools:
        base_s = extract_series(summary, tool, phasing, False, labels)
        ginc_s = extract_series(summary, tool, phasing, True, labels)
        if base_s.notna().any() and ginc_s.notna().any():
            delta = ginc_s - base_s
            delta_matrix.append(delta.to_numpy())
            valid_rows.append(phasing)

    if not delta_matrix:
        return np.empty((0, len(labels))), np.array([])

    return np.array(delta_matrix), np.array(valid_rows)


def file_stem_tag(file_name: str) -> str:
    tag = os.path.basename(str(file_name).strip())
    for suffix in (".imputed", ".phased", ".vcf.gz", ".vcf"):
        if tag.endswith(suffix):
            tag = tag[: -len(suffix)]
    return tag or "data"


def plot_tool(
    summary: pd.DataFrame,
    tool: str,
    phasing_tools: List[str],
    labels: List[str],
    output_dir: str,
    file_tag: str,
) -> None:
    fig, (ax_line, ax_heat) = plt.subplots(
        nrows=2,
        ncols=1,
        figsize=(14, 10),
        gridspec_kw={"height_ratios": [3, 1.4]},
        sharex=True,
    )

    x = np.arange(len(labels))
    plotted_any = False

    for phasing in phasing_tools:
        color = DEFAULT_COLORS.get(phasing, None)
        base_s = extract_series(summary, tool, phasing, False, labels)
        ginc_s = extract_series(summary, tool, phasing, True, labels)

        if not (base_s.notna().any() and ginc_s.notna().any()):
            continue

        plotted_any = True
        base_y = base_s.to_numpy()
        ginc_y = ginc_s.to_numpy()

        ax_line.plot(
            x,
            base_y,
            linestyle="--",
            marker="o",
            markersize=9,
            linewidth=2.2,
            color=color,
            alpha=0.95,
            label=f"{display_phase(phasing)}, baseline",
        )
        ax_line.plot(
            x,
            ginc_y,
            linestyle="-",
            marker="o",
            markersize=9,
            linewidth=2.8,
            color=color,
            alpha=0.95,
            label=f"{display_phase(phasing)}, {GINC_LABEL}",
        )
        ax_line.fill_between(x, base_y, ginc_y, color=color, alpha=0.16)

    if not plotted_any:
        plt.close(fig)
        print(f"[WARN] No complete baseline/GINC pairs for tool: {tool}")
        return

    ax_line.set_xticks(x)
    ax_line.set_xticklabels(labels, fontsize=FS_TICK)
    ax_line.tick_params(axis="y", labelsize=FS_TICK)
    ax_line.set_ylabel("Mean IQS (%)", fontsize=FS_AXIS_LABEL)
    set_panel_titles(ax_line, tool)
    ax_line.grid(axis="y", linestyle="--", alpha=0.5)
    ax_line.legend(ncol=2, fontsize=FS_LEGEND, loc="center right", markerscale=1.4)

    delta_matrix, valid_rows = build_delta_matrix(summary, tool, phasing_tools, labels)
    if delta_matrix.size > 0:
        # Asymmetric Δ color scale: negative span follows data (usually << + side).
        dmin = float(np.nanmin(delta_matrix))
        dmax = float(np.nanmax(delta_matrix))
        vmax = max(dmax, 0.01)
        vmin = min(dmin, -1e-6)
        im = ax_heat.imshow(
            delta_matrix,
            aspect="auto",
            cmap="RdBu_r",
            norm=TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax),
        )
        ax_heat.set_yticks(np.arange(len(valid_rows)))
        ax_heat.set_yticklabels([display_phase(p) for p in valid_rows], fontsize=FS_TICK)
        ax_heat.set_xticks(np.arange(len(labels)))
        ax_heat.set_xticklabels(labels, fontsize=FS_TICK)
        ax_heat.set_xlabel("WGS minor allele frequency bin (%)", fontsize=FS_AXIS_LABEL)
        ax_heat.set_title(
            rf"$\Delta$IQS ({GINC_LABEL} $-$ baseline, %) by phasing method",
            fontsize=FS_HEATMAP_TITLE,
        )
        cbar = fig.colorbar(im, ax=ax_heat, fraction=0.03, pad=0.02)
        cbar.ax.tick_params(labelsize=FS_TICK)
        cbar.set_label(r"$\Delta$IQS (%)", fontsize=FS_AXIS_LABEL)
    else:
        ax_heat.axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.98])
    os.makedirs(output_dir, exist_ok=True)
    out_file = os.path.join(
        output_dir, f"iqs_comparison_{tool}_{file_tag}_with_{GINC_LABEL}.png"
    )
    plt.savefig(out_file, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved: {out_file}")


def main() -> None:
    args = parse_args()
    file_tag = file_stem_tag(args.file_name)
    ginc_dir_clean = args.ginc_dir.strip("/\\")
    df_all = load_all_data(
        root_path=args.path,
        file_name=args.file_name,
        tools=args.tools,
        phasing_tools=args.phasing_tools,
        ginc_dir=ginc_dir_clean,
        ginc_layout=args.ginc_layout,
    )
    summary = summarize_by_bin(df_all, bins=DEFAULT_BINS, labels=DEFAULT_LABELS)
    for tool in args.tools:
        plot_tool(
            summary=summary,
            tool=tool,
            phasing_tools=args.phasing_tools,
            labels=DEFAULT_LABELS,
            output_dir=args.output_dir,
            file_tag=file_tag,
        )


if __name__ == "__main__":
    main()
