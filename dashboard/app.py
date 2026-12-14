from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
EXP1 = ROOT / "experiments/01_annotation"
EXP2 = ROOT / "experiments/02_reliability"
EXP3 = ROOT / "experiments/03_rapid_onboarding/001_set_selection"
CLASS5 = EXP3 / "results/class_5_run2"
TIMING_DIR = CLASS5 / "timing_benchmark"
ASSET_DIR = Path(__file__).resolve().parent / "assets"

COLORS = {
    "plum": "#81738E",
    "lavender": "#B7AFC2",
    "beige": "#D8CBB8",
    "sand": "#EEE8DE",
    "blue": "#7894A8",
    "blue_light": "#B9C9D2",
    "rose": "#B98287",
    "rose_light": "#D9B7B5",
    "ink": "#393943",
    "muted": "#77747A",
    "line": "#E5DED5",
}
PALETTE = [COLORS[k] for k in ("plum", "blue", "rose", "beige", "lavender", "blue_light")]

st.set_page_config(page_title="Adaptive Clinical AI | Results", page_icon="◌", layout="wide")
st.markdown(
    f"""
    <style>
    :root {{ color-scheme: light; }}
    .stApp {{ background: #FAF8F4; color: {COLORS['ink']}; }}
    [data-testid="stHeader"] {{ background: rgba(250,248,244,.92); }}
    [data-testid="stSidebar"] {{ background: #F0EBE3; border-right: 1px solid {COLORS['line']}; }}
    h1,h2,h3 {{ color: {COLORS['ink']}; letter-spacing: -.02em; }}
    .eyebrow {{ color: {COLORS['plum']}; font-size: .78rem; font-weight: 700; letter-spacing: .12em; text-transform: uppercase; }}
    .subtle {{ color: {COLORS['muted']}; font-size: .94rem; }}
    .rule {{ border: 0; border-top: 1px solid {COLORS['line']}; margin: 1.25rem 0 1.5rem; }}
    div[data-testid="stMetric"] {{ background: #F2EEE7; border: 1px solid {COLORS['line']}; padding: 14px 16px; border-radius: 9px; }}
    div[data-testid="stMetricLabel"] {{ color: {COLORS['muted']}; }}
    .note {{ background: #F1ECE4; border-left: 3px solid {COLORS['blue']}; padding: .8rem 1rem; border-radius: 4px; color: {COLORS['ink']}; }}
    </style>
    """,
    unsafe_allow_html=True,
)


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    except (OSError, json.JSONDecodeError):
        return None


def read_csv(path: Path):
    try:
        return pd.read_csv(path) if path.is_file() else pd.DataFrame()
    except (OSError, pd.errors.ParserError):
        return pd.DataFrame()


def pct(value, digits=1):
    return "—" if value is None or pd.isna(value) else f"{100 * float(value):.{digits}f}%"


def rule():
    st.markdown('<hr class="rule"/>', unsafe_allow_html=True)


def heading(title, description=None):
    st.subheader(title)
    if description:
        st.markdown(f'<p class="subtle">{description}</p>', unsafe_allow_html=True)


def plotly_theme(fig, height=390):
    fig.update_layout(
        template="plotly_white", height=height, colorway=PALETTE,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Arial, sans-serif", color=COLORS["ink"], size=13),
        margin=dict(l=18, r=18, t=46, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    fig.update_xaxes(showgrid=False, linecolor=COLORS["line"], zeroline=False)
    fig.update_yaxes(gridcolor=COLORS["line"], zeroline=False)
    return fig


def image_gallery(paths, columns=2):
    existing = [(label, path) for label, path in paths if path.is_file()]
    if not existing:
        st.info("No saved figure files were found in this section.")
        return
    cols = st.columns(columns)
    for i, (label, path) in enumerate(existing):
        with cols[i % columns]:
            st.image(str(path), caption=label, use_container_width=True)


st.markdown('<div class="eyebrow">Rare-Sight Experiments</div>', unsafe_allow_html=True)
st.title("Evidence for adaptive clinical support")


deferral = read_csv(EXP1 / "results/deferral/all_models_all_strategies_summary.csv")
open_set = read_json(EXP2 / "results/open_set_sample_classes_7_seed42_2000/sample_metrics.json")
selection = read_csv(CLASS5 / "validation_strategy_comparison.csv")
selected_test = read_json(CLASS5 / "selected_strategy_test_metrics.json")
cpu = read_json(TIMING_DIR / "timing_benchmark_cpu.json")
gpu_path = TIMING_DIR / "timing_benchmark_cuda.json"
if not gpu_path.is_file():
    gpu_path = CLASS5 / "timing_benchmark_cuda.json"
gpu = read_json(gpu_path)
rare_summary = read_json(Path(__file__).resolve().parent / "data/raresight_module_evaluation.json") or {}
if gpu is None:
    uploaded = st.sidebar.file_uploader("Add GPU timing JSON", type="json", help="Optional: upload timing_benchmark_cuda.json if it is not present in the repository.")
    if uploaded is not None:
        try:
            gpu = json.load(uploaded)
        except (json.JSONDecodeError, UnicodeDecodeError):
            st.sidebar.error("Could not read this JSON file.")

with st.sidebar:
    st.markdown("### Sections")
    active = st.radio("Go to", ["Overview", "01 · Annotation", "02 · Reliability", "03 · Onboarding", "RareSight modules", "Visual library"], label_visibility="collapsed")
    rule()
    st.caption("Source artifacts are read from the experiment result folders. Use the library view to browse saved figures.")


if active == "Overview":
    cols = st.columns(4)
    cols[0].metric("Open-set test set", f"{open_set.get('sample_size', 0):,}" if open_set else "—", "500 images per class" if open_set else None)
    if open_set:
        cols[1].metric("Known-class accuracy", pct(open_set.get("known_samples_model_metrics", {}).get("accuracy")))
        cols[2].metric("Known auto-accept", pct(open_set.get("known_auto_accept_coverage")))
    if selected_test:
        metrics = selected_test.get("test_metrics", {})
        cols[3].metric("Class-5 test recall", pct(metrics.get("class_5_recall")))
    rule()
    heading("What was evaluated", "The measurements below summarize the current saved runs; each experiment keeps its own evaluation protocol and limitations.")
    cards = st.columns(3)
    cards[0].markdown("**01 · Annotation and selective deferral**\n\nEfficientNet-B3 prototypical checkpoints trained on 3, 7, or 9 classes. Random, diversity, OOD, prototype/retrieval disagreement, and margin rankings are evaluated at deferral budgets. Balanced accuracy, macro F1, per-class recall, and confusion matrices are recorded for accepted cases.")
    cards[1].markdown("**02 · Reliability and open-set routing**\n\nA class-conditional prototype-distance OSR layer runs before uncertainty. UNKNOWN cases go straight to DEFER; KNOWN cases follow the existing policy. Held-out classes 5/8 are absent from reference indexes. Leave-one-class-out validation looked strong, but held-out test rejection remained weak, so the simulation gap is shown explicitly.")
    cards[2].markdown("**03 · Rapid onboarding**\n\nFive support selectors are compared on a held-out class-5 candidate pool. The rule selects the fewest supports within 0.25 percentage points of best validation accuracy; Herding selects five. CPU/T4 timing files still describe the earlier three-support run.")
    rule()
    heading("Current outcome snapshot")
    left, right = st.columns([1.2, 1])
    if open_set:
        with left:
            action_counts = open_set.get("actions", {})
            action_df = pd.DataFrame({"Action": list(action_counts), "Images": list(action_counts.values())})
            fig = px.bar(action_df, x="Action", y="Images", color="Action", color_discrete_map={"ACCEPT": COLORS["blue"], "REVIEW": COLORS["beige"], "DEFER": COLORS["rose"]}, text="Images")
            st.plotly_chart(plotly_theme(fig, 320), use_container_width=True)
    if selected_test:
        with right:
            m = selected_test["test_metrics"]
            summary = pd.DataFrame({"Metric": ["Accuracy", "Balanced accuracy", "Macro F1", "Known-class balanced accuracy"], "Score": [m.get("accuracy"), m.get("balanced_accuracy"), m.get("macro_f1"), m.get("known_class_balanced_accuracy")]})
            fig = px.bar(summary, x="Score", y="Metric", orientation="h", text=summary.Score.map(pct), color="Metric", color_discrete_sequence=PALETTE)
            fig.update_xaxes(range=[0, 1], tickformat=".0%")
            st.plotly_chart(plotly_theme(fig, 320), use_container_width=True)
    st.markdown('<div class="note">The accuracy-first validation rule selects five Herding supports: 73.33% validation accuracy and 44% class-5 recall. Against the earlier 3-support point (64.37% test accuracy, 40% class-5 test recall), the 5-support point reaches 64.59% accuracy but 38% class-5 recall. Validation selected five; the held-out test comparison is shown as a diagnostic, not a selection criterion.</div>', unsafe_allow_html=True)


elif active == "01 · Annotation":
    heading("Selective annotation and deferral", "Performance as more uncertain cases are routed away from automatic prediction.")
    if deferral.empty:
        st.warning("The combined deferral summary CSV was not found.")
    else:
        configs = sorted(deferral.config.dropna().unique().tolist())
        config = st.selectbox("Model scope", configs, index=configs.index("classes_7") if "classes_7" in configs else 0)
        subset = deferral[deferral.config == config].copy()
        subset["strategy"] = subset.strategy.str.replace("_", " ").str.title()
        fig = px.line(subset, x="deferred_count", y="balanced_accuracy", color="strategy", markers=True, labels={"deferred_count": "Images deferred", "balanced_accuracy": "Accepted balanced accuracy", "strategy": "Strategy"}, hover_data={"coverage": ":.1%", "macro_f1": ":.3f"})
        fig.update_yaxes(tickformat=".0%", title="Accepted balanced accuracy")
        st.plotly_chart(plotly_theme(fig, 430), use_container_width=True)
        metrics = [c for c in ("strategy", "requested_budget", "deferred_count", "coverage", "selective_accuracy", "balanced_accuracy", "macro_f1") if c in subset]
        st.dataframe(subset[metrics].sort_values(["strategy", "requested_budget"]), hide_index=True, use_container_width=True, column_config={"coverage": st.column_config.NumberColumn(format="%.1%%"), "selective_accuracy": st.column_config.NumberColumn(format="%.1%%"), "balanced_accuracy": st.column_config.NumberColumn(format="%.1%%"), "macro_f1": st.column_config.NumberColumn(format="%.1%%")})
    rule()
    heading("Saved experiment figures")
    figure_files = sorted((EXP1 / "results/figures").glob("*.png"))
    figure_scope = st.selectbox("Model specific results", ["Overview", "classes_3", "classes_7", "classes_9"])
    if figure_scope == "Overview":
        overview_names = {"balanced_accuracy_vs_deferral.png", "balanced_accuracy_vs_deferral_train_pool.png", "macro_f1_vs_coverage.png", "macro_f1_vs_coverage_train_pool.png"}
        selected_figures = [p for p in figure_files if p.name in overview_names]
    else:
        selected_figures = [p for p in figure_files if figure_scope in p.stem]
    image_gallery([(p.stem.replace("_", " ").replace("train pool", "train pool"), p) for p in selected_figures], columns=2)
    st.caption("Confusion matrices are row-normalized within each true class. Test and train-pool results are separate figures; choose one model above for readable class labels.")


elif active == "02 · Reliability":
    heading("Open-set reliability and routing", "Validation thresholds target a 5% accepted-error ceiling; that is a calibration rule, not a test-set guarantee.")
    if open_set:
        m = open_set.get("known_samples_model_metrics", {})
        am = open_set.get("accepted_known_samples_metrics", {})
        c = st.columns(4)
        c[0].metric("Known samples", f"{m.get('n', 0):,}")
        c[1].metric("Known accuracy", pct(m.get("accuracy")))
        c[2].metric("Accepted known accuracy", pct(am.get("accuracy")))
        c[3].metric("OSR held-out recall", pct(open_set.get("osr_unknown_recall")))
        c2 = st.columns(4)
        c2[0].metric("Known OSR false rejects", pct(open_set.get("osr_known_false_reject_rate")))
        c2[1].metric("LOCO pseudo-unknown rejection", pct(open_set.get("osr_leave_one_class_out_pseudo_unknown_rejection_rate")))
        c2[2].metric("k-NN held-out recall", pct(open_set.get("knn_distance_ablation", {}).get("unknown_recall")))
        c2[3].metric("Held-out cases ACCEPTed", pct(1 - open_set.get("unknown_not_auto_accepted_rate", 0)))
        counts = open_set.get("actions", {})
        action_df = pd.DataFrame({"Action": list(counts), "Count": list(counts.values())})
        fig = px.pie(action_df, names="Action", values="Count", hole=.56, color="Action", color_discrete_map={"ACCEPT": COLORS["blue"], "REVIEW": COLORS["beige"], "DEFER": COLORS["rose"]})
        fig.update_traces(textinfo="label+percent", sort=False)
        st.plotly_chart(plotly_theme(fig, 350), use_container_width=True)
        st.caption(f"Sample: 2,000 total (500 each from classes 3, 5, 6, and 8). Known classes: 3 and 6. Held-out classes: 5 and 8. Validation known acceptance: {pct(open_set.get('osr_validation_known_acceptance'))}; leave-one-class-out rejection: {pct(open_set.get('osr_leave_one_class_out_pseudo_unknown_rejection_rate'))}; actual held-out test OSR recall: {pct(open_set.get('osr_unknown_recall'))}. Held-out classes are absent from the indexes; pseudo-unknown simulation substantially overestimated true held-out rejection.")
    rule()
    heading("Saved experiment figures")
    image_gallery([(p.stem.replace("_", " "), p) for p in sorted((EXP2 / "results/figures").glob("*.png"))], columns=2)


elif active == "03 · Onboarding":
    heading("Class-5 support selection and registration", "The test set contains 150 images per class across the 9-class comparison; support choice was frozen using validation results.")
    if not selection.empty:
        strategy = st.selectbox("Selector", sorted(selection.strategy.unique()), index=(sorted(selection.strategy.unique()).index("herding") if "herding" in selection.strategy.unique() else 0))
        df = selection[selection.strategy == strategy].copy()
        fig = px.line(df, x="budget", y="accuracy", markers=True, color_discrete_sequence=[COLORS["plum"]], labels={"budget": "Selected class-5 supports", "accuracy": "Validation accuracy"}, hover_data={"balanced_accuracy": ":.3f", "macro_f1": ":.3f", "class_5_recall": ":.1%"})
        selected_point = df[df.budget == selected_test.get("support_budget", 5)] if selected_test and strategy == selected_test.get("selected_strategy") else pd.DataFrame()
        if not selected_point.empty:
            fig.add_scatter(x=selected_point.budget, y=selected_point.accuracy, mode="markers", name="Selected (5 supports)", marker=dict(color=COLORS["rose"], size=13, symbol="star"))
        fig.update_yaxes(tickformat=".0%", title="Validation accuracy")
        st.plotly_chart(plotly_theme(fig, 380), use_container_width=True)
    if selected_test:
        m = selected_test.get("test_metrics", {})
        c = st.columns(4)
        c[0].metric("Selected strategy", selected_test.get("selected_strategy", "—").title())
        c[1].metric("Support images", str(selected_test.get("support_budget", "—")))
        c[2].metric("Test macro F1", pct(m.get("macro_f1")))
        c[3].metric("Class-5 test recall", pct(m.get("class_5_recall")))
        cm = m.get("confusion_matrix")
        if cm:
            labels = [str(i) for i in range(len(cm))]
            fig, ax = plt.subplots(figsize=(7.5, 5.5))
            sns.heatmap(np.asarray(cm), annot=True, fmt="d", cmap=sns.light_palette(COLORS["plum"], as_cmap=True), xticklabels=labels, yticklabels=labels, cbar=False, ax=ax)
            ax.set(xlabel="Predicted class", ylabel="True class", title="Selected strategy · test confusion matrix")
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
        st.caption("Validation selects the fewest-support operating point within 0.25 percentage points of best validation accuracy. Test labels were not used for selection. Existing CPU/T4 timing results used three supports and have not yet been rerun for five.")
    heading("Support-selection figures")
    image_gallery([
        ("Validation accuracy by support budget", EXP3 / "results/figures/support_selection_accuracy_by_budget.png"),
        ("Herding accuracy and class-5 validation recall", EXP3 / "results/figures/herding_accuracy_and_class5_recall.png"),
        ("Test diagnostic: Herding 3 versus 5 supports", EXP3 / "results/figures/herding_3_vs_5_test_comparison.png"),
    ], columns=2)


elif active == "RareSight modules":
    heading("RareSight module results", "Retrieval and uncertainty show the existing small module evaluations; continual learning below reports the new 900-image class-5 incremental run. Sample sizes and limitations are stated with each result.")
    retrieval = rare_summary.get("retrieval", {})
    uncertainty = rare_summary.get("uncertainty", {})
    continual = rare_summary.get("continual", {})
    st.markdown("#### Retrieval and Chroma")
    c = st.columns(4)
    c[0].metric("Known prototype accuracy", pct(retrieval.get("known_class_prototype_accuracy")))
    c[1].metric("Known macro F1", pct(retrieval.get("known_class_macro_f1")))
    c[2].metric("Precision@5 · known", pct(retrieval.get("precision_at_5_known")))
    c[3].metric("Recall@5 · known", pct(retrieval.get("recall_at_5_known")))
    st.caption(f"Evaluation set: {retrieval.get('n_test', '—')} queries; {retrieval.get('support_records', '—')} support records and {retrieval.get('prototype_records', '—')} prototypes. Precision/Recall@5 across known and unknown queries: {pct(retrieval.get('precision_at_5_all_including_unknown'))}.")
    retrieval_chart = pd.DataFrame([
        {"Query subset": "Known", "Metric": "Precision@5", "Score": retrieval.get("precision_at_5_known")},
        {"Query subset": "Known", "Metric": "Recall@5", "Score": retrieval.get("recall_at_5_known")},
        {"Query subset": "All queries", "Metric": "Precision@5", "Score": retrieval.get("precision_at_5_all_including_unknown")},
        {"Query subset": "All queries", "Metric": "Recall@5", "Score": retrieval.get("recall_at_5_all_including_unknown")},
    ]).dropna()
    if not retrieval_chart.empty:
        fig = px.bar(retrieval_chart, x="Metric", y="Score", color="Query subset", barmode="group", text=retrieval_chart.Score.map(pct), color_discrete_map={"Known": COLORS["blue"], "All queries": COLORS["beige"]})
        fig.update_yaxes(range=[0, 1], tickformat=".0%")
        st.plotly_chart(plotly_theme(fig, 300), use_container_width=True)
    rule()
    st.markdown("#### Uncertainty signals")
    c = st.columns(4)
    c[0].metric("Known vs class-5 AUROC", f"{uncertainty.get('known_vs_class5_uncertainty_auroc', float('nan')):.3f}" if uncertainty else "—")
    c[1].metric("Zero-signal accept coverage", pct(uncertainty.get("zero_signal_accept_coverage")))
    c[2].metric("Zero-signal accept error", pct(uncertainty.get("zero_signal_accept_error")))
    c[3].metric("Class-5 recall before registration", pct(uncertainty.get("class5_recall_before_registration")))
    st.markdown('<div class="note">AUROC near 0.5 indicates that this uncertainty setup did not separate known from held-out class-5 cases well in this 40-image run. The zero observed accepted error is based on low acceptance coverage.</div>', unsafe_allow_html=True)
    if uncertainty:
        signal_rows = [{"Group": "Known", "Mean uncertainty": uncertainty.get("mean_uncertainty_known")}, {"Group": "Held-out class 5", "Mean uncertainty": uncertainty.get("mean_uncertainty_class5")}]
        signal_rows = [r for r in signal_rows if r["Mean uncertainty"] is not None]
        if signal_rows:
            fig = px.bar(pd.DataFrame(signal_rows), x="Group", y="Mean uncertainty", color="Group", color_discrete_sequence=[COLORS["blue"], COLORS["rose"]], text_auto=".3f")
            st.plotly_chart(plotly_theme(fig, 280), use_container_width=True)
    rule()
    st.markdown("#### Continual learning: class-5 addition")
    if continual.get("methods"):
        method_rows = continual["methods"]
        frame = pd.DataFrame([{"Method": row.get("display_name", key), "Old-class accuracy (six-way)": row.get("old_class_accuracy"), "Old-task accuracy (five-way)": row.get("old_task_accuracy_5way"), "Class-5 recall": row.get("class5_recall"), "Balanced accuracy": row.get("balanced_accuracy"), "Macro F1": row.get("macro_f1")} for key, row in method_rows.items()])
        metric = st.selectbox("Continual-learning metric", ["Old-class accuracy (six-way)", "Old-task accuracy (five-way)", "Class-5 recall", "Balanced accuracy", "Macro F1"], key="continual_metric")
        fig = px.bar(frame, x="Method", y=metric, color="Method", text=frame[metric].map(pct), color_discrete_sequence=PALETTE)
        fig.update_yaxes(range=[0, 1], tickformat=".0%")
        st.plotly_chart(plotly_theme(fig, 330), use_container_width=True)
        st.dataframe(frame, hide_index=True, use_container_width=True)
        st.caption(f"Fixed test sample: {continual.get('test_images', '—')} images. Fisher estimate uses {continual.get('fisher', {}).get('sample_count', continual.get('fisher', {}).get('samples', '—'))} old-task training examples. The table distinguishes old-task accuracy with a five-way decision from old cases in the six-way classifier; the latter includes class-5 competition. Bootstrap intervals, per-class scores, and runtime are in the report.")
        detail = pd.DataFrame([{"Method": row.get("display_name", key), "Old-task forgetting (five-way)": row.get("old_task_forgetting_5way"), "Old-task retention": row.get("old_task_accuracy_5way"), "Class-5 recall": row.get("class5_recall")} for key, row in method_rows.items()])
        left, right = st.columns(2)
        with left:
            fig = px.bar(detail, x="Method", y="Old-task forgetting (five-way)", color="Method", text=detail["Old-task forgetting (five-way)"].map(lambda value: f"{value:+.1%}"), color_discrete_sequence=PALETTE)
            fig.update_yaxes(tickformat=".0%", zeroline=True, zerolinecolor=COLORS["ink"])
            fig.update_layout(title="Old-task forgetting (positive means loss)")
            st.plotly_chart(plotly_theme(fig, 315), use_container_width=True)
        with right:
            fig = px.scatter(detail, x="Old-task retention", y="Class-5 recall", color="Method", text="Method", color_discrete_sequence=PALETTE)
            fig.update_xaxes(range=[0, 1], tickformat=".0%")
            fig.update_yaxes(range=[0, 1], tickformat=".0%")
            fig.update_layout(title="Old-task retention versus class-5 acquisition")
            st.plotly_chart(plotly_theme(fig, 315), use_container_width=True)
        recall_rows = []
        for key, row in method_rows.items():
            for class_id, scores in row.get("per_class", {}).items():
                recall_rows.append({"Method": row.get("display_name", key), "Class": f"Class {class_id}", "Recall": scores.get("recall")})
        if recall_rows:
            recall_frame = pd.DataFrame(recall_rows)
            heat = recall_frame.pivot(index="Method", columns="Class", values="Recall")
            fig = px.imshow(heat, text_auto=".0%", color_continuous_scale=[[0, COLORS["sand"]], [.55, COLORS["blue_light"]], [1, COLORS["plum"]]], zmin=0, zmax=1, aspect="auto", title="Per-class recall on the fixed test set")
            st.plotly_chart(plotly_theme(fig, 340), use_container_width=True)
    else:
        ewc = continual.get("ewc_replay", {})
        replay = continual.get("replay_only_control", {})
        c = st.columns(4)
        c[0].metric("Old-class accuracy before", pct(continual.get("known_class_accuracy_before")))
        c[1].metric("Old-class accuracy after EWC + replay", pct(ewc.get("old_class_accuracy")))
        c[2].metric("4-class balanced accuracy · EWC", pct(ewc.get("four_class_balanced_accuracy")))
        c[3].metric("4-class balanced accuracy · replay", pct(replay.get("four_class_balanced_accuracy")))
        comparison = pd.DataFrame([
            {"Method": "EWC + replay", "Old-class accuracy": ewc.get("old_class_accuracy"), "4-class balanced accuracy": ewc.get("four_class_balanced_accuracy"), "4-class macro F1": ewc.get("four_class_macro_f1")},
            {"Method": "Replay-only control", "Old-class accuracy": replay.get("old_class_accuracy"), "4-class balanced accuracy": replay.get("four_class_balanced_accuracy"), "4-class macro F1": replay.get("four_class_macro_f1")},
        ])
        melt = comparison.melt(id_vars="Method", var_name="Metric", value_name="Score")
        fig = px.bar(melt, x="Metric", y="Score", color="Method", barmode="group", text=melt.Score.map(pct), color_discrete_map={"EWC + replay": COLORS["plum"], "Replay-only control": COLORS["blue"]})
        fig.update_yaxes(range=[0, 1], tickformat=".0%")
        st.plotly_chart(plotly_theme(fig, 350), use_container_width=True)
        st.caption(f"The saved run evaluated {continual.get('test_images', '—')} images and retained old-class accuracy at {pct(continual.get('known_class_accuracy_before'))} for both methods. This earlier run is retained as smoke-test history and is not the larger four-method rerun.")


else:
    heading("Visual library", "Saved visual outputs from Adaptive Clinical AI and the RareSight split-quality analysis.")
    figures = []
    figures += [(f"Annotation · {p.stem.replace('_', ' ')}", p) for p in sorted((EXP1 / "results/figures").glob("*.png"))]
    figures += [(f"Reliability · {p.stem.replace('_', ' ')}", p) for p in sorted((EXP2 / "results/figures").glob("*.png"))]
    figures += [(f"Onboarding · {p.stem.replace('_', ' ')}", p) for p in sorted((EXP3 / "results/figures").glob("*.png"))]
    pilot = EXP2 / "results/stakeholder_charts/open-set-deferral-pilot.png"
    if pilot.is_file():
        figures.append(("Reliability · open-set deferral pilot", pilot))
    tsne = ASSET_DIR / "raresight_eb3_tsne.png"
    if tsne.is_file():
        figures.append(("RareSight · EfficientNet-B3 t-SNE split-quality view", tsne))
    figures += [(f"RareSight · {p.stem.replace('_', ' ')}", p) for p in sorted((Path(__file__).resolve().parent / "data/continual_retest_class5/figures").glob("*.png"))]
    image_gallery(figures, columns=2)
    st.caption("The RareSight t-SNE image is included as a static project artifact; interactive filtering applies to the experiment charts built from the saved result tables.")


def timing_chart(cpu_data, gpu_data):
    rule()
    heading("CPU and GPU timing comparison", "All timed training runs use 100 episodes. Chroma registration uses an ephemeral index; no persistent database was changed by this benchmark.")
    if not cpu_data:
        st.info("CPU timing JSON was not found.")
        return
    rows = []
    labels = {
        "projection_50": "Projection · 50 supports",
        "full_backbone_50": "Full backbone · 50 supports",
        "projection_minimal_3": "Projection · minimal 3",
    }
    for device, data in (("CPU", cpu_data), ("T4 GPU", gpu_data)):
        if not data:
            continue
        for key, label in labels.items():
            record = data.get("training", {}).get(key, {})
            sec = record.get("seconds", record.get("seconds_estimate"))
            if sec is not None:
                rows.append({"Device": device, "Strategy": label, "Seconds": float(sec), "Status": record.get("status", "measured")})
    if not gpu_data:
        st.info("CPU measurements are available. Add the GPU timing JSON to the results folder to show the side-by-side comparison.")
    if rows:
        frame = pd.DataFrame(rows)
        fig = px.bar(frame, x="Strategy", y="Seconds", color="Device", barmode="group", text=frame.Seconds.map(lambda s: f"{s:.1f}s"), color_discrete_map={"CPU": COLORS["beige"], "T4 GPU": COLORS["blue"]}, hover_data=["Status"])
        st.plotly_chart(plotly_theme(fig, 390), use_container_width=True)
    if gpu_data:
        cpu_training, gpu_training = cpu_data.get("training", {}), gpu_data.get("training", {})
        compare_keys = ["projection_50", "full_backbone_50", "projection_minimal_3"]
        reductions = []
        for key in compare_keys:
            c, g = cpu_training.get(key, {}).get("seconds"), gpu_training.get(key, {}).get("seconds")
            if c and g:
                reductions.append({"Strategy": labels[key], "CPU seconds": c, "T4 seconds": g, "Speedup": c / g, "Time reduction": 1 - g / c})
        if reductions:
            st.dataframe(pd.DataFrame(reductions), hide_index=True, use_container_width=True, column_config={"Time reduction": st.column_config.NumberColumn(format="%.1%%"), "Speedup": st.column_config.NumberColumn(format="%.2f×")})
            reductions_df = pd.DataFrame(reductions)
            reductions_df["Display strategy"] = reductions_df.apply(lambda row: f"{row['Strategy']} (T4 {row['T4 seconds']:.1f}s)", axis=1)
            stacked = go.Figure()
            stacked.add_bar(
                name="T4 elapsed",
                x=reductions_df["T4 seconds"],
                y=reductions_df["Display strategy"],
                orientation="h",
                marker_color=COLORS["blue"],
                hovertemplate="%{y}<br>T4 elapsed: %{x:.2f}s<extra></extra>",
            )
            stacked.add_bar(
                name="Time saved vs CPU",
                x=reductions_df["CPU seconds"] - reductions_df["T4 seconds"],
                y=reductions_df["Display strategy"],
                orientation="h",
                marker_color=COLORS["beige"],
                text=reductions_df["Time reduction"].map(lambda x: f"−{x:.1%}"),
                textposition="inside",
                hovertemplate="%{y}<br>Saved vs CPU: %{x:.2f}s<extra></extra>",
            )
            stacked.update_layout(barmode="stack", xaxis_title="Elapsed time (seconds)", yaxis_title="", title="T4 time plus time saved relative to CPU")
            st.plotly_chart(plotly_theme(stacked, 330), use_container_width=True)
            fig = px.bar(reductions_df, x="Strategy", y="Time reduction", text=reductions_df["Time reduction"].map(lambda x: f"{x:.1%}"), color_discrete_sequence=[COLORS["rose"]])
            fig.update_yaxes(tickformat=".0%", range=[0, 1])
            st.plotly_chart(plotly_theme(fig, 320), use_container_width=True)
        c = cpu_data.get("chroma", {})
        g = gpu_data.get("chroma", {})
        chroma_rows = []
        for device, payload in (("CPU", c), ("T4 GPU", g)):
            for key, name in (("total_registration_seconds", "Register prototype"), ("end_to_end_test_inference_seconds", "Embed + retrieve 150 queries")):
                if payload.get(key) is not None:
                    chroma_rows.append({"Device": device, "Task": name, "Seconds": payload[key]})
        if chroma_rows:
            fig = px.bar(pd.DataFrame(chroma_rows), x="Task", y="Seconds", color="Device", barmode="group", color_discrete_map={"CPU": COLORS["beige"], "T4 GPU": COLORS["blue"]}, text_auto=".2f")
            st.plotly_chart(plotly_theme(fig, 330), use_container_width=True)
        st.caption(f"Devices: CPU {cpu_data.get('torch_version', '—')} · GPU {gpu_data.get('gpu_name', '—')} ({gpu_data.get('torch_version', '—')}). The minimal-support registration run measures prototype embedding plus Chroma upsert; the figure separates this from tuning.")


if active == "03 · Onboarding":
    timing_chart(cpu, gpu)

st.markdown("<br>", unsafe_allow_html=True)
rule()
