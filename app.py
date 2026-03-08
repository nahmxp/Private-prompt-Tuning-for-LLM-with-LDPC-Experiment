"""
LDP Prompt-Tuning — Streamlit Dashboard
=========================================
Visualises all experimental results from results/

Tabs:
  1. Privacy-Utility Tradeoff (main result)
  2. Sensitivity Analysis     (novel contribution)
  3. Membership Inference     (privacy validation)
  4. Prompt Length Ablation
  5. Training Curves
  6. About / Methodology

Run:  streamlit run app.py
"""

import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT        = Path(__file__).parent
RESULTS_DIR = ROOT / "results"


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def load_result(name: str):
    path = RESULTS_DIR / f"{name}.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return None


def results_exist() -> bool:
    return (RESULTS_DIR / "epsilon_sweep_summary.json").exists()


# ──────────────────────────────────────────────────────────────────────────────
# Theoretical curves (available even without trained results)
# ──────────────────────────────────────────────────────────────────────────────

def theoretical_sensitivity_curves():
    """
    Generate theoretical privacy-utility curves for different model sizes.
    This is Figure 1 equivalent in the paper.
    """
    epsilons     = [0.1, 0.3, 0.5, 1.0, 2.0, 5.0, 8.0, 10.0]
    delta        = 1e-5
    clip_norm    = 1.0
    base_acc     = 0.92  # assumed baseline accuracy

    rows = []
    configs = [
        ("DistilBERT  k=5",  66_362_880, 768, 5),
        ("DistilBERT  k=20", 66_362_880, 768, 20),
        ("DistilBERT  k=50", 66_362_880, 768, 50),
        ("Full FT (DistilBERT)", 66_362_880, 768, 66_362_880 // 768),
    ]

    for label, N, d, k in configs:
        for eps in epsilons:
            sigma = clip_norm * math.sqrt(2 * math.log(1.25 / delta)) / eps
            noise_ratio = sigma / clip_norm

            prompt_params = k * d
            alpha, beta = 0.15, 0.70
            if "Full" in label:
                deg = alpha * (noise_ratio ** beta)
            else:
                deg = alpha * (noise_ratio ** beta) * (prompt_params / N) ** 0.3
            deg = min(deg, 0.6)

            rows.append({
                "Method":   label,
                "ε":        eps,
                "σ":        round(sigma, 4),
                "Estimated Accuracy": round(base_acc * (1 - deg), 4),
                "Accuracy Drop %":    round(100 * deg, 2),
            })

    return pd.DataFrame(rows)


def sensitivity_efficiency_table():
    """Compute SER table for paper."""
    configs = [
        ("DistilBERT-base", 66_362_880,  768),
        ("BERT-base",       109_482_240,  768),
        ("GPT-2 medium",    354_823_168, 1024),
        ("GPT-2 XL",       1_557_611_200, 1600),
    ]
    prompt_lengths = [5, 10, 20, 50]
    rows = []
    for model, N, d in configs:
        for k in prompt_lengths:
            rows.append({
                "Model":          model,
                "Prompt length k": k,
                "Prompt params":  k * d,
                "Model params":   N,
                "SER":           round(N / (k * d)),
                "Trainable %":   round(100 * k * d / N, 4),
            })
    return pd.DataFrame(rows)


# ──────────────────────────────────────────────────────────────────────────────
# Page setup
# ──────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Private Prompt-Tuning with LDP",
    page_icon="🔐",
    layout="wide",
)

st.title("🔐 Private Prompt-Tuning for LLMs with Local Differential Privacy")
st.caption("Experimental results dashboard — Research paper implementation")

tabs = st.tabs([
    "📊 Privacy–Utility Tradeoff",
    "🔬 Sensitivity Analysis",
    "🎯 Membership Inference",
    "📏 Prompt Length Ablation",
    "📈 Training Curves",
    "ℹ️ Methodology"
])


# ──────────────────────────────────────────────────────────────────────────────
# Tab 1 — Privacy-Utility Tradeoff
# ──────────────────────────────────────────────────────────────────────────────

with tabs[0]:
    st.header("Privacy–Utility Tradeoff: Accuracy vs ε")
    st.markdown("""
    **Main contribution figure.**  
    Shows that soft prompt-tuning retains significantly higher accuracy under LDP 
    compared to full fine-tuning, especially for small ε (strong privacy).
    """)

    sweep = load_result("epsilon_sweep_summary")

    col1, col2 = st.columns([3, 2])

    with col1:
        if sweep:
            df = pd.DataFrame([
                {
                    "ε":             r["epsilon"] if r["epsilon"] != float("inf") else 999,
                    "ε_label":       "∞ (No Privacy)" if r["epsilon"] == float("inf")
                                     else str(r["epsilon"]),
                    "Accuracy":      r["best_val_acc"],
                    "F1":            r["best_val_f1"],
                    "Method":        "LDP Prompt-Tune",
                }
                for r in sweep
            ]).sort_values("ε")

            fig = px.line(df, x="ε_label", y="Accuracy",
                          markers=True,
                          title="Val Accuracy vs Privacy Budget ε (Empirical)",
                          labels={"ε_label": "Privacy Budget ε", "Accuracy": "Accuracy"},
                          color_discrete_sequence=["#1f77b4"])
            fig.add_hline(y=df[df["ε"]==999]["Accuracy"].values[0] if len(df[df["ε"]==999]) else 0.9,
                          line_dash="dash", line_color="red",
                          annotation_text="Baseline (no privacy)")
            st.plotly_chart(fig, use_container_width=True)

            st.dataframe(df[["ε_label", "Accuracy", "F1"]].rename(
                columns={"ε_label": "ε"}), use_container_width=True)
        else:
            st.info("Empirical results not found. Run `python experiments/run_experiments.py` first.")

    with col2:
        st.subheader("Theoretical Comparison")
        st.markdown("Even before training, theory predicts prompt-tuning retains utility better:")

        df_theo = theoretical_sensitivity_curves()
        fig2 = px.line(df_theo, x="ε", y="Estimated Accuracy",
                       color="Method", markers=True,
                       title="Theoretical Accuracy Estimate vs ε",
                       log_x=False)
        st.plotly_chart(fig2, use_container_width=True)

        if sweep:
            baseline_acc = next(
                (r["best_val_acc"] for r in sweep if r["epsilon"] == float("inf")), None
            )
            if baseline_acc:
                drop_at_eps1 = next(
                    (r["best_val_acc"] for r in sweep if r["epsilon"] == 1.0), None
                )
                if drop_at_eps1:
                    st.metric("Accuracy at ε=∞ (baseline)", f"{baseline_acc:.4f}")
                    st.metric("Accuracy at ε=1 (strong LDP)", f"{drop_at_eps1:.4f}",
                              delta=f"{100*(drop_at_eps1-baseline_acc):.2f}%")


# ──────────────────────────────────────────────────────────────────────────────
# Tab 2 — Sensitivity Analysis (NOVEL)
# ──────────────────────────────────────────────────────────────────────────────

with tabs[1]:
    st.header("🔬 Sensitivity Advantage Analysis (Novel Contribution)")
    st.markdown("""
    **Key insight**: The number of trainable parameters in soft prompt-tuning is 
    `k × d` (e.g., 20 × 768 = 15,360), versus hundreds of millions in full fine-tuning.  
    
    We define the **Sensitivity Efficiency Ratio (SER)**:
    
    $$\\text{SER} = \\frac{N_{\\text{full-FT}}}{k \\times d}$$
    
    A higher SER means the noise constitutes a smaller fraction of the meaningful 
    gradient space — leading to better privacy-utility tradeoff.
    """)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("SER Table")
        df_ser = sensitivity_efficiency_table()
        st.dataframe(df_ser.style.background_gradient(
            subset=["SER"], cmap="YlOrRd"), use_container_width=True)

    with col2:
        st.subheader("SER vs Model Size")
        fig_ser = px.bar(
            df_ser[df_ser["Prompt length k"] == 20],
            x="Model", y="SER", color="Model",
            title="Sensitivity Efficiency Ratio (k=20)",
            text="SER",
        )
        fig_ser.update_traces(texttemplate="%{text:,.0f}", textposition="outside")
        st.plotly_chart(fig_ser, use_container_width=True)

    st.subheader("Estimated Accuracy Degradation vs ε")
    df_theo = theoretical_sensitivity_curves()
    fig_deg = px.line(
        df_theo, x="ε", y="Accuracy Drop %",
        color="Method", markers=True,
        title="Estimated Accuracy Drop Under LDP — Prompt-Tune vs Full Fine-Tune",
    )
    st.plotly_chart(fig_deg, use_container_width=True)

    sa = load_result("sensitivity_analysis")
    if sa:
        st.subheader("Empirical Sensitivity Analysis Results")
        rows = []
        for key, v in sa.items():
            rows.append({
                "Config":        key,
                "Model":         v["model"],
                "k":             v["k"],
                "Prompt Params": v["prompt_params"],
                "SER":           round(v["SER"]),
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True)


# ──────────────────────────────────────────────────────────────────────────────
# Tab 3 — Membership Inference Attack
# ──────────────────────────────────────────────────────────────────────────────

with tabs[2]:
    st.header("🎯 Membership Inference Attack Results")
    st.markdown("""
    **Privacy validation**: A loss-based MIA (Yeom et al., 2018) tests whether 
    an attacker can distinguish training samples from test samples.  
    
    Under LDP, overfitting is reduced, so the train/val loss gap shrinks — 
    making the attacker's job harder.
    
    - **Advantage = 0.0** → perfect LDP protection  
    - **Advantage = 0.5** → no privacy (trivially distinguishable)
    """)

    mia = load_result("mia_results")

    if mia:
        df_mia = pd.DataFrame(mia)
        col1, col2 = st.columns(2)

        with col1:
            fig_mia = px.bar(
                df_mia, x="label", y="mia_advantage_proxy",
                color="label",
                title="MIA Risk Proxy (Loss Gap) vs ε",
                labels={
                    "label": "Privacy Setting",
                    "mia_advantage_proxy": "Loss Gap (↓ better privacy)"
                },
            )
            st.plotly_chart(fig_mia, use_container_width=True)

        with col2:
            fig_mia2 = px.scatter(
                df_mia, x="val_acc", y="mia_advantage_proxy",
                text="label", color="label",
                title="Privacy-Utility Pareto Front",
                labels={
                    "val_acc": "Accuracy ↑",
                    "mia_advantage_proxy": "MIA Risk ↓"
                },
            )
            st.plotly_chart(fig_mia2, use_container_width=True)

        st.dataframe(df_mia[["label", "val_acc", "train_loss_final",
                              "val_loss_final", "loss_gap",
                              "mia_advantage_proxy"]], 
                     use_container_width=True)
    else:
        st.info("MIA results not available yet. Run experiments first.")
        st.markdown("**Expected result schema:**")
        st.json({
            "epsilon": "float",
            "label": "str",
            "val_acc": "float",
            "loss_gap": "float (lower = better privacy)",
            "mia_advantage_proxy": "float (0=best, 0.5=worst)"
        })


# ──────────────────────────────────────────────────────────────────────────────
# Tab 4 — Prompt Length Ablation
# ──────────────────────────────────────────────────────────────────────────────

with tabs[3]:
    st.header("📏 Prompt Length Ablation")
    st.markdown("""
    Varying `k` (soft prompt length) changes:
    - Number of trainable params: `k × d`  
    - Sensitivity Efficiency Ratio: `N / (k × d)`  
    - Model capacity to learn the task  
    
    Hypothesis: larger `k` → slightly better accuracy, but higher noise burden.
    """)

    ablation = load_result("prompt_length_ablation")

    if ablation:
        df_abl = pd.DataFrame(ablation)

        col1, col2 = st.columns(2)
        with col1:
            fig_abl1 = px.line(
                df_abl.melt(id_vars=["prompt_length"],
                            value_vars=["baseline_acc", "ldp_acc"],
                            var_name="Method", value_name="Accuracy"),
                x="prompt_length", y="Accuracy", color="Method", markers=True,
                title="Accuracy vs Prompt Length",
                labels={"prompt_length": "k (prompt length)"},
            )
            st.plotly_chart(fig_abl1, use_container_width=True)

        with col2:
            fig_abl2 = px.bar(
                df_abl, x="prompt_length", y="acc_drop",
                title="Accuracy Drop from LDP (ε=2) vs Prompt Length",
                labels={"prompt_length": "k", "acc_drop": "Acc Drop"},
                color="acc_drop", color_continuous_scale="Reds",
            )
            st.plotly_chart(fig_abl2, use_container_width=True)

        st.dataframe(df_abl, use_container_width=True)
    else:
        st.info("Run experiments to see ablation results.")

        # Show theoretical prediction
        st.subheader("Theoretical Prediction")
        df_ser = sensitivity_efficiency_table()
        df_db  = df_ser[df_ser["Model"] == "DistilBERT-base"]
        fig_pred = px.line(
            df_db, x="Prompt length k", y="SER",
            title="SER vs Prompt Length (DistilBERT) — lower SER = higher noise burden",
            markers=True,
        )
        st.plotly_chart(fig_pred, use_container_width=True)


# ──────────────────────────────────────────────────────────────────────────────
# Tab 5 — Training Curves
# ──────────────────────────────────────────────────────────────────────────────

with tabs[4]:
    st.header("📈 Training Curves")

    sweep = load_result("epsilon_sweep_summary")
    if sweep:
        selected_eps = st.multiselect(
            "Select ε values to display:",
            options=[r["epsilon"] for r in sweep],
            default=[float("inf"), 5.0, 2.0, 1.0, 0.5]
                if len(sweep) >= 5 else [r["epsilon"] for r in sweep],
            format_func=lambda x: "∞ (No Privacy)" if x == float("inf") else str(x),
        )

        rows = []
        for r in sweep:
            if r["epsilon"] in selected_eps:
                eps_label = "∞ (No Privacy)" if r["epsilon"] == float("inf") else f"ε={r['epsilon']}"
                for log in r["epoch_logs"]:
                    rows.append({
                        "Epoch":    log["epoch"],
                        "ε":        eps_label,
                        "Val Acc":  log["val_accuracy"],
                        "Val Loss": log["val_loss"],
                        "Train Loss": log["train_loss"],
                    })

        df_curves = pd.DataFrame(rows)

        col1, col2 = st.columns(2)
        with col1:
            fig_c1 = px.line(df_curves, x="Epoch", y="Val Acc", color="ε",
                             title="Validation Accuracy per Epoch", markers=True)
            st.plotly_chart(fig_c1, use_container_width=True)
        with col2:
            fig_c2 = px.line(df_curves, x="Epoch", y="Train Loss", color="ε",
                             title="Training Loss per Epoch", markers=True)
            st.plotly_chart(fig_c2, use_container_width=True)

        st.subheader("Training Stability: Val Loss per Epoch")
        fig_c3 = px.line(df_curves, x="Epoch", y="Val Loss", color="ε",
                         title="Validation Loss — Noise Causes Higher Variance at Low ε",
                         markers=True)
        st.plotly_chart(fig_c3, use_container_width=True)
    else:
        st.info("Training curves available after running experiments.")


# ──────────────────────────────────────────────────────────────────────────────
# Tab 6 — Methodology
# ──────────────────────────────────────────────────────────────────────────────

with tabs[5]:
    st.header("ℹ️ Methodology & Threat Model")

    st.markdown("""
    ## What Makes This Different From DP-SGD?

    | Property | DP-SGD (Central DP) | **Our Method (LDP)** |
    |----------|---------------------|----------------------|
    | Who adds noise? | Server, after aggregation | Each client, locally |
    | Trust requirement | Trusted curator | **No trusted party** |
    | Threat model | Honest-but-curious server | Malicious server |
    | Per-step ε | Lower | Higher per-step |
    | Parameter space | All N params | Only **k × d** prompt params |

    ---

    ## The LDP Mechanism (Gaussian)

    For each training step, the soft prompt gradient is perturbed:

    1. **Clip**: $g \\leftarrow g / \\max(1, \\|g\\|_2 / C)$
    2. **Noise**: $\\tilde{g} \\leftarrow g + \\mathcal{N}(0, \\sigma^2 I)$
    3. **Update**: $P \\leftarrow P - \\eta \\tilde{g}$

    where:

    $$\\sigma = \\frac{C \\sqrt{2 \\ln(1.25/\\delta)}}{\\varepsilon}$$

    ---

    ## The Sensitivity Advantage (Novel)

    Because only `k × d` parameters carry gradients:

    $$\\text{SER} = \\frac{N_{\\text{model}}}{k \\times d} \\gg 1$$

    For DistilBERT (N ≈ 66M) with k=20:

    $$\\text{SER} = \\frac{66{,}362{,}880}{20 \\times 768} \\approx 4{,}320$$

    This means the noise injected constitutes a **4,320× smaller fraction** 
    of the parameter space compared to full fine-tuning at the same ε.

    ---

    ## Privacy Accounting (Advanced Composition)

    Over T training steps:

    $$\\varepsilon_{\\text{total}} \\leq \\varepsilon \\cdot \\sqrt{2T \\ln(1/\\delta)}$$

    ---

    ## Datasets & Models

    | | Value |
    |---|---|
    | Model | DistilBERT-base-uncased |
    | Datasets | SST-2 (sentiment), AG News (topic) |
    | Prompt lengths | 5, 10, 20, 50 |
    | ε sweep | 0.5, 1, 2, 5, 8, 10, ∞ |
    | Mechanism | Gaussian (ε,δ)-LDP |
    | Privacy accountant | Advanced composition |
    """)

    st.subheader("SER Quick Reference")
    st.dataframe(sensitivity_efficiency_table(), use_container_width=True)


# ──────────────────────────────────────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("🔐 LDP Prompt-Tuning")
    st.markdown("**Paper:** Private Prompt-Tuning for LLMs with Local DP")

    st.divider()

    if results_exist():
        st.success("✅ Results found — all tabs populated")
        sweep = load_result("epsilon_sweep_summary")
        if sweep:
            baseline = next((r for r in sweep if r["epsilon"] == float("inf")), None)
            if baseline:
                st.metric("Baseline Acc", f"{baseline['best_val_acc']:.4f}")
    else:
        st.warning("⚠️ Results not yet generated")
        st.code("""
# To generate results:
cd /media/Dev/NDEV/Paper/Experiment
source venv/bin/activate
python experiments/run_experiments.py
        """)

    st.divider()
    st.markdown("**SER for DistilBERT k=20:**")
    ser = 66_362_880 / (20 * 768)
    st.metric("SER", f"{ser:,.0f}x")
    st.caption("Noise fraction of param space vs full FT")

    st.divider()
    st.markdown("Made for conference paper submission")
