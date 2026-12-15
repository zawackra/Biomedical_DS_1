"""
Rachel Zawacki
EN.585.771.81.FA26 Biomedical Data Science Final Project

References:
    - Yamamoto, S., Nomura, M., & Sano, Y. (1987). AIChE Journal, 33(9), 1426-1434.
    - Brooks, C. A., & Cramer, S. M. (1992). AIChE Journal, 38(12), 1969-1978. (SMA model)
    - Leweke, S., & von Lieres, E. (2018). CADET. Comp. & Chem. Eng., 113. (github.com/cadet)
    - Cock, P. J. A., et al. (2009). Biopython. Bioinformatics, 25(11), 1422-1423.
    - Pedregosa, F., et al. (2011). Scikit-learn. JMLR, 12, 2825-2830.
"""

from io import StringIO
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from scipy.optimize import curve_fit
from Bio import SeqIO
from Bio.SeqUtils.ProtParam import ProteinAnalysis

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.multioutput import MultiOutputRegressor
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.inspection import permutation_importance

st.set_page_config(page_title="Cation-Exchange Antibody Elution Profile Prediction", layout="wide")

#Initial conditions and biopython protein property calculations

cond_to_salt = 10.0
resin_props = {
    "Capto S ImpAct": {"epsilon": 0.40, "lambda_mM": 150.0},
    "POROS XS":       {"epsilon": 0.42, "lambda_mM": 120.0},
    "Fractogel SO3-": {"epsilon": 0.38, "lambda_mM": 180.0},
}
num_cols = [
    "buffer_pH", "mw_kda", "pI", "net_charge_at_pH", "charge_density",
    "gravy", "aromaticity", "frac_helix", "frac_turn", "frac_sheet",
    "pct_basic_KRH", "pct_acidic_DE"
]
cat_cols = ["resin", "construct_type"]
required_csv_cols = [
    "construct_id", "construct_type", "fasta_seq", "resin",
    "buffer_pH", "start_salt_mM", "end_salt_mM", "gradient_cv", "elution_cond_mS_cm"
]

def extract_biopython_features(fasta_text, buffer_pH):
    text = str(fasta_text).replace("\\n", "\n").strip()
    seq = "".join(str(r.seq).upper() for r in SeqIO.parse(StringIO(text), "fasta"))

    pa = ProteinAnalysis(seq)
    n = len(seq)
    net_charge = pa.charge_at_pH(buffer_pH)
    helix, turn, sheet = pa.secondary_structure_fraction()

    return {
        "mw_kda": pa.molecular_weight() / 1000.0,
        "pI": pa.isoelectric_point(),
        "net_charge_at_pH": net_charge,
        "charge_density": net_charge / n,
        "gravy": pa.gravy(),
        "aromaticity": pa.aromaticity(),
        "frac_helix": helix,
        "frac_turn": turn,
        "frac_sheet": sheet,
        "pct_basic_KRH": (seq.count("K") + seq.count("R") + seq.count("H")) / n,
        "pct_acidic_DE": (seq.count("D") + seq.count("E")) / n,
    }

#Yamamoto equation for chromatogram plotting

def yamamoto_elution_salt(i0, i_end, grad_cv, nu, log10_keq, epsilon, lambda_mM):
    gh = ((i_end - i0) / grad_cv) * epsilon
    phi = (1.0 - epsilon) / epsilon
    k_eq = 10.0 ** log10_keq
    term = (i0 ** (nu + 1.0)) + gh * phi * k_eq * (lambda_mM ** nu) * (nu + 1.0)
    return np.power(np.maximum(term, 1e-12), 1.0 / (nu + 1.0))

#Data wrangling 

@st.cache_data
def clean_and_fit_data(df):
    clean_df = df.dropna(subset=required_csv_cols).drop_duplicates().copy()
    clean_df = clean_df[clean_df["elution_cond_mS_cm"] > 0]
    clean_df["elution_salt_mM"] = clean_df["elution_cond_mS_cm"] * cond_to_salt

    fitted_rows = []
    group_cols = ["construct_id", "construct_type", "resin", "buffer_pH", "fasta_seq"]

    for (cid, ctype, resin, ph, seq), grp in clean_df.groupby(group_cols):
        if grp["gradient_cv"].nunique() < 2:
            continue

        props = resin_props.get(resin, {"epsilon": 0.40, "lambda_mM": 150.0})
        popt, _ = curve_fit(
            lambda grad_cv, nu, lkeq: yamamoto_elution_salt(
                grp["start_salt_mM"].values, grp["end_salt_mM"].values,
                grad_cv, nu, lkeq, props["epsilon"], props["lambda_mM"]
            ),
            grp["gradient_cv"].values,
            grp["elution_salt_mM"].values,
            p0=[5.0, 1.0],
            bounds=([0.5, -3.0], [20.0, 6.0]),
        )

        feats = extract_biopython_features(seq, ph)
        fitted_rows.append({
            "construct_id": cid, "construct_type": ctype, "resin": resin,
            "buffer_pH": ph, "nu": popt[0], "log10_keq": popt[1], **feats
        })

    return pd.DataFrame(fitted_rows).round(3)

#Sci-kit learn ML models

@st.cache_resource
def train_and_evaluate_models(fitted_df):
    X = fitted_df[num_cols + cat_cols]
    y = fitted_df[["nu", "log10_keq"]]
    groups = fitted_df["construct_id"]
    kfold = GroupKFold(n_splits=min(5, groups.nunique()))

    model_registry = {
        "Ridge Regression":  Ridge(),
        "Random Forest":     RandomForestRegressor(random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42),
        "SVR (RBF Kernel)":  SVR(),
    }

    results, model_comp = {}, []

    for name, estimator in model_registry.items():
        model = Pipeline([
            ("pre", ColumnTransformer([
                ("num", StandardScaler(), num_cols),
                ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
            ])),
            ("reg", MultiOutputRegressor(estimator)),
        ])

        y_pred = np.zeros_like(y.values)
        for train_idx, test_idx in kfold.split(X, y, groups=groups):
            model.fit(X.iloc[train_idx], y.iloc[train_idx])
            y_pred[test_idx] = model.predict(X.iloc[test_idx])

        model.fit(X, y)
        perm = permutation_importance(model, X, y, n_repeats=10, random_state=42)

        model_comp.append({
            "Model": name,
            "MSE": round(mean_squared_error(y, y_pred), 3),
            "MAE": round(mean_absolute_error(y, y_pred), 3),
            "R²": round(r2_score(y, y_pred), 3),
        })

        results[name] = {
            "final_model": model,
            "y_test": y,
            "y_pred": y_pred,
            "test_resins": fitted_df["resin"].values,
            "feature_importance": perm.importances_mean,
        }

    models_df = pd.DataFrame(model_comp).sort_values("R²", ascending=False).reset_index(drop=True)
    return results, models_df

#Streamlit code

st.title("Cation-Exchange Elution Profile Prediction")
st.caption("Predict the CEX elution profile for an antibody construct based on calculated biopython protein properties and predicted Yamamoto LGE and SMA variables.")

with st.sidebar:
    st.header("Data Source")
    data_mode = st.radio("Training Dataset", ["Demo Dataset", "Upload CSV"])
    if data_mode == "Upload CSV":
        uploaded = st.file_uploader("Upload CSV", type=["csv"])
        if uploaded is None:
            st.stop()
        raw_df = pd.read_csv(uploaded)
    else:
        raw_df = pd.read_csv("mock_cex_experiments.csv") #I had gemini generate this mock data set for me based on my typical experimental outcomes since I could not include any internal work data
        st.download_button("Download CSV Template", raw_df.to_csv(index=False),
                           file_name="cex_historical_template.csv", mime="text/csv")

fitted_df = clean_and_fit_data(raw_df)
model_results, models_df = train_and_evaluate_models(fitted_df)

best_model_name = models_df["Model"].iloc[0]
best_r2 = models_df["R²"].iloc[0]

sel_col1, sel_col2 = st.columns([1.2, 2.0])
with sel_col1:
    active_name = st.selectbox("Select ML Model", models_df["Model"].tolist(), index=0)
with sel_col2:
    st.markdown(f"<br>**Top Performing Model:** {best_model_name} (R² = {best_r2:.3f})", unsafe_allow_html=True)

active = model_results[active_name]
tab1, tab2 = st.tabs(["New Construct Prediction", "Model Comparison and Data Visualization"])

#Fasta protein property calculation and elution profile prediction

with tab1:
    col_in, col_out = st.columns([1.05, 1.35], gap="large")

    example_antibodies = {
        "Demo Antibody A — Standard IgG1": (
            ">Candidate_A_VH\n"
            "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCARGGRKRYFDYWGQGTLVTVSS\n"
            ">Candidate_A_VL\n"
            "DIQMTQSPSSLSASVGDRVTITCRASQSISSYLNWYQQKPGKAPKLLIYAASSLQSGVPSRFSGSGSGTDFTLTISSLQPEDFATYYCQQSYSTPLTFGQGTKVEIK"
        ),
        "Demo Antibody B — High-pI (Tighter Binder)": (
            ">Candidate_B_VH\n"
            "EVQLVESGGGLVQPGGSLRLSCAASGFTFSRKAMSWVRQAPGKGLEWVSKISGRGGKTYYARSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCARGGRKRYKRYWGQGTLVTVSS\n"
            ">Candidate_B_VL\n"
            "DIQMTQSPSSLSASVGDRVTITCRASQRISSKLNWYQQKPGKAPKLLIYKASSLQSGVPSRFSGSGSGTDFTLTISSLQPEDFATYYCQQSYKRPLTFGQGTKVEIK"
        ),
    }

    with col_in:
        st.subheader("Antibody Sequence Input")
        input_mode = st.radio("Select sequence", ["Use Example Antibody", "Upload FASTA File"], horizontal=True)

        fasta_input = None
        if input_mode == "Use Example Antibody":
            selected_preset = st.selectbox("Select Example Antibody", list(example_antibodies.keys()))
            fasta_input = example_antibodies[selected_preset]
            with st.expander("View FASTA Sequence"):
                st.code(fasta_input, language=None)
        else:
            uploaded_fasta = st.file_uploader("Upload FASTA (.fasta, .fa, .txt)", type=["fasta", "fa", "txt"])
            if uploaded_fasta is not None:
                fasta_input = uploaded_fasta.read().decode("utf-8")

        st.markdown("---")
        st.subheader("Experimental Inputs")

        c1, c2 = st.columns(2)
        sel_resin = c1.selectbox("Resin", sorted(fitted_df["resin"].unique()))
        sel_ctype = c2.selectbox("Construct Type", sorted(fitted_df["construct_type"].unique()))
        sel_ph = c1.slider("Buffer pH", 4.5, 7.0, 5.5, 0.1)
        sel_grad_cv = c2.slider("Gradient Length (Column Volumes)", 5.0, 40.0, 20.0, 1.0)
        sel_i0 = c1.number_input("Start Salt (mM)", value=50.0, step=10.0)
        sel_iend = c2.number_input("End Salt (mM)", value=500.0, step=25.0)

        if fasta_input:
            feats = extract_biopython_features(fasta_input, sel_ph)
            st.markdown("---")
            st.subheader("Calculated Biopython Properties")
            s1, s2, s3 = st.columns(3)
            s1.metric("Isoelectric Point (pI)", f"{feats['pI']:.2f}")
            s2.metric(f"Charge @ pH {sel_ph:.1f}", f"{feats['net_charge_at_pH']:+.1f}")
            s3.metric("V-Region MW", f"{feats['mw_kda']:.1f} kDa")

            s4, s5, _ = st.columns(3)
            s4.metric("GRAVY", f"{feats['gravy']:.2f}")
            s5.metric("Aromaticity", f"{feats['aromaticity']:.3f}")
        else:
            st.info("Upload a FASTA file above to calculate protein properties and predict elution.")

    with col_out:
        if fasta_input:
            X_new = pd.DataFrame([{**feats, "buffer_pH": sel_ph, "resin": sel_resin, "construct_type": sel_ctype}])
            pred_nu, pred_lkeq = active["final_model"].predict(X_new)[0]
            props = resin_props.get(sel_resin, {"epsilon": 0.40, "lambda_mM": 150.0})
            pred_salt = float(yamamoto_elution_salt(sel_i0, sel_iend, sel_grad_cv, pred_nu, pred_lkeq, props["epsilon"], props["lambda_mM"]))

            st.subheader("Yamamoto Elution Model")

            pred_keq = 10.0 ** pred_lkeq
            keq_display = f"{pred_keq:.2e}" if (pred_keq >= 1000 or pred_keq < 0.01) else f"{pred_keq:.2f}"

            m1, m2 = st.columns(2)
            m1.metric("Characteristic Charge (ν)", f"{pred_nu:.2f}")
            m2.metric("Binding Affinity (K_eq)", keq_display)

            st.latex(
                r"I_R = \left[ I_0^{\textcolor{#1f77b4}{\nu} + 1} + "
                r"GH \cdot \phi \cdot \textcolor{#d62728}{K_{\text{eq}}} \cdot "
                r"\Lambda^{\textcolor{#1f77b4}{\nu}} \cdot (\textcolor{#1f77b4}{\nu} + 1) "
                r"\right]^{\frac{1}{\textcolor{#1f77b4}{\nu} + 1}}"
            )

            if st.button("Plot Chromatogram", type="primary"):
                if pred_salt > sel_iend:
                    st.warning("Predicted elution exceeds End Salt — antibody remains bound to the column. Try increasing End Salt or Buffer pH.")

                cv_axis = np.linspace(0, sel_grad_cv, 300)
                salt_axis = sel_i0 + (sel_iend - sel_i0) * (cv_axis / sel_grad_cv)
                elution_cv = sel_grad_cv * (pred_salt - sel_i0) / (sel_iend - sel_i0)
                sigma = max(0.35, 0.04 * sel_grad_cv)
                uv = 450.0 * np.exp(-0.5 * ((cv_axis - elution_cv) / sigma) ** 2)

                start_cv = max(0.0, elution_cv - 2.5 * sigma)
                start_cond = (sel_i0 + (sel_iend - sel_i0) * (start_cv / sel_grad_cv)) / cond_to_salt

                fig_sim = go.Figure()
                fig_sim.add_trace(go.Scatter(x=cv_axis, y=uv, name="Simulated UV280 (mAU)", line=dict(color="#1f77b4", width=3)))
                fig_sim.add_trace(go.Scatter(x=cv_axis, y=salt_axis / cond_to_salt, name="Conductivity (mS/cm)", yaxis="y2", line=dict(color="#ff7f0e", dash="dash")))

                if start_cv <= sel_grad_cv:
                    fig_sim.add_vline(x=start_cv, line_dash="dot", line_color="gray", opacity=0.6)
                    fig_sim.add_trace(
                        go.Scatter(
                            x=[start_cv],
                            y=[start_cond],
                            mode="markers+text",
                            name=f"Elution Start ({start_cond:.1f} mS/cm)",
                            text=[f"  {start_cond:.1f} mS/cm  "],
                            textposition="middle right" if start_cv < sel_grad_cv * 0.75 else "middle left",
                            marker=dict(size=11, color="#d62728"),
                            yaxis="y2",
                        )
                    )

                fig_sim.update_layout(
                    title=dict(text=f"Simulated AKTA CEX Chromatogram ({sel_resin}, {sel_grad_cv:.0f} Column Volumes)", y=0.97, yanchor="top"),
                    xaxis_title="Gradient Volume (Column Volumes)",
                    yaxis=dict(title="UV280 (mAU)"),
                    yaxis2=dict(title="Conductivity (mS/cm)", overlaying="y", side="right"),
                    height=440,
                    margin=dict(t=95, b=40, l=40, r=40),
                    legend=dict(orientation="h", y=1.03, yanchor="bottom", x=0.0, xanchor="left"),
                )
                st.plotly_chart(fig_sim, use_container_width=True)

#ML model comparison and feature engineering

with tab2:
    st.subheader("ML Model Comparison")
    st.caption("Performance metrics using K-fold cross-validation with 5 folds")

    b1, b2 = st.columns([1.15, 1.15], gap="large")
    b1.dataframe(models_df, use_container_width=True, hide_index=True)
    fig_bench = px.bar(models_df, x="Model", y="R²", title="Model R² Comparison")
    fig_bench.update_layout(height=270, margin=dict(t=35, b=20, l=30, r=20), yaxis_title="R²")
    b2.plotly_chart(fig_bench, use_container_width=True)

    st.divider()
    st.subheader("Model Performance and Feature Importance")
    st.caption("Actual versus predicted chromatogram equation constants")

    p1, p2 = st.columns(2)
    y_test_df = active["y_test"]
    y_pred_arr = active["y_pred"]

    for col, col_name, idx, title in [
        (p1, "nu", 0, "Characteristic Charge (ν): Predicted vs Actual"),
        (p2, "log10_keq", 1, "Equilibrium Constant log10(K_eq): Predicted vs Actual"),
    ]:
        fig_p = px.scatter(
            x=y_test_df[col_name], y=y_pred_arr[:, idx], color=active["test_resins"],
            labels={"x": f"Actual {col_name}", "y": f"Predicted {col_name}", "color": "Resin"},
            title=title,
        )
        lims = [min(y_test_df[col_name].min(), y_pred_arr[:, idx].min()),
                max(y_test_df[col_name].max(), y_pred_arr[:, idx].max())]
        fig_p.add_trace(go.Scatter(x=lims, y=lims, mode="lines", line=dict(dash="dash", color="gray"), showlegend=False))
        col.plotly_chart(fig_p, use_container_width=True)

    imp_df = pd.DataFrame({
        "Feature": num_cols + cat_cols,
        "Importance": active["feature_importance"],
    }).sort_values("Importance", ascending=True)

    fig_imp = px.bar(imp_df, x="Importance", y="Feature", orientation="h", title=f"Feature Importance — {active_name}")
    fig_imp.update_layout(height=480, xaxis_title="Importance (Mean R² Drop)", yaxis=dict(dtick=1))
    st.plotly_chart(fig_imp, use_container_width=True)

    st.divider()
    st.subheader("Final Training Data")
    st.caption(f"Final cleaned data for n= **{len(fitted_df)}** antibody constructs.")
    st.dataframe(fitted_df, use_container_width=True, hide_index=True)

#References at bottom of the app

st.divider()
st.markdown(
    """
    <div style="font-size: 0.78rem; color: #666666; line-height: 1.45;">
        <strong>References &amp; Scientific Credits</strong><br>
        • <em>Yamamoto LGE Model:</em> Yamamoto, S., Nomura, M., &amp; Sano, Y. (1987). AIChE Journal, 33(9), 1426–1434.<br>
        • <em>Steric Mass Action (SMA) Isotherm:</em> Brooks, C. A., &amp; Cramer, S. M. (1992). AIChE Journal, 38(12), 1969–1978.<br>
        • <em>CADET Framework:</em> Leweke, S., &amp; von Lieres, E. (2018). Computers &amp; Chemical Engineering, 113, 274–294 (github.com/cadet).<br>
        • <em>Biopython:</em> Cock, P. J. A., et al. (2009). Bioinformatics, 25(11), 1422–1423.<br>
        • <em>Scikit-learn:</em> Pedregosa, F., et al. (2011). Journal of Machine Learning Research, 12, 2825–2830.
    </div>
    """,
    unsafe_allow_html=True,
)