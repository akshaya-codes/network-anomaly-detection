
from pathlib import Path
import pandas as pd

RESULTS = Path("results")

SHAP_FILE = RESULTS / "global_shap_importance.csv"
IG_FILE = RESULTS / "selected_features.csv"
RFE_FILE = RESULTS / "rfe_selected_features.csv"
CORR_FILE = RESULTS / "correlation_selected_features.csv"

# Load global SHAP ranking
shap_df = pd.read_csv(SHAP_FILE)
shap_df.columns = shap_df.columns.str.strip()
shap_df = shap_df.sort_values(
    "mean_absolute_shap", ascending=False
).drop_duplicates("feature")

shap_features = shap_df["feature"].astype(str).tolist()

# Load Information Gain selected features
ig_df = pd.read_csv(IG_FILE)
ig_df.columns = ig_df.columns.str.strip()

# Match the original Information Gain experiment: top 20 features.
ig_df = ig_df.sort_values(
    "information_gain_score", ascending=False
).head(20)

ig_features = set(ig_df["feature"].dropna().astype(str))

# Load RFE selected features
rfe_df = pd.read_csv(RFE_FILE)
rfe_df.columns = rfe_df.columns.str.strip()

if "selected" in rfe_df.columns:
    selected = rfe_df["selected"].astype(str).str.strip().str.lower()
    rfe_df = rfe_df[selected.isin(["true", "1", "yes"])]
rfe_features = set(rfe_df["feature"].dropna().astype(str))

# Load correlation-reduction selected features
corr_df = pd.read_csv(CORR_FILE)
corr_df.columns = corr_df.columns.str.strip()
corr_features = set(corr_df["feature"].dropna().astype(str))


def report_overlap(top_n):
    top_features = shap_features[:top_n]
    top_set = set(top_features)

    print(f"\n{'=' * 65}")
    print(f"TOP {top_n} SHAP FEATURES")
    print("=" * 65)

    for feature in top_features:
        methods = []
        if feature in ig_features:
            methods.append("Information Gain")
        if feature in rfe_features:
            methods.append("RFE")
        if feature in corr_features:
            methods.append("Correlation")

        retained = ", ".join(methods) if methods else "None"
        print(f"{feature:<38} | {retained}")

    print("\nOVERLAP SUMMARY")
    for name, selected_features in [
        ("Information Gain", ig_features),
        ("RFE", rfe_features),
        ("Correlation", corr_features),
    ]:
        overlap = top_set & selected_features
        percentage = len(overlap) / len(top_set) * 100
        print(
            f"{name:<20}: {len(overlap):>2}/{top_n} "
            f"({percentage:.1f}%) retained"
        )


print("FEATURE COUNTS")
print(f"Global SHAP ranking:       {len(shap_features)}")
print(f"Information Gain selected: {len(ig_features)}")
print(f"RFE selected:              {len(rfe_features)}")
print(f"Correlation selected:      {len(corr_features)}")

for n in [10, 15, 20]:
    report_overlap(min(n, len(shap_features)))

# Save a full comparison table
comparison = shap_df[["feature", "mean_absolute_shap"]].copy()
comparison["shap_rank"] = range(1, len(comparison) + 1)
comparison["information_gain_selected"] = (
    comparison["feature"].isin(ig_features)
)
comparison["rfe_selected"] = comparison["feature"].isin(rfe_features)
comparison["correlation_selected"] = (
    comparison["feature"].isin(corr_features)
)

output = RESULTS / "shap_selection_comparison.csv"
comparison.to_csv(output, index=False)

print(f"\nFull comparison saved to: {output}")
