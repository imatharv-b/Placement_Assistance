"""Exploratory Data Analysis walkthrough.

Written as a script with `# %%` cells so it runs both as `python
notebooks/01_exploratory_analysis.py` and as an interactive notebook in
VS Code / Jupyter (right-click -> "Run Current Cell", or convert with
`jupytext --to notebook`). Figures are saved to reports/figures/.
"""
# %%
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.analysis.company_intel import company_overview, rising_skills, skill_demand_trend
from src.analysis.selection_vs_rejection import compare_numeric, compare_skills, round_wise_elimination
from src.data.preprocess import load_processed, student_table

sns.set_theme(style="whitegrid")
pd.set_option("display.width", 200)

FIG_DIR = ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def save(name: str) -> None:
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"{name}.png", dpi=120, bbox_inches="tight")
    print(f"  saved reports/figures/{name}.png")
    plt.close()


# %% [markdown]
# ## 1. Load and inspect

# %%
df = load_processed()
students = student_table(df)

print(f"Drive records : {len(df):,}")
print(f"Students      : {len(students):,}")
print(f"Companies     : {df['company'].nunique()}")
print(f"Years         : {int(df['drive_year'].min())}–{int(df['drive_year'].max())}")
print(f"\nDrive-level selection rate  : {df['is_selected'].mean():.1%}")
print(f"Student-level placement rate: {students['ever_placed'].mean():.1%}")
print("\nOutcome distribution:")
print(df["outcome"].value_counts())

# %%
print("\nMissing values per column (top 10):")
print(df.isna().sum().sort_values(ascending=False).head(10))

print("\nNumeric summary:")
print(df[["cgpa", "dsa_score", "aptitude_score", "communication_score",
          "num_projects", "num_internships", "num_certifications"]].describe().T)

# %% [markdown]
# ## 2. Distributions of the core attributes

# %%
cols = ["cgpa", "dsa_score", "aptitude_score", "communication_score",
        "num_projects", "num_internships"]
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, col in zip(axes.ravel(), cols):
    sns.histplot(data=students, x=col, hue=None, kde=True, ax=ax, color="#2da44e")
    ax.set_title(col.replace("_", " ").title())
fig.suptitle("Cohort attribute distributions", fontsize=14)
save("01_distributions")

# %% [markdown]
# ## 3. Who gets placed?
# Split each attribute by outcome. The wider the separation, the more that
# attribute mattered.

# %%
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, col in zip(axes.ravel(), cols):
    sns.boxplot(data=students, x="ever_placed", y=col, ax=ax, palette=["#cf222e", "#2da44e"], hue="ever_placed", legend=False)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Not placed", "Placed"])
    ax.set_xlabel("")
    ax.set_title(col.replace("_", " ").title())
fig.suptitle("Attributes by placement outcome", fontsize=14)
save("02_outcome_split")

# %% [markdown]
# ## 4. Correlation structure
# Note these attributes are correlated with each other, not just with the
# outcome — which is why the ML model uses them jointly rather than one at a time.

# %%
numeric = students[cols + ["tenth_pct", "twelfth_pct", "backlogs", "num_skills",
                           "skill_breadth", "ever_placed"]]
plt.figure(figsize=(11, 8))
sns.heatmap(numeric.corr(numeric_only=True), annot=True, fmt=".2f", cmap="RdYlGn", center=0,
            square=True, cbar_kws={"shrink": 0.8})
plt.title("Correlation between student attributes and placement")
save("03_correlation")

# %% [markdown]
# ## 5. Branch and company patterns

# %%
by_branch = (
    students.groupby("branch")
    .agg(students=("student_id", "size"), placement_rate=("ever_placed", "mean"))
    .sort_values("placement_rate", ascending=False)
)
print(by_branch)

plt.figure(figsize=(10, 5))
sns.barplot(x=by_branch["placement_rate"], y=by_branch.index, color="#2da44e")
plt.xlabel("Placement rate")
plt.ylabel("")
plt.title("Placement rate by branch")
save("04_branch")

# %%
overview = company_overview(df)
print(overview.to_string(index=False))

plt.figure(figsize=(10, 6))
sns.scatterplot(data=overview, x="selection_rate", y="median_package_lpa",
                size="applicants", sizes=(40, 400), color="#2da44e", legend=False)
for _, r in overview.iterrows():
    plt.annotate(r["company"], (r["selection_rate"], r["median_package_lpa"]),
                 fontsize=8, xytext=(4, 4), textcoords="offset points")
plt.xlabel("Selection rate")
plt.ylabel("Median package (LPA)")
plt.title("Company selectivity vs package")
save("05_company_scatter")

# %% [markdown]
# ## 6. What separated selected from rejected candidates
# Compared only against candidates who were shortlisted, so eligibility
# filtering does not inflate every gap.

# %%
cmp = compare_numeric(df)
print(cmp.to_string(index=False))

plt.figure(figsize=(10, 5))
sns.barplot(data=cmp, x="discriminative_power", y="feature", color="#2da44e")
plt.xlabel("Discriminative power (0 = made no difference, 1 = perfect separator)")
plt.ylabel("")
plt.title("Which factors actually separated outcomes")
save("06_discriminative_power")

# %% [markdown]
# ## 7. A single company in depth

# %%
target = overview.sort_values("applicants", ascending=False)["company"].iloc[0]
print(f"=== {target} ===\n")

print("Skills over-represented among selections:")
print(compare_skills(df, target).head(10).to_string(index=False))

print("\nRound-wise elimination:")
print(round_wise_elimination(df, target).to_string(index=False))

# %% [markdown]
# ## 8. Skill demand over time

# %%
trend = skill_demand_trend(df, top_n=8)
if not trend.empty:
    trend.plot(figsize=(11, 6), marker="o")
    plt.ylabel("Share of selected candidates")
    plt.xlabel("Year")
    plt.title("Skill demand among selected candidates")
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    save("07_skill_trend")

print("\nFastest-rising skills:")
print(rising_skills(df).head(10).to_string(index=False))

# %% [markdown]
# ## 9. Model performance and explanations

# %%
from src.models.explain import global_importance
from src.models.predict import load_model

for target_name in ("readiness", "drive"):
    bundle = load_model(target_name)
    m = bundle.metrics
    print(f"\n{target_name}: {bundle.name}")
    print(f"  ROC-AUC {m['roc_auc']:.3f} | Accuracy {m['accuracy']:.3f} "
          f"| F1 {m['f1']:.3f} | Brier {m['brier']:.3f}")

# %%
imp = global_importance("readiness", df)
plt.figure(figsize=(10, 6))
sns.barplot(data=imp, x="importance", y="label", color="#2da44e")
plt.xlabel(imp.attrs.get("method", "Importance"))
plt.ylabel("")
plt.title("What drives placement outcomes")
save("08_feature_importance")

print("\nDone. Figures written to reports/figures/")
