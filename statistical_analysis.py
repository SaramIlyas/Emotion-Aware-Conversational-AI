from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import ttest_rel, shapiro, skew, probplot
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

root = Path(__file__).parent
n = 50
conditions = ["Baseline", "Adaptive"]
constructs = ["Empathy", "Trust"]

# Data preparation and participant selection

empathy_ids = ["A333", "A317", "A327", "A328", "A329", "A330", "A331", "A332"]
trust_ids = ["A326", "A318", "A320", "A321", "A322", "A323", "A324", "A325"]
emotions = ["Anger", "Anger", "Fear", "Fear", "Sadness", "Sadness", "Neutral", "Neutral"]

e_cols = [[f"{p}_{i:02d}" for i in range(1, 7)] for p in empathy_ids]
t_cols = [[f"{p}_{i:02d}" for i in (6, 10, 11)] for p in trust_ids]
e_items = [f"E{i}" for i in range(1, 7)]
t_items = [f"T{i}" for i in range(1, 4)]

dataset_path = Path(input("Enter the Excel dataset path: ").strip().strip('"'))
raw = pd.read_excel(dataset_path)
raw["CASE"] = pd.to_numeric(raw["CASE"], errors="coerce")
data = raw.dropna(subset=["CASE"]).copy()
data["CASE"] = data["CASE"].astype(int)
data["LASTDATA"] = pd.to_datetime(data["LASTDATA"], errors="coerce")

if data["CASE"].duplicated().any():
    raise ValueError("Duplicate participant IDs.")

e = [c for cols in e_cols for c in cols]
t = [c for cols in t_cols for c in cols]

numeric = ["FINISHED", "A102", "A319"] + e + t
data[numeric] = data[numeric].apply(pd.to_numeric, errors="coerce")

valid_e = (data[e].ge(1) & data[e].le(101) & data[e].mod(1).eq(0)).all(axis=1)
valid_t = (data[t].ge(1) & data[t].le(7) & data[t].mod(1).eq(0)).all(axis=1)

eligible = data.loc[
    data["MODE"].eq("interview") & data["FINISHED"].eq(1)
    & data["A102"].eq(1) & data["A319"].isin([1, 2])
    & data["LASTDATA"].notna() & valid_e & valid_t
].sort_values(["LASTDATA", "CASE"])

# Selecting the first 50 eligible interviews using LASTDATA as a completion proxy.
selected = eligible.head(n).copy()

if len(selected) != n or selected["A319"].nunique() != 2:
    raise ValueError("Insufficient eligible participants or missing group.")

print("DATA QUALITY")
print(f"Records: {len(data)}, eligible: {len(eligible)}, selected: {len(selected)}")
print("Additional eligible records:", len(eligible) - n)
print("Groups:\n", selected["A319"].value_counts().sort_index())
print("Invalid empathy/trust records:", (~valid_e).sum(), (~valid_t).sum())

print("Recorded survey time (minutes):\n",
      (pd.to_numeric(selected["TIME_SUM"], errors="coerce") / 60).describe().round(2))

print("Identical ratings across all empathy/trust items:",
      selected[e].nunique(axis=1).eq(1).sum(),
      selected[t].nunique(axis=1).eq(1).sum())

rows = []

for _, p in selected.iterrows():
    order = [s.strip() for s in str(p["A701_01"]).split(",")]

    if len(order) != 8 or set(order) != {f"S{i}" for i in range(1, 9)}:
        raise ValueError(f"Invalid presentation order: CASE {p['CASE']}")

    for i in range(8):
        scenario = f"S{i + 1}"
        baseline = (i + 1) % 2 == 2 - int(p["A319"])

        empathy = p[e_cols[i]].to_numpy(dtype=float) - 1
        trust = p[t_cols[i]].to_numpy(dtype=float)

        rows.append({
            "Participant": p["CASE"], "Group": int(p["A319"]),
            "Scenario": scenario, "Emotion": emotions[i],
            "Condition": "Baseline" if baseline else "Adaptive",
            "Empathy": empathy.mean(), "Trust": trust.mean(),
            **dict(zip(e_items, empathy)), **dict(zip(t_items, trust))
        })

scenarios = pd.DataFrame(rows)
counts = pd.crosstab(scenarios["Participant"], scenarios["Condition"])

if len(scenarios) != n * 8 or not counts.eq(4).all().all():
    raise ValueError("Incorrect number of scenario evaluations.")

print("Scenario evaluations:", len(scenarios),
      "| Ratings:", scenarios[e_items + t_items].count().sum())
print("Scenario allocation:\n", pd.crosstab(scenarios["Scenario"], scenarios["Condition"]))


# Descriptive statistics and demographics

scores = scenarios.pivot_table(
    index="Participant", columns="Condition", values=constructs
)

print("\nDESCRIPTIVE STATISTICS")
print(scores.agg(["count", "mean", "std", "median", "min", "max"]).T.round(3).to_string())

demographics = {
    "A203": ["18-24", "25-34", "35-44", "45 or older", "Prefer not to say"],
    "A204": ["Daily", "Several times a week", "Occasionally", "Never"],
    "A205": ["Not familiar", "Slightly familiar", "Moderately familiar", "Extremely familiar"]
}

for column, labels in demographics.items():
    values = pd.to_numeric(selected[column], errors="coerce").map(
        dict(enumerate(labels, 1))).fillna("Missing or unknown")

    counts = values.value_counts()
    print(column, "\n", pd.DataFrame({"N": counts, "%": 100 * counts / n}))

for category in ["Scenario", "Emotion"]:
    print(f"\n{category.upper()} MEANS")
    print(scenarios.groupby([category, "Condition"])[constructs].mean().round(3))


# Internal consistency

def cronbach_alpha(items):
    k = items.shape[1]
    return k / (k - 1) * (1 - items.var().sum() / items.sum(axis=1).var())


print("\nCRONBACH'S ALPHA")

for condition in conditions:
    items = scenarios.loc[
        scenarios["Condition"].eq(condition)
    ].groupby("Participant")[e_items + t_items].mean()

    print(condition,
          "Empathy:", round(cronbach_alpha(items[e_items]), 3),
          "Trust:", round(cronbach_alpha(items[t_items]), 3))


# Primary hypothesis testing, effect sizes and visualisation

results = []
rng = np.random.default_rng(42)

folder = root / "figures_final"
folder.mkdir(exist_ok=True)

groups = selected.set_index("CASE")["A319"]

for construct in constructs:
    b, a = scores[construct]["Baseline"], scores[construct]["Adaptive"]
    d = a - b

    test = ttest_rel(a, b)
    normality = shapiro(d)

    # Bootstrapping participants while preserving experimental group proportions.
    boot = np.zeros(10000)

    for _, values in d.groupby(groups):
        x = values.to_numpy()
        boot += rng.choice(x, (10000, len(x)), replace=True).mean(axis=1) * len(x) / n

    lower, upper = np.percentile(boot, [2.5, 97.5])

    results.append({
        "Construct": construct,
        "W": normality.statistic,
        "Normality p": normality.pvalue,
        "Skew": skew(d, bias=False),
        "Mean diff": d.mean(),
        "SD diff": d.std(),
        "t": test.statistic,
        "p": test.pvalue,
        "dz": d.mean() / d.std(),
        "CI lower": lower,
        "CI upper": upper
    })

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.boxplot([b, a])
    ax.set_xticks([1, 2], conditions)
    ax.set_ylabel(f"Perceived {construct.lower()}")
    ax.set_ylim((0, 100) if construct == "Empathy" else (1, 7))
    fig.savefig(folder / f"{construct}_boxplot.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    probplot(d, plot=ax)
    ax.set_title(f"Q-Q plot of {construct.lower()} differences")
    fig.savefig(folder / f"{construct}_QQ.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

results = pd.DataFrame(results).set_index("Construct")
results["Holm p"] = multipletests(results["p"], method="holm")[1]

results["Supported"] = (
    (results["Holm p"] <= 0.05) & (results["Mean diff"] > 0)
)

print("\nPRIMARY RESULTS\n", results.round(5).to_string())


# Supplementary mixed-effects analysis

scenarios["Adaptive"] = scenarios["Condition"].eq("Adaptive").astype(int)

print("\nMIXED-EFFECTS ANALYSIS")

for construct in constructs:
    model = smf.mixedlm(
        f"{construct} ~ Adaptive + C(Scenario) + C(Group)",
        scenarios, groups=scenarios["Participant"]
    ).fit()

    print(construct, "Converged:", model.converged)
    print("Condition effect:", round(model.params["Adaptive"], 3),
          "p:", round(model.pvalues["Adaptive"], 5))
    print("95% CI:", model.conf_int().loc["Adaptive"].round(3).tolist())

    # Model diagnostics
    if model.converged:
        fig, ax = plt.subplots(1, 2, figsize=(9, 4))
        ax[0].scatter(model.fittedvalues, model.resid, s=12)
        ax[0].axhline(0, color="black")
        ax[0].set(xlabel="Fitted values", ylabel="Residuals")
        probplot(model.resid, plot=ax[1])

        fig.savefig(folder / f"{construct}_model_diagnostics.png",
                    dpi=300, bbox_inches="tight")
        plt.close(fig)


# Sensitivity analysis excluding neutral scenarios

emotional = scenarios.loc[
    scenarios["Emotion"].ne("Neutral")
].pivot_table(index="Participant", columns="Condition", values="Empathy")

d = emotional["Adaptive"] - emotional["Baseline"]
test = ttest_rel(emotional["Adaptive"], emotional["Baseline"])

print("\nEMOTIONAL-ONLY EMPATHY")
print("Mean difference:", round(d.mean(), 3),
      "t:", round(test.statistic, 3),
      "p:", round(test.pvalue, 5),
      "dz:", round(d.mean() / d.std(), 3))

print("95% CI:", [round(v, 3) for v in test.confidence_interval()])


# Qualitative feedback extraction

feedback = selected[["CASE", "A604_01", "A606_01"]].copy()

feedback.columns = [
    "Participant", "Overall_Impression", "Response_Criticism"
]

feedback = feedback.replace(r"^\s*$", pd.NA, regex=True)

print("\nFEEDBACK COUNTS\n", feedback.iloc[:, 1:].notna().sum())