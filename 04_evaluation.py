import gc, json, os, hashlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm.auto import tqdm
from google.colab import drive
from IPython.display import display
def calculate_metrics(
    frame,
    prediction_column="Predicted_Age"
):

    frame = frame.dropna(
        subset=[prediction_column]
    ).copy()

    if frame.empty:
        return {}

    age = frame.Age.to_numpy(dtype=float)

    predicted = frame[
        prediction_column
    ].to_numpy(dtype=float)

    assert np.isfinite(age).all()
    assert np.isfinite(predicted).all()

    error = predicted - age

    counts = frame.groupby(
        "Participant_ID"
    ).size()

    weights = frame.Participant_ID.map(
        lambda sid: 1 / counts[sid]
    ).to_numpy(dtype=float)

    weights /= weights.sum()

    mae = np.sum(
        weights * np.abs(error)
    )

    mse = np.sum(
        weights * error**2
    )

    rmse = np.sqrt(mse)

    age_mean = np.sum(weights * age)
    pred_mean = np.sum(weights * predicted)

    age_variance = np.sum(
        weights * (age - age_mean)**2
    )

    pred_variance = np.sum(
        weights * (predicted - pred_mean)**2
    )

    covariance = np.sum(
        weights *
        (age - age_mean) *
        (predicted - pred_mean)
    )

    pearson = (
        covariance /
        np.sqrt(age_variance * pred_variance)
        if age_variance > 0 and pred_variance > 0
        else np.nan
    )

    metrics = {
        "Participants": frame.Participant_ID.nunique(),
        "Sessions": len(frame),
        "MAE": float(mae),
        "RMSE": float(rmse),
        "R2": float(
            1 - mse / age_variance
        ) if age_variance > 0 else np.nan,
        "Pearson_r": float(pearson),
        "BAG_Bias": float(
            np.sum(weights * error)
        )
    }

    frame["Absolute_Error"] = np.abs(error)
    frame["Signed_Error"] = error

    individual = (
        frame.groupby([
            "Participant_ID", "Sex"
        ])
        .agg(
            MAE=("Absolute_Error", "mean"),
            Bias=("Signed_Error", "mean")
        )
        .reset_index()
    )

    for sex in ["Male", "Female"]:

        subset = individual[
            individual.Sex == sex
        ]

        metrics[f"{sex}_N"] = len(subset)

        metrics[f"{sex}_MAE"] = (
            float(subset.MAE.mean())
            if len(subset) else np.nan
        )

        metrics[f"{sex}_Bias"] = (
            float(subset.Bias.mean())
            if len(subset) else np.nan
        )

    metrics["Sex_MAE_Gap"] = abs(
        metrics["Male_MAE"] -
        metrics["Female_MAE"]
    )

    metrics["Sex_Bias_Gap"] = abs(
        metrics["Male_Bias"] -
        metrics["Female_Bias"]
    )

    return metrics

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from google.colab import drive
from IPython.display import display

drive.mount("/content/drive")

ROOT = Path("/content/drive/MyDrive/Brain_Age_Research")
TRAINING = ROOT / "Model_Training"
PRE = ROOT / "Preprocessed_Training"

OUT = ROOT / "Visualizations" / "Dataset_Split_Graphs"
OUT.mkdir(parents=True, exist_ok=True)

DPI = 1000

DATASETS = ["IXI", "Dallas_Lifespan"]
NAMES = ["IXI (Stage 1)", "Dallas Lifespan (Stage 2)"]
SPLITS = ["Train", "Validation", "Test"]

COLORS = {
    "Train": "#3478B8",
    "Validation": "#279B83",
    "Test": "#E4A33C",
    "Male": "#527DAF",
    "Female": "#CD7595",
    "T1": "#3478B8",
    "fMRI": "#279B83"
}

plt.rcParams.update({
    "font.family": "DejaVu Serif",
    "font.size": 12,
    "axes.labelsize": 13,
    "axes.titlesize": 15,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.fontsize": 11,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "svg.fonttype": "none"
})

participants = pd.read_csv(
    PRE / "Splits/Participant_Splits.csv",
    dtype={"Participant_ID": str}
)

prepared = pd.read_csv(
    TRAINING / "Prepared_Data_Summary.csv"
)

sessions = pd.read_csv(
    TRAINING / "Development_Session_Manifest.csv",
    dtype={"Participant_ID": str}
)

assert not participants.duplicated(
    ["Dataset", "Participant_ID"]
).any()

assert not sessions.Split.eq("Test").any()

assert len(participants) == 1025
assert prepared.Participants.sum() == 872
assert prepared.Sessions.sum() == 1293
assert prepared.T1_Samples.sum() + prepared.fMRI_Samples.sum() == 2068

check = sessions.merge(
    participants[["Dataset", "Participant_ID", "Split"]],
    on=["Dataset", "Participant_ID"],
    suffixes=("", "_Official"),
    how="left",
    validate="many_to_one"
)

assert check.Split_Official.notna().all()
assert (check.Split == check.Split_Official).all()

def finish(fig, filename):

    fig.tight_layout()

    fig.savefig(
        OUT / f"{filename}.png",
        dpi=DPI,
        bbox_inches="tight",
        facecolor="white"
    )

    fig.savefig(
        OUT / f"{filename}.svg",
        bbox_inches="tight",
        facecolor="white"
    )

    plt.show()
    plt.close(fig)

    print(f"Saved: {filename}.png and .svg")

def format_axis(ax):

    ax.grid(
        axis="y",
        linestyle="--",
        linewidth=0.6,
        alpha=0.25
    )

    ax.set_axisbelow(True)

split_counts = pd.crosstab(
    participants.Dataset,
    participants.Split
).reindex(
    index=DATASETS,
    columns=SPLITS,
    fill_value=0
)

fig, ax = plt.subplots(figsize=(9, 3.8))

left = np.zeros(len(DATASETS))
totals = split_counts.sum(axis=1).to_numpy()

for split in SPLITS:

    counts = split_counts[split].to_numpy()

    percentages = counts / totals * 100

    bars = ax.barh(
        NAMES,
        percentages,
        left=left,
        height=0.48,
        color=COLORS[split],
        edgecolor="white",
        linewidth=1.5,
        label="Reserved test" if split == "Test" else split
    )

    for i, (count, percentage) in enumerate(
        zip(counts, percentages)
    ):

        ax.text(
            left[i] + percentage / 2,
            i,
            f"{count}\n({percentage:.1f}%)",
            ha="center",
            va="center",
            color="white",
            fontsize=11,
            fontweight="bold"
        )

    left += percentages

ax.invert_yaxis()
ax.set_xlim(0, 100)
ax.set_xlabel("Participant Distribution (%)")
ax.set_title("Participant-wise Dataset Splitting")

ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.20),
    ncol=3,
    frameon=False
)

ax.spines["left"].set_visible(False)
ax.tick_params(axis="y", length=0)

finish(fig, "01_Participant_Wise_Splits")

sex_counts = pd.crosstab(
    [participants.Dataset, participants.Split],
    participants.Sex
).reindex(
    pd.MultiIndex.from_product([DATASETS, SPLITS]),
    fill_value=0
).reindex(columns=["Male", "Female"], fill_value=0)

labels = [
    "IXI\nTrain",
    "IXI\nValidation",
    "IXI\nTest",
    "Dallas\nTrain",
    "Dallas\nValidation",
    "Dallas\nTest"
]

x = np.arange(len(labels))
width = 0.35

fig, ax = plt.subplots(figsize=(10, 5))

for i, sex in enumerate(["Male", "Female"]):

    values = sex_counts[sex].to_numpy()

    bars = ax.bar(
        x + (i - 0.5) * width,
        values,
        width,
        color=COLORS[sex],
        label=sex,
        edgecolor="white"
    )

    ax.bar_label(
        bars,
        padding=4,
        fontsize=11,
        fontweight="bold"
    )

ax.set_xticks(x, labels)
ax.set_ylabel("Number of Participants")
ax.set_title("Sex Distribution Across Participant-wise Splits")
ax.set_ylim(0, sex_counts.to_numpy().max() * 1.22)
ax.legend(frameon=False, ncol=2)

ax.axvline(
    2.5, color="gray",
    linestyle="--", alpha=0.5
)

format_axis(ax)

finish(fig, "02_Sex_Distribution")

order = pd.MultiIndex.from_product(
    [DATASETS, ["Train", "Validation"]],
    names=["Dataset", "Split"]
)

p = (
    prepared.set_index(["Dataset", "Split"])
    .reindex(order)
)

assert p.Participants.notna().all()

labels = [
    "IXI\nTrain",
    "IXI\nValidation",
    "Dallas\nTrain",
    "Dallas\nValidation"
]

x = np.arange(len(labels))
width = 0.35

fig, ax = plt.subplots(figsize=(9, 5))

for i, (column, label, color) in enumerate([
    ("T1_Samples", "Structural MRI (T1)", COLORS["T1"]),
    ("fMRI_Samples", "Functional MRI (4D)", COLORS["fMRI"])
]):

    values = p[column].to_numpy(dtype=int)

    bars = ax.bar(
        x + (i - 0.5) * width,
        values,
        width,
        color=color,
        label=label,
        edgecolor="white"
    )

    ax.bar_label(
        bars,
        labels=[str(v) if v > 0 else "" for v in values],
        padding=4,
        fontsize=12,
        fontweight="bold"
    )

ax.set_xticks(x, labels)
ax.set_ylabel("Number of Prepared MRI Inputs")
ax.set_title("Structural and Functional MRI Input Distribution")
ax.set_ylim(0, 800)
ax.legend(frameon=False, ncol=2)

format_axis(ax)

finish(fig, "03_MRI_Input_Distribution")

age_data = participants[
    participants.Split.isin(["Train", "Validation"])
].copy()

bins = np.arange(18, 103, 5)

fig, axes = plt.subplots(
    1, 2, figsize=(12, 4.8),
    sharex=True
)

for ax, dataset, name in zip(axes, DATASETS, NAMES):

    subset = age_data[age_data.Dataset == dataset]

    for split in ["Train", "Validation"]:

        ages = subset.loc[
            subset.Split == split, "Baseline_Age"
        ].dropna()

        ax.hist(
            ages,
            bins=bins,
            alpha=0.70,
            color=COLORS[split],
            edgecolor="white",
            linewidth=0.7,
            label=f"{split} (n={len(ages)})"
        )

    ax.set_title(name)
    ax.set_xlabel("Chronological Age (Years)")
    ax.set_ylabel("Number of Participants")
    ax.set_xlim(18, 100)
    ax.legend(frameon=False)

    format_axis(ax)

finish(fig, "04_Age_Distribution")

dallas = p.loc["Dallas_Lifespan"]

paired = dallas.Paired_Samples.to_numpy(dtype=int)

t1_only = (
    dallas.T1_Samples - dallas.Paired_Samples
).to_numpy(dtype=int)

fmri_only = (
    dallas.fMRI_Samples - dallas.Paired_Samples
).to_numpy(dtype=int)

assert np.array_equal(
    paired + t1_only + fmri_only,
    dallas.Sessions.to_numpy(dtype=int)
)

fig, ax = plt.subplots(figsize=(7, 5))

labels = ["Training", "Validation"]
bottom = np.zeros(2)

for values, label, color in [
    (paired, "Paired T1 + fMRI", "#279B83"),
    (t1_only, "T1 only", "#3478B8"),
    (fmri_only, "fMRI only", "#E4A33C")
]:

    bars = ax.bar(
        labels,
        values,
        bottom=bottom,
        width=0.48,
        color=color,
        edgecolor="white",
        label=label
    )

    for i, value in enumerate(values):

        if value > 0:

            ax.text(
                i,
                bottom[i] + value / 2,
                str(value),
                ha="center",
                va="center",
                color="white",
                fontweight="bold"
            )

    bottom += values

for i, total in enumerate(bottom):

    ax.text(
        i,
        total + 12,
        f"Total: {int(total)}",
        ha="center",
        fontweight="bold"
    )

ax.set_ylabel("Number of Imaging Sessions")
ax.set_title("Dallas Lifespan: Modality Availability")
ax.set_ylim(0, bottom.max() * 1.22)

ax.legend(
    frameon=False,
    loc="upper right"
)

format_axis(ax)

finish(fig, "05_Multimodal_Session_Distribution")

split_counts.to_csv(
    OUT / "Participant_Split_Statistics.csv"
)

sex_counts.to_csv(
    OUT / "Sex_Distribution_Statistics.csv"
)

prepared.to_csv(
    OUT / "Prepared_MRI_Statistics.csv",
    index=False
)

age_statistics = age_data.groupby(
    ["Dataset", "Split"]
).Baseline_Age.agg(
    ["count", "mean", "std", "min", "max"]
)

age_statistics.to_csv(
    OUT / "Age_Distribution_Statistics.csv"
)

print("\n========== PARTICIPANT SPLIT STATISTICS ==========")
display(split_counts)

print("\n========== SEX DISTRIBUTION ==========")
display(sex_counts)

print("\n========== PREPARED MRI DISTRIBUTION ==========")
display(prepared)

print("\n========== AGE STATISTICS ==========")
display(age_statistics.round(3))

print("\nAll five figures saved at 1000 DPI and vector SVG.")
print("Participant split consistency: PASSED")
print("No MRI files loaded or modified.")
print("No model training performed.")
print("Output directory:", OUT)

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from google.colab import drive
from IPython.display import display
from matplotlib.ticker import MaxNLocator

drive.mount("/content/drive")

ROOT = Path("/content/drive/MyDrive/Brain_Age_Research")
TRAIN = ROOT / "Model_Training/Fair_STMoE_Training"
OUT = ROOT / "Visualizations/Training_Publication_Graphs"

OUT.mkdir(parents=True, exist_ok=True)

DPI = 1000
SEED = 42

COLORS = {
    "Train": "#245B9E",
    "Validation": "#D97732",
    "Stage1": "#245B9E",
    "Stage2": "#218C74",
    "Male": "#527EBA",
    "Female": "#C76D91",
    "Structural": "#527EBA",
    "Functional": "#D6A044",
    "MoE": "#218C74"
}

plt.rcParams.update({
    "font.family": "DejaVu Serif",
    "font.size": 12,
    "axes.labelsize": 13,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "axes.linewidth": 1.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.fontsize": 10,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "svg.fonttype": "none",
    "savefig.facecolor": "white"
})

stages = {}

for stage, dataset in [
    (1, "IXI"),
    (2, "Dallas_Lifespan")
]:

    folder = TRAIN / f"Stage_{stage}_{dataset}"

    with open(folder / "Training_Complete.json") as f:
        status = json.load(f)

    assert status["Status"] == "Completed"
    assert status["Test_Evaluated"] is False
    assert status["External_Evaluated"] is False

    history = pd.read_csv(folder / "Training_History.csv")

    predictions = pd.read_csv(
        folder / "Final_Validation_Predictions.csv",
        dtype={"Participant_ID": str}
    )

    modes = [("Structural" if stage == 1 else "MoE_All_Available_Sessions", predictions, "Predicted_Age")]
    if stage == 2:
        paired = predictions[predictions.Has_T1 & predictions.Has_fMRI]
        modes.extend([
            ("Structural_Expert_Paired", paired, "Structural_Prediction"),
            ("Functional_Expert_Paired", paired, "Functional_Prediction"),
            ("Multimodal_MoE_Paired", paired, "Predicted_Age")
        ])
    metrics = pd.DataFrame([{"Evaluation_Mode": mode, **calculate_metrics(frame, column)} for mode, frame, column in modes])
    metrics.to_csv(OUT / f"Stage_{stage}_Computed_Validation_Metrics.csv", index=False)

    stages[stage] = {
        "Name": "IXI" if stage == 1 else "Dallas Lifespan",
        "History": history,
        "Predictions": predictions,
        "Metrics": metrics,
        "Best_Epoch": int(status["Best_Epoch"])
    }

    assert history.Epoch.is_unique
    assert predictions.Predicted_Age.notna().all()
    assert predictions.Age.notna().all()

    predictions["Error"] = (
        predictions.Predicted_Age - predictions.Age
    )

    predictions["Absolute_Error"] = predictions.Error.abs()

    print(
        f"Stage {stage}: {len(history)} epochs | "
        f"Best epoch: {status['Best_Epoch']} | "
        f"Validation participants: "
        f"{predictions.Participant_ID.nunique()}"
    )

assert stages[1]["Predictions"].Participant_ID.nunique() == 84
assert stages[2]["Predictions"].Participant_ID.nunique() == 70

print("\nActual experimental results loaded successfully.")

def finish(fig, name):

    fig.tight_layout(pad=1.5)

    fig.savefig(
        OUT / f"{name}.png",
        dpi=DPI,
        bbox_inches="tight"
    )

    fig.savefig(
        OUT / f"{name}.svg",
        bbox_inches="tight"
    )

    plt.show()
    plt.close(fig)

    print(f"Saved: {name}.png and .svg")

def style(ax, epoch=False):

    ax.grid(
        alpha=0.20,
        linestyle="--",
        linewidth=0.6
    )

    ax.set_axisbelow(True)

    if epoch:
        ax.xaxis.set_major_locator(
            MaxNLocator(integer=True)
        )

def best_marker(ax, h, column, best_epoch):

    selected = h[h.Epoch == best_epoch].iloc[0]

    ax.scatter(
        selected.Epoch,
        selected[column],
        marker="D",
        s=48,
        color="#222222",
        zorder=6,
        label="Selected checkpoint"
    )

def participant_errors(predictions):

    return (
        predictions.groupby(
            ["Participant_ID", "Sex"]
        )
        .agg(
            MAE=("Absolute_Error", "mean"),
            BAG=("Error", "mean"),
            Age=("Age", "mean"),
            Predicted_Age=("Predicted_Age", "mean")
        )
        .reset_index()
    )

def label_bars(ax, bars, decimals=2):

    ax.bar_label(
        bars,
        fmt=f"%.{decimals}f",
        padding=4,
        fontsize=10,
        fontweight="bold"
    )

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

for stage, ax in zip([1, 2], axes):

    h = stages[stage]["History"]

    ax.plot(
        h.Epoch,
        h.Train_Regression_Loss,
        color=COLORS["Train"],
        linewidth=2.0,
        label="Training"
    )

    ax.plot(
        h.Epoch,
        h.Val_Validation_Loss,
        color=COLORS["Validation"],
        linewidth=2.0,
        label="Validation"
    )

    best_marker(
        ax, h,
        "Val_Validation_Loss",
        stages[stage]["Best_Epoch"]
    )

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Normalized Huber Loss")
    ax.set_title(
        f"({'a' if stage == 1 else 'b'}) "
        f"Stage {stage}: {stages[stage]['Name']}"
    )

    ax.legend(frameon=False)
    style(ax, epoch=True)

finish(fig, "01_Training_Validation_Convergence")

fig, axes = plt.subplots(2, 2, figsize=(11, 8))

metric_columns = [
    ("Val_MAE", "MAE (Years)"),
    ("Val_RMSE", "RMSE (Years)"),
    ("Val_R2", "Coefficient of Determination (R²)"),
    ("Val_Pearson_r", "Pearson Correlation (r)")
]

for i, (ax, (column, ylabel)) in enumerate(
    zip(axes.flat, metric_columns)
):

    for stage in [1, 2]:

        h = stages[stage]["History"]

        ax.plot(
            h.Epoch,
            h[column],
            linewidth=1.9,
            marker="o",
            markersize=2.5,
            color=COLORS[f"Stage{stage}"],
            label=stages[stage]["Name"]
        )

        best_marker(
            ax, h, column,
            stages[stage]["Best_Epoch"]
        )

    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.set_title(f"({chr(97+i)}) {ylabel}")

    handles, labels = ax.get_legend_handles_labels()

    unique = dict(zip(labels, handles))

    ax.legend(
        unique.values(),
        unique.keys(),
        frameon=False
    )

    style(ax, epoch=True)

finish(fig, "02_Epoch_Wise_Regression_Performance")

fig, axes = plt.subplots(
    1, 2, figsize=(11, 5),
    sharex=True, sharey=True
)

all_predictions = pd.concat([
    stages[1]["Predictions"],
    stages[2]["Predictions"]
])

lower = 5 * np.floor(
    min(
        all_predictions.Age.min(),
        all_predictions.Predicted_Age.min()
    ) / 5
)

upper = 5 * np.ceil(
    max(
        all_predictions.Age.max(),
        all_predictions.Predicted_Age.max()
    ) / 5
)

for stage, ax in zip([1, 2], axes):

    p = stages[stage]["Predictions"]
    m = stages[stage]["Metrics"].iloc[0]

    for sex in ["Male", "Female"]:

        subset = p[p.Sex == sex]

        ax.scatter(
            subset.Age,
            subset.Predicted_Age,
            s=28,
            alpha=0.65,
            color=COLORS[sex],
            edgecolors="white",
            linewidths=0.3,
            label=sex
        )

    ax.plot(
        [lower, upper],
        [lower, upper],
        linestyle="--",
        color="#333333",
        linewidth=1.4,
        label="Perfect prediction"
    )

    ax.text(
        0.04, 0.96,
        f"MAE = {m.MAE:.2f} years\n"
        f"RMSE = {m.RMSE:.2f} years\n"
        f"R² = {m.R2:.3f}\n"
        f"r = {m.Pearson_r:.3f}",
        transform=ax.transAxes,
        va="top",
        fontsize=11
    )

    ax.set_xlim(lower, upper)
    ax.set_ylim(lower, upper)
    ax.set_aspect("equal", adjustable="box")

    ax.set_xlabel("Chronological Age (Years)")
    ax.set_ylabel("Predicted Brain Age (Years)")
    ax.set_title(stages[stage]["Name"])
    ax.legend(loc="lower right", frameon=False)

    style(ax)

finish(fig, "03_Chronological_vs_Predicted_Age")

fig, axes = plt.subplots(
    1, 2, figsize=(12, 4.8),
    sharey=True
)

for stage, ax in zip([1, 2], axes):

    p = stages[stage]["Predictions"]
    m = stages[stage]["Metrics"].iloc[0]

    for sex in ["Male", "Female"]:

        subset = p[p.Sex == sex]

        ax.scatter(
            subset.Age,
            subset.Error,
            color=COLORS[sex],
            s=26,
            alpha=0.65,
            label=sex
        )

    ax.axhline(
        0,
        color="#333333",
        linestyle="--",
        linewidth=1.3
    )

    counts = p.groupby("Participant_ID").size()

    weights = p.Participant_ID.map(
        lambda sid: 1 / counts[sid]
    ).to_numpy()

    slope, intercept = np.polyfit(
        p.Age,
        p.Error,
        deg=1,
        w=np.sqrt(weights)
    )

    age_range = np.linspace(
        p.Age.min(), p.Age.max(), 150
    )

    ax.plot(
        age_range,
        slope * age_range + intercept,
        color="#218C74",
        linewidth=2.0,
        label="Descriptive trend"
    )

    ax.text(
        0.04, 0.96,
        f"Mean BAG = {m.BAG_Bias:+.2f} years",
        transform=ax.transAxes,
        va="top"
    )

    ax.set_xlabel("Chronological Age (Years)")
    ax.set_ylabel("Brain Age Gap (Years)")
    ax.set_title(stages[stage]["Name"])
    ax.legend(frameon=False)

    style(ax)

finish(fig, "04_Brain_Age_Gap_Distribution")

fig, axes = plt.subplots(2, 2, figsize=(10, 8))

for stage in [1, 2]:

    p = participant_errors(
        stages[stage]["Predictions"]
    )

    for column_index, (column, ylabel) in enumerate([
        ("MAE", "Mean Absolute Error (Years)"),
        ("BAG", "Mean Signed Error (Years)")
    ]):

        ax = axes[stage-1, column_index]

        groups = [
            p.loc[p.Sex == sex, column].to_numpy()
            for sex in ["Male", "Female"]
        ]

        box = ax.boxplot(
            groups,
            patch_artist=True,
            widths=0.45,
            showmeans=True,
            meanprops={
                "marker": "D",
                "markerfacecolor": "black",
                "markeredgecolor": "black",
                "markersize": 4
            }
        )

        for patch, sex in zip(
            box["boxes"], ["Male", "Female"]
        ):
            patch.set_facecolor(COLORS[sex])
            patch.set_alpha(0.75)

        for median in box["medians"]:
            median.set_color("black")

        ax.set_xticks(
            [1, 2],
            [
                f"Male (n={len(groups[0])})",
                f"Female (n={len(groups[1])})"
            ]
        )

        gap = abs(
            groups[0].mean() -
            groups[1].mean()
        )

        ax.set_title(
            f"{stages[stage]['Name']}\n"
            f"Mean group gap = {gap:.2f} years"
        )

        ax.set_ylabel(ylabel)

        if column == "BAG":
            ax.axhline(
                0,
                linestyle="--",
                color="gray",
                linewidth=1
            )

        style(ax)

finish(fig, "05_Sex_Wise_Error_Distributions")

m = stages[2]["Metrics"].set_index("Evaluation_Mode")

expert_modes = [
    "Structural_Expert_Paired",
    "Functional_Expert_Paired",
    "Multimodal_MoE_Paired"
]

expert = m.loc[expert_modes].copy()

assert expert.Participants.eq(68).all()
assert expert.Sessions.eq(138).all()

names = [
    "Structural",
    "Functional",
    "Fair-STMoE"
]

expert_colors = [
    COLORS["Structural"],
    COLORS["Functional"],
    COLORS["MoE"]
]

fig, axes = plt.subplots(2, 2, figsize=(10, 8))

for i, (ax, (column, ylabel)) in enumerate(
    zip(axes.flat, [
        ("MAE", "MAE (Years)"),
        ("RMSE", "RMSE (Years)"),
        ("R2", "R²"),
        ("Pearson_r", "Pearson Correlation (r)")
    ])
):

    values = expert[column].to_numpy()

    bars = ax.bar(
        names,
        values,
        color=expert_colors,
        width=0.57,
        edgecolor="white"
    )

    label_bars(
        ax, bars,
        decimals=3 if column in ["R2", "Pearson_r"] else 2
    )

    ax.set_ylabel(ylabel)
    ax.set_title(f"({chr(97+i)}) {ylabel}")

    if column == "Pearson_r":
        ax.set_ylim(0, 1)

    elif column == "R2":
        ax.set_ylim(
            min(0, values.min() * 1.2),
            max(1, values.max() * 1.2)
        )

    else:
        ax.set_ylim(0, values.max() * 1.20)

    style(ax)

finish(fig, "06_Multimodal_Expert_Comparison")

p = stages[2]["Predictions"].copy()

paired = p[
    p.Has_T1.astype(str).str.lower().eq("true") &
    p.Has_fMRI.astype(str).str.lower().eq("true")
].copy()

assert len(paired) == 138
assert paired.Participant_ID.nunique() == 68

assert np.allclose(
    paired.Structural_Weight + paired.Functional_Weight,
    1.0,
    atol=1e-5
)

routing = (
    paired.groupby(["Participant_ID", "Sex"])[
        ["Structural_Weight", "Functional_Weight"]
    ]
    .mean()
    .reset_index()
)

sex_routing = routing.groupby("Sex")[
    ["Structural_Weight", "Functional_Weight"]
].mean().reindex(["Male", "Female"])

fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))

ax = axes[0]

bottom = np.zeros(2)

for column, name, color in [
    ("Structural_Weight", "Structural", COLORS["Structural"]),
    ("Functional_Weight", "Functional", COLORS["Functional"])
]:

    values = sex_routing[column].to_numpy() * 100

    bars = ax.bar(
        ["Male", "Female"],
        values,
        bottom=bottom,
        width=0.52,
        color=color,
        edgecolor="white",
        label=name
    )

    for i, value in enumerate(values):

        ax.text(
            i,
            bottom[i] + value / 2,
            f"{value:.2f}%",
            ha="center",
            va="center",
            color="white",
            fontweight="bold"
        )

    bottom += values

ax.set_ylabel("Mean Expert Weight (%)")
ax.set_ylim(0, 108)
ax.set_title("(a) Sex-Wise Expert Routing")
ax.legend(frameon=False, loc="upper center", ncol=2)

ax = axes[1]

ordered = routing.sort_values(
    "Functional_Weight"
).reset_index(drop=True)

x = np.arange(1, len(ordered)+1)

ax.stackplot(
    x,
    ordered.Structural_Weight * 100,
    ordered.Functional_Weight * 100,
    colors=[
        COLORS["Structural"],
        COLORS["Functional"]
    ],
    labels=["Structural", "Functional"],
    alpha=0.90
)

ax.set_ylim(0, 100)
ax.set_xlabel("Validation Participants (Ranked)")
ax.set_ylabel("Expert Weight (%)")
ax.set_title("(b) Participant-Level Routing")
ax.legend(frameon=False, loc="upper center")

finish(fig, "07_Adaptive_Expert_Routing")

h = stages[2]["History"]

fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))

ax = axes[0]

ax.plot(
    h.Epoch,
    h.Val_Sex_MAE_Gap,
    linewidth=2,
    color=COLORS["Stage2"],
    label="Validation MAE gap"
)

best_marker(
    ax, h,
    "Val_Sex_MAE_Gap",
    stages[2]["Best_Epoch"]
)

ax.set_xlabel("Epoch")
ax.set_ylabel("Sex MAE Gap (Years)")
ax.set_title("(a) Fairness Convergence")
ax.legend(frameon=False)

style(ax, epoch=True)

ax = axes[1]

scatter = ax.scatter(
    h.Val_MAE,
    h.Val_Sex_MAE_Gap,
    c=h.Epoch,
    cmap="viridis",
    s=52,
    alpha=0.85,
    edgecolors="white",
    linewidths=0.4
)

selected = h[
    h.Epoch == stages[2]["Best_Epoch"]
].iloc[0]

ax.scatter(
    selected.Val_MAE,
    selected.Val_Sex_MAE_Gap,
    marker="*",
    s=220,
    color="#D97732",
    edgecolor="black",
    linewidth=0.6,
    label="Selected checkpoint",
    zorder=5
)

fig.colorbar(scatter, ax=ax, label="Epoch")

ax.set_xlabel("Validation MAE (Years)")
ax.set_ylabel("Sex MAE Gap (Years)")
ax.set_title("(b) Accuracy–Fairness Trade-off")
ax.legend(frameon=False)

style(ax)

finish(fig, "08_Fairness_Convergence_Tradeoff")

age_results = []

age_bins = [18, 40, 60, 80, 111]
age_labels = ["18–39", "40–59", "60–79", "80+"]

for stage in [1, 2]:

    p = stages[stage]["Predictions"].copy()

    p["Age_Group"] = pd.cut(
        p.Age,
        bins=age_bins,
        labels=age_labels,
        right=False
    )

    individual = (
        p.groupby(
            ["Age_Group", "Participant_ID"],
            observed=True
        )
        .Absolute_Error.mean()
        .reset_index()
    )

    for group, subset in individual.groupby(
        "Age_Group", observed=True
    ):

        age_results.append({
            "Stage": stage,
            "Dataset": stages[stage]["Name"],
            "Age_Group": str(group),
            "Participants": len(subset),
            "MAE": subset.Absolute_Error.mean()
        })

age_df = pd.DataFrame(age_results)

fig, ax = plt.subplots(figsize=(9, 5))

x = np.arange(len(age_labels))
width = 0.34

for i, stage in enumerate([1, 2]):

    subset = (
        age_df[age_df.Stage == stage]
        .set_index("Age_Group")
        .reindex(age_labels)
    )

    values = subset.MAE.to_numpy()

    bars = ax.bar(
        x + (i-0.5)*width,
        values,
        width,
        color=COLORS[f"Stage{stage}"],
        label=stages[stage]["Name"]
    )

    for bar, value, n in zip(
        bars, values, subset.Participants
    ):

        if np.isfinite(value):

            ax.text(
                bar.get_x() + bar.get_width()/2,
                value + 0.35,
                f"{value:.2f}\n(n={int(n)})",
                ha="center",
                fontsize=9
            )

ax.set_xticks(x, age_labels)
ax.set_xlabel("Chronological Age Group (Years)")
ax.set_ylabel("Participant-Weighted MAE (Years)")
ax.set_ylim(0, age_df.MAE.max() * 1.30)
ax.set_title("Age-Group Validation Performance")
ax.legend(frameon=False)

style(ax)

finish(fig, "09_Age_Group_Performance")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

ax = axes[0]

for stage in [1, 2]:

    h = stages[stage]["History"]

    ax.step(
        h.Epoch,
        h.Learning_Rate,
        where="post",
        linewidth=2,
        color=COLORS[f"Stage{stage}"],
        label=stages[stage]["Name"]
    )

ax.set_yscale("log")
ax.set_xlabel("Epoch")
ax.set_ylabel("Learning Rate")
ax.set_title("(a) Learning-Rate Scheduling")
ax.legend(frameon=False)

style(ax, epoch=True)

ax = axes[1]
h = stages[2]["History"]

for column, label, factor, color in [
    ("Train_Regression_Loss", "Regression loss", 1.0, "#245B9E"),
    ("Train_Fairness_Loss", "Weighted fairness loss", 0.10, "#C76D91"),
    ("Train_Auxiliary_Loss", "Weighted auxiliary loss", 0.25, "#D6A044"),
    ("Train_Loss", "Total objective", 1.0, "#218C74")
]:

    ax.plot(
        h.Epoch,
        h[column] * factor,
        linewidth=1.9,
        color=color,
        label=label
    )

ax.set_xlabel("Epoch")
ax.set_ylabel("Training Loss")
ax.set_title("(b) Fair-STMoE Optimization")
ax.legend(frameon=False)

style(ax, epoch=True)

finish(fig, "10_Optimization_Dynamics")

expert.to_csv(
    OUT / "Paired_Expert_Performance.csv"
)

sex_routing.to_csv(
    OUT / "Participant_Weighted_Expert_Routing.csv"
)

routing.to_csv(
    OUT / "Participant_Level_Routing_Weights.csv",
    index=False
)

age_df.to_csv(
    OUT / "Age_Group_Performance.csv",
    index=False
)

fairness_tables = []

for stage in [1, 2]:

    p = participant_errors(
        stages[stage]["Predictions"]
    )

    statistics = p.groupby("Sex").agg(
        Participants=("Participant_ID", "nunique"),
        MAE_Mean=("MAE", "mean"),
        MAE_SD=("MAE", "std"),
        BAG_Mean=("BAG", "mean"),
        BAG_SD=("BAG", "std")
    ).reset_index()

    statistics.insert(0, "Stage", stage)
    statistics.insert(1, "Dataset", stages[stage]["Name"])

    fairness_tables.append(statistics)

fairness_df = pd.concat(
    fairness_tables,
    ignore_index=True
)

fairness_df.to_csv(
    OUT / "Sex_Wise_Performance_Statistics.csv",
    index=False
)

print("\n========== EXPERT PERFORMANCE ==========")
display(expert.round(4))

print("\n========== FAIRNESS STATISTICS ==========")
display(fairness_df.round(4))

print("\n========== AGE-GROUP PERFORMANCE ==========")

ROOT = Path("/content/drive/MyDrive/Brain_Age_Research")
RUNS = ROOT / "External_Evaluation/Leakage_Free_Label_Guided_LoRA_TTA"
OUT = Path(os.environ.get("FAIR_STMOE_TTA_RUN") or (RUNS / "Latest_Completed_Run.txt").read_text().strip())
config = json.loads((OUT / "Experiment_Complete.json").read_text())
assert config["Status"] == "Completed"
assert config["Frozen_Backbone_Unchanged"] and config["Source_Checkpoint_Unchanged"]
assert config["Ground_Truth_Used_For_Selection"] and not config["Ground_Truth_Used_In_Loss"]
source_path = Path(config["Source_Checkpoint"])
assert hashlib.sha256(source_path.read_bytes()).hexdigest() == config["Source_SHA256"]
FIG = OUT / "Publication_Graphs"
FIG.mkdir(parents=True, exist_ok=True)
DPI = 1000
DATASETS = ["PEARL_Neuro", "Parkinsons"]
NAMES = ["PEARL-Neuro", "Parkinson's"]
METHODS = ["Source_Model", "Selective_Ensemble", "Selective_LoRA_TTA"]
LABELS = ["Source Model", "Selective Ensemble", "Selective LoRA-TTA"]
COLORS = ["#527EBA", "#D6A044", "#218C74"]
GREEN, RED = "#218C74", "#C76D91"
MIN_CONFIDENCE = config["Confidence_Threshold"]
MAX_AGE_GAP = config["Maximum_Age_Gap"]
TTA_STEPS = config["TTA_Steps"]
def save(frame, name):
    frame.to_csv(OUT / f"{name}.csv", index=False)
def read_result(name):
    return pd.read_csv(OUT / f"{name}.csv", dtype={"Participant_ID": str})
df = read_result("Participant_Predictions")
loss_df = read_result("Adaptation_Loss_History")
rank_df = read_result("Low_Rank_Adaptation_Analysis")
params_df = read_result("Parameter_Efficiency")
BASE_PARAMS = int(params_df.Source_Parameters.iloc[0])
assert set(df.Dataset) == set(DATASETS)
assert not df.duplicated(["Dataset", "Participant_ID"]).any()
assert len(loss_df) == int(df.Accepted.sum()) * TTA_STEPS
assert np.allclose(df.loc[~df.Accepted,"Source_Model"], df.loc[~df.Accepted,"Selective_LoRA_TTA"])
for method in METHODS:
    df[f"BAG_{method}"] = df[method]-df.Age
    df[f"AE_{method}"] = df[f"BAG_{method}"].abs()

def metrics(g,method):
    y,p = g.Age.to_numpy(),g[method].to_numpy()
    e = p-y

    male = g.loc[g.Sex.eq("Male"),f"AE_{method}"].mean()
    female = g.loc[g.Sex.eq("Female"),f"AE_{method}"].mean()

    return {
        "Participants":len(g),
        "MAE":np.abs(e).mean(),
        "RMSE":np.sqrt(np.mean(e**2)),
        "R2":1-np.mean(e**2)/np.var(y) if np.var(y)>0 else np.nan,
        "Pearson_r":np.corrcoef(y,p)[0,1] if np.std(y)>0 and np.std(p)>0 else np.nan,
        "BAG_Bias":e.mean(),
        "Male_MAE":male,
        "Female_MAE":female,
        "Sex_MAE_Gap":abs(male-female)
    }

results,summary,comparison = [],[],[]

for d,g in df.groupby("Dataset"):

    a,r = g[g.Accepted],g[~g.Accepted]

    for subset,z in [("Full",g),("Accepted",a),("Rejected",r)]:
        if len(z):
            for method in METHODS:
                results.append({
                    "Dataset":d,"Subset":subset,
                    "Method":method,**metrics(z,method)
                })

    summary.append({
        "Dataset":d,
        "Participants":len(g),
        "Accepted":len(a),
        "Rejected":len(r),
        "Accepted_Percent":100*len(a)/len(g),
        "Rejected_Percent":100*len(r)/len(g),
        "Mean_Confidence":g.Confidence_Score.mean(),
        "Accepted_Pseudo_Label_MAE":a.Pseudo_Label_Error.mean(),
        "Rejected_Pseudo_Label_MAE":r.Pseudo_Label_Error.mean(),
        "Source_MAE":g.AE_Source_Model.mean(),
        "TTA_MAE":g.AE_Selective_LoRA_TTA.mean(),
        "MAE_Improvement":(g.AE_Source_Model-g.AE_Selective_LoRA_TTA).mean(),
        "Mean_Updated_Parameter_Budget":g.Updated_Parameter_Budget.mean()
    })

    source = metrics(g,"Source_Model")
    final = metrics(g,"Selective_LoRA_TTA")

    for metric in ["MAE","RMSE","Pearson_r","R2"]:

        direction = -1 if metric in ["MAE","RMSE"] else 1

        comparison.append({
            "Dataset":d,
            "Metric":metric,
            "Source_Model":source[metric],
            "After_LoRA_TTA":final[metric],
            "Improvement":direction*(final[metric]-source[metric])
        })

perf = pd.DataFrame(results)
selection = pd.DataFrame(summary)
comparison = pd.DataFrame(comparison)
full = perf[perf.Subset.eq("Full")].copy()

for frame,name in [
    (df,"Complete_Selective_TTA_Predictions"),
    (perf,"Selective_TTA_Performance"),
    (full,"Complete_Cohort_Performance"),
    (selection,"Confidence_Selection_Summary"),
    (comparison,"Source_vs_LoRA_TTA_Comparison"),
    (loss_df,"Adaptation_Loss_History"),
    (rank_df,"Low_Rank_Adaptation_Analysis")
]:
    save(frame,name)

clinical = pd.DataFrame([
    {"Dataset":d,"Clinical_Group":c,"Method":method,**metrics(g,method)}
    for (d,c),g in df.groupby(["Dataset","Clinical_Group"])
    for method in METHODS
])

save(clinical,"Clinical_Group_Performance")

print("\n========== ACCEPTED VS REJECTED ==========")
display(selection.round(4))

print("\n========== SOURCE MODEL VS LoRA-TTA ==========")
display(comparison.round(4))

print("\n========== COMPLETE PERFORMANCE ==========")
display(full.round(4))

plt.rcParams.update({
    "font.family":"DejaVu Serif",
    "font.size":11,
    "axes.titlesize":13,
    "axes.titleweight":"bold",
    "axes.spines.top":False,
    "axes.spines.right":False,
    "svg.fonttype":"none",
    "figure.facecolor":"white"
})

titles = [
    "External TTA Performance Comparison",
    "Chronological vs. Predicted Age",
    "Clinical Brain Age Gap Distribution",
    "Sex-Wise Fairness Comparison",
    "LoRA Adaptation Convergence",
    "Participant-Level TTA Improvement",
    "Adaptive Expert Routing",
    "Confidence-Guided Sample Selection",
    "Low-Rank Adaptation Magnitude",
    "Confidence-Guided Adaptation Coverage",
    "Source Model vs. LoRA-TTA",
    "Trainable Parameter Efficiency"
]

figure_names = []
fig_progress = tqdm(total=12,desc="Generating publication figures")

def finish(fig,i):
    fig.suptitle(titles[i-1],fontsize=16,fontweight="bold")

    note = (
        "Leakage-controlled source; target-age-guided selection; "
        "previously explored external cohorts."
    )

    if i==12:
        note = "Reduction in trainable parameters relative to full-model fine-tuning."

    fig.text(0.5,0.012,note,ha="center",fontsize=8,color="#666666")
    fig.tight_layout(rect=[0,0.06,1,0.94])

    name = f"{i:02d}_"+titles[i-1].replace(" ","_").replace(".","")
    figure_names.append(name)

    for ext in ["png","svg"]:
        fig.savefig(FIG/f"{name}.{ext}",dpi=DPI,bbox_inches="tight")

    plt.show()
    plt.close(fig)
    fig_progress.update(1)
    gc.collect()

def style(ax):
    ax.grid(alpha=0.20,linestyle="--")
    ax.set_axisbelow(True)

def grouped(ax,values,labels,colors):
    x = np.arange(len(NAMES))
    width = 0.75/len(labels)

    for j,(v,label,color) in enumerate(zip(values,labels,colors)):
        bars = ax.bar(x+(j-(len(labels)-1)/2)*width,v,width,
                      color=color,label=label)
        ax.bar_label(bars,fmt="%.4f",padding=4,fontsize=9)

    ax.set_xticks(x,NAMES)
    ax.axhline(0,color="gray",lw=0.7)
    ax.legend(frameon=False,fontsize=8)
    ax.margins(y=0.25)
    style(ax)

metric_titles = [
    ("MAE","MAE (Years)"),
    ("RMSE","RMSE (Years)"),
    ("Pearson_r","Pearson Correlation"),
    ("R2","R-squared (R²)")
]

def performance_figure(methods,labels,colors,i):
    fig,axes = plt.subplots(2,2,figsize=(12,8))

    for ax,(metric,title) in zip(axes.flat,metric_titles):
        values = [
            full[full.Method.eq(m)].set_index("Dataset").reindex(DATASETS)[metric]
            for m in methods
        ]
        grouped(ax,values,labels,colors)
        ax.set(title=title,ylabel=title)

    finish(fig,i)

performance_figure(METHODS,LABELS,COLORS,1)

fig,axes = plt.subplots(2,3,figsize=(12,8),sharex=True,sharey=True)

lo = np.floor(df[["Age"]+METHODS].min().min()/5)*5
hi = np.ceil(df[["Age"]+METHODS].max().max()/5)*5

for i,d in enumerate(DATASETS):
    g = df[df.Dataset.eq(d)]

    for j,m in enumerate(METHODS):
        ax = axes[i,j]

        for decision,color,label in [(True,GREEN,"Accepted"),(False,RED,"Rejected")]:
            z = g[g.Accepted.eq(decision)]
            ax.scatter(z.Age,z[m],s=30,color=color,alpha=0.8,
                       label=f"{label} ({len(z)})")

        ax.plot([lo,hi],[lo,hi],"k--",lw=1)
        score = metrics(g,m)

        ax.text(0.04,0.96,
                f"MAE = {score['MAE']:.3f}\nR² = {score['R2']:.3f}",
                transform=ax.transAxes,va="top",fontsize=9)

        ax.set(xlim=(lo,hi),ylim=(lo,hi),
               xlabel="Chronological Age (Years)",
               ylabel="Predicted Brain Age (Years)",
               title=f"{NAMES[i]}\n{LABELS[j]}")

        ax.set_aspect("equal")
        ax.legend(frameon=False,fontsize=7,loc="lower right")
        style(ax)

finish(fig,2)

fig,axes = plt.subplots(1,2,figsize=(12,5))

for ax,d,name in zip(axes,DATASETS,NAMES):
    g = df[df.Dataset.eq(d)]
    groups = sorted(g.Clinical_Group.unique())
    x = np.arange(len(groups))

    for i,m in enumerate([METHODS[0],METHODS[2]]):
        values = [g.loc[g.Clinical_Group.eq(k),f"BAG_{m}"] for k in groups]

        box = ax.boxplot(values,positions=x+(i-0.5)*0.32,
                         widths=0.28,patch_artist=True,showmeans=True)

        for p in box["boxes"]:
            p.set_facecolor(COLORS[2*i])
            p.set_alpha(0.7)

        ax.plot([],[],color=COLORS[2*i],lw=6,label=LABELS[2*i])

    ax.set_xticks(x,groups)
    ax.axhline(0,color="black",ls="--")
    ax.set(title=name,ylabel="Brain Age Gap (Years)")
    ax.legend(frameon=False)
    style(ax)

finish(fig,3)

fig,axes = plt.subplots(1,2,figsize=(11,5))

for ax,d,name in zip(axes,DATASETS,NAMES):
    z = full[full.Dataset.eq(d)].set_index("Method").reindex(METHODS)
    x = np.arange(3)

    for i,(metric,label,color) in enumerate([
        ("Male_MAE","Male",COLORS[0]),("Female_MAE","Female",RED)
    ]):
        bars = ax.bar(x+(i-0.5)*0.33,z[metric],0.33,color=color,label=label)
        ax.bar_label(bars,fmt="%.3f",padding=3,fontsize=9)

    ax.set_xticks(x,["Source\nModel","Selective\nEnsemble","Selective\nLoRA-TTA"])
    ax.set(title=name,ylabel="MAE (Years)")
    ax.legend(frameon=False)
    style(ax)

finish(fig,4)

fig,axes = plt.subplots(1,2,figsize=(11,5))

for ax,d,name in zip(axes,DATASETS,NAMES):
    z = loss_df[loss_df.Dataset.eq(d)]

    if len(z):
        for col,color in zip(
            ["Total_Loss","Pseudo_Label_Loss","Feature_Loss"],COLORS):

            curve = z.groupby("Step")[col].mean()
            ax.plot(curve.index,curve,color=color,lw=2,
                    label=col.replace("_"," "))

        ax.legend(frameon=False)

    else:
        ax.text(0.5,0.5,"No accepted participants",
                ha="center",transform=ax.transAxes)

    ax.set(title=name,xlabel="Adaptation Step",ylabel="Loss")
    style(ax)

finish(fig,5)

fig,axes = plt.subplots(1,2,figsize=(11,5))

for ax,d,name in zip(axes,DATASETS,NAMES):
    g = df[df.Dataset.eq(d)]
    delta = (g.Age_Gap_Before-g.Age_Gap_After).sort_values().to_numpy()

    ax.bar(np.arange(len(delta))+1,delta,
           color=np.where(delta>1e-7,GREEN,
                          np.where(delta<-1e-7,RED,"#AAAAAA")))

    ax.axhline(0,color="black",lw=0.8)

    ax.text(0.03,0.97,
            f"Improved: {(delta>1e-7).sum()}\n"
            f"Worsened: {(delta<-1e-7).sum()}\n"
            f"Unchanged: {(np.abs(delta)<=1e-7).sum()}",
            transform=ax.transAxes,va="top",fontsize=9)

    ax.set(title=name,xlabel="Ranked Participants",
           ylabel="Absolute Error Reduction (Years)")
    style(ax)

finish(fig,6)

fig,ax = plt.subplots(figsize=(8,5))
g = df[df.Dataset.eq("Parkinsons")]
bottom = np.zeros(2)

for expert,color in zip(["Structural","Functional"],COLORS):
    values = np.array([
        g[f"{expert}_Weight_Before"].mean(),
        g[f"{expert}_Weight_After"].mean()
    ])*100

    bars = ax.bar(["Source Model","Selective LoRA-TTA"],
                  values,bottom=bottom,width=0.5,color=color,label=expert)

    ax.bar_label(bars,fmt="%.2f%%",label_type="center",color="white")
    bottom += values

ax.set(ylabel="Mean Expert Weight (%)",ylim=(0,110))
ax.legend(frameon=False)
finish(fig,7)

fig,axes = plt.subplots(1,2,figsize=(12,5))

for ax,d,name in zip(axes,DATASETS,NAMES):
    g = df[df.Dataset.eq(d)]

    for decision,color,label in [(True,GREEN,"Accepted"),(False,RED,"Rejected")]:
        z = g[g.Accepted.eq(decision)]
        ax.scatter(z.Confidence_Score,z.Age_Gap_Before,
                   s=40,color=color,alpha=0.8,label=f"{label} ({len(z)})")

    ax.axvline(MIN_CONFIDENCE,color="black",ls="--",
               label=f"{MIN_CONFIDENCE:.0f}% threshold")
    ax.axhline(MAX_AGE_GAP,color="gray",ls=":",label="Maximum age gap")

    ax.set(title=name,xlabel="Prediction Consistency (%)",
           ylabel="Absolute Age Gap (Years)",xlim=(0,102))

    ax.legend(frameon=False,fontsize=8)
    style(ax)

finish(fig,8)

fig,axes = plt.subplots(1,2,figsize=(11,5))

groups = [
    ("PEARL_Neuro","Functional"),
    ("Parkinsons","Structural"),
    ("Parkinsons","Functional")
]

for ax,col in zip(axes,["Relative_Update_Percent","Effective_Rank"]):
    values = [
        rank_df.loc[
            rank_df.Dataset.eq(d)&rank_df.Expert.eq(e)&rank_df.Accepted,col
        ].mean() for d,e in groups
    ]

    bars = ax.bar(["PEARL\nFunctional","PD\nStructural","PD\nFunctional"],
                  np.nan_to_num(values,nan=0),color=COLORS)

    ax.bar_label(bars,labels=[
        f"{v:.4f}" if np.isfinite(v) else "No accepted"
        for v in values
    ],padding=4)

    ax.set_ylabel(col.replace("_"," "))
    ax.margins(y=0.25)
    style(ax)

finish(fig,9)

fig,axes = plt.subplots(1,2,figsize=(11,5))
z = selection.set_index("Dataset").reindex(DATASETS)

for ax,columns,ylabel in [
    (axes[0],["Accepted","Rejected"],"Participants"),
    (axes[1],["Accepted_Percent","Rejected_Percent"],"Participants (%)")
]:
    a,r = z[columns[0]].to_numpy(),z[columns[1]].to_numpy()

    b1 = ax.bar(NAMES,a,width=0.52,color=GREEN,label="Accepted")
    b2 = ax.bar(NAMES,r,bottom=a,width=0.52,color=RED,label="Rejected")

    for bars,values in [(b1,a),(b2,r)]:
        labels = [
            (f"{v:.1f}%" if ax is axes[1] else str(int(v))) if v>0 else ""
            for v in values
        ]

        ax.bar_label(bars,labels=labels,label_type="center",
                     color="white",fontweight="bold")

    ax.set_ylabel(ylabel)
    ax.legend(frameon=False)
    style(ax)

axes[0].set_title("(a) Participant Selection")
axes[1].set_title("(b) Adaptation Coverage")
axes[1].set_ylim(0,110)

finish(fig,10)

performance_figure(
    ["Source_Model","Selective_LoRA_TTA"],
    ["Source Model","LoRA-TTA"],
    [COLORS[0],GREEN],11)

fig,axes = plt.subplots(1,2,figsize=(12,5.5))

p = params_df.set_index("Dataset").reindex(DATASETS)

ax = axes[0]

counts = [BASE_PARAMS,*p.Trainable_LoRA_Parameters.to_numpy()]

bars = ax.bar(
    ["Full-model\nfine-tuning","PEARL-Neuro\nLoRA","Parkinson's\nLoRA"],
    counts,color=[COLORS[0],GREEN,GREEN],width=0.55)

ax.set_yscale("log")
ax.bar_label(bars,labels=[f"{int(v):,}" for v in counts],
             padding=5,fontsize=11)

ax.set_ylim(1000,BASE_PARAMS*3)
ax.set_ylabel("Trainable Parameters (Log Scale)")
ax.set_title("(a) Parameter Count")
style(ax)

ax = axes[1]

remaining = 100*p.Trainable_LoRA_Parameters.to_numpy()/BASE_PARAMS
reduction = p.Reduction_Percent.to_numpy()

ax.bar(NAMES,remaining,width=0.52,color=COLORS[0],
       label="Trainable fraction")

bars = ax.bar(NAMES,reduction,bottom=remaining,width=0.52,
              color=GREEN,label="Trainable parameters avoided")

ax.bar_label(bars,labels=[f"{v:.4f}%" for v in reduction],
             label_type="center",color="white",fontweight="bold")

for i,v in enumerate(p.Efficiency_Factor):
    ax.text(i,103,f"{v:.2f}×",ha="center",fontweight="bold")

ax.set_ylim(0,115)
ax.set_ylabel("Relative Parameter Count (%)")
ax.set_title("(b) Parameter Reduction")
ax.legend(frameon=False,fontsize=8)
style(ax)

finish(fig,12)

fig_progress.close()

for method in METHODS:
    df[f"Improvement_{method}"] = df.AE_Source_Model - df[f"AE_{method}"]
rows = []
for dataset, group in df.groupby("Dataset"):
    for method in METHODS:
        signed = group.groupby("Sex")[f"BAG_{method}"].mean()
        absolute = group.groupby("Sex")[f"AE_{method}"].mean()
        change = group[f"Improvement_{method}"]
        rows.append({"Dataset": dataset, "Method": method, "Male_BAG": signed.get("Male", np.nan), "Female_BAG": signed.get("Female", np.nan), "Sex_BAG_Gap": abs(signed.get("Male", np.nan)-signed.get("Female", np.nan)), "Sex_MAE_Gap": abs(absolute.get("Male", np.nan)-absolute.get("Female", np.nan)), "Improved": int((change > 1e-7).sum()), "Worsened": int((change < -1e-7).sum()), "Unchanged": int((change.abs() <= 1e-7).sum())})
save(pd.DataFrame(rows), "Demographic_Disparity_and_Adaptation_Outcomes")

if os.environ.get("FAIR_STMOE_QUALITATIVE_FIGURES", "0") == "1":
    import numpy as np
    import nibabel as nib
    import matplotlib.pyplot as plt
    import random

    from pathlib import Path
    from google.colab import drive

    drive.mount("/content/drive")

    ROOT = Path("/content/drive/MyDrive/Brain_Age_Research/Datasets")
    OUTPUT = ROOT.parent / "Visualizations"
    OUTPUT.mkdir(parents=True, exist_ok=True)

    SEED = 42
    SAMPLES_PER_DATASET = 1
    DPI = 300

    rng = random.Random(SEED)

    DATASETS = {
        "IXI": ROOT / "IXI",
        "Dallas Lifespan": ROOT / "Dallas_Lifespan",
        "PEARL-Neuro": ROOT / "PEARL_Neuro",
        "Parkinson's": ROOT / "Parkinsons"
    }

    def subject_id(path):
        return next(
            (p for p in path.parts if p.startswith("sub-")),
            path.name.split("-")[0]
        )

    def session_id(path):
        return next(
            (p for p in path.parts if p.startswith("ses-")),
            None
        )

    def select_samples(name, folder):

        if name == "IXI":
            t1_files = sorted(
                p for p in folder.rglob("*.nii*")
                if p.name.endswith((".nii", ".nii.gz"))
            )
        else:
            t1_files = sorted(folder.rglob("*_T1w.nii*"))

        fmri_files = sorted(
            p for p in folder.rglob("*_bold.nii*")
            if "rest" in p.name.lower()
            and p.name.endswith((".nii", ".nii.gz"))
        )

        t1_files = [
            p for p in t1_files
            if "derivatives" not in p.parts
        ]

        fmri_files = [
            p for p in fmri_files
            if "derivatives" not in p.parts
        ]

        t1_map, fmri_map = {}, {}

        for p in t1_files:
            t1_map.setdefault(subject_id(p), []).append(p)

        for p in fmri_files:
            fmri_map.setdefault(subject_id(p), []).append(p)

        paired = set(t1_map) & set(fmri_map)
        available = sorted(
            paired if paired else set(t1_map) | set(fmri_map)
        )

        if not available:
            print(f"WARNING: No MRI files found for {name}")
            return []

        selected = rng.sample(
            available, min(SAMPLES_PER_DATASET, len(available))
        )

        samples = []

        for sid in selected:

            t1 = rng.choice(t1_map[sid]) if sid in t1_map else None

            functional = fmri_map.get(sid, [])

            if t1 and functional:
                matched = [
                    p for p in functional
                    if session_id(p) == session_id(t1)
                ]
                functional = matched or functional

            fmri = rng.choice(functional) if functional else None

            samples.append((name, sid, t1, fmri))

        print(f"\n{name}")
        print(f"  T1 scans: {len(t1_files)}")
        print(f"  fMRI scans: {len(fmri_files)}")
        print(f"  Paired participants: {len(paired)}")
        print(f"  Selected participants: {selected}")

        return samples

    def load_mri(path):

        if path is None:
            return None, None, None

        img = nib.load(str(path))
        original_shape = img.shape
        timepoint = None

        if len(original_shape) == 4:

            timepoint = original_shape[3] // 2

            volume = np.asarray(
                img.dataobj[..., timepoint],
                dtype=np.float32
            )

            img = nib.Nifti1Image(volume, img.affine)

        elif len(original_shape) != 3:
            raise ValueError(f"Unsupported MRI shape: {original_shape}")

        img = nib.as_closest_canonical(img)
        volume = img.get_fdata(dtype=np.float32)

        volume = np.nan_to_num(volume)

        foreground = volume[volume > 0]

        if foreground.size:
            low, high = np.percentile(foreground, [1, 99])
        else:
            low, high = np.percentile(volume, [1, 99])

        volume = np.clip(volume, low, high)
        volume = (volume - low) / max(high - low, 1e-8)

        return volume, original_shape, timepoint

    def get_views(volume):

        if volume is None:
            return [None, None, None]

        x, y, z = [s // 2 for s in volume.shape]

        axial = np.rot90(volume[:, :, z])
        coronal = np.rot90(volume[:, y, :])
        sagittal = np.rot90(volume[x, :, :])

        return [axial, coronal, sagittal]

    samples = []

    for name, folder in DATASETS.items():
        samples.extend(select_samples(name, folder))

    if not samples:
        raise RuntimeError("No MRI samples were found.")

    fig, axes = plt.subplots(
        len(samples), 6,
        figsize=(19, 3.5 * len(samples)),
        squeeze=False,
        facecolor="white"
    )

    column_titles = [
        "T1 MRI\nAxial",
        "T1 MRI\nCoronal",
        "T1 MRI\nSagittal",
        "4D fMRI\nAxial",
        "4D fMRI\nCoronal",
        "4D fMRI\nSagittal"
    ]

    for col, title in enumerate(column_titles):
        axes[0, col].set_title(
            title, fontsize=13, fontweight="bold", pad=15
        )

    for row, (name, sid, t1_path, fmri_path) in enumerate(samples):

        t1_volume, t1_shape, _ = load_mri(t1_path)
        fmri_volume, fmri_shape, timepoint = load_mri(fmri_path)

        images = get_views(t1_volume) + get_views(fmri_volume)

        print(f"\n{name} — {sid}")
        print(f"  T1 shape: {t1_shape}")
        print(f"  fMRI shape: {fmri_shape}")
        print(f"  fMRI temporal index: {timepoint}")
        print(f"  T1 file: {t1_path.name if t1_path else 'N/A'}")
        print(f"  fMRI file: {fmri_path.name if fmri_path else 'N/A'}")

        for col, image in enumerate(images):

            ax = axes[row, col]

            if image is not None:
                ax.imshow(
                    image,
                    cmap="gray",
                    vmin=0,
                    vmax=1,
                    interpolation="nearest"
                )
            else:
                ax.set_facecolor("#eeeeee")
                ax.text(
                    0.5, 0.5,
                    "Not Available",
                    ha="center",
                    va="center",
                    fontsize=11,
                    color="gray",
                    transform=ax.transAxes
                )

            ax.set_xticks([])
            ax.set_yticks([])

            for spine in ax.spines.values():
                spine.set_visible(False)

        axes[row, 0].set_ylabel(
            f"{name}\n{sid}",
            fontsize=12,
            fontweight="bold",
            rotation=0,
            labelpad=65,
            va="center"
        )

    plt.subplots_adjust(
        left=0.13,
        right=0.99,
        top=0.92,
        bottom=0.02,
        wspace=0.04,
        hspace=0.12
    )

    fig.suptitle(
        "Representative Structural and Functional MRI Samples",
        fontsize=18,
        fontweight="bold",
        y=0.985
    )

    save_path = OUTPUT / "All_Datasets_MRI_Samples.png"

    fig.savefig(
        save_path,
        dpi=DPI,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.show()

    print("\nVisualization successfully saved:")

    import numpy as np
    import pandas as pd
    import nibabel as nib
    import matplotlib.pyplot as plt

    from pathlib import Path
    from google.colab import drive
    from IPython.display import display

    drive.mount("/content/drive")

    ROOT = Path("/content/drive/MyDrive/Brain_Age_Research")
    RAW = ROOT / "Datasets"
    PROCESSED = ROOT / "Preprocessed_Training"
    OUTPUT = ROOT / "Visualizations"

    OUTPUT.mkdir(parents=True, exist_ok=True)

    SEED = 42
    DPI = 1000
    SAMPLES_PER_DATASET = 1
    SPLIT = "Train"

    rng = np.random.default_rng(SEED)

    manifest = pd.read_csv(
        PROCESSED / "Splits/Processed_Scan_Manifest.csv",
        dtype={"Participant_ID": str}
    )

    manifest = manifest[
        (manifest.Status == "Completed") &
        (manifest.Split == SPLIT)
    ].copy()

    ixi = manifest[
        (manifest.Dataset == "IXI") &
        (manifest.Modality == "T1")
    ]

    ixi_samples = ixi.sample(
        n=min(SAMPLES_PER_DATASET, len(ixi)),
        random_state=SEED
    )

    samples = [
        ("IXI — T1 MRI", row)
        for _, row in ixi_samples.iterrows()
    ]

    dallas = manifest[
        manifest.Dataset == "Dallas_Lifespan"
    ]

    paired_sessions = (
        dallas.groupby(["Participant_ID", "Session"])
        .Modality.nunique()
        .reset_index(name="Modalities")
    )

    paired_sessions = paired_sessions[
        paired_sessions.Modalities == 2
    ].drop_duplicates("Participant_ID")

    selected_sessions = paired_sessions.sample(
        n=min(SAMPLES_PER_DATASET, len(paired_sessions)),
        random_state=SEED
    )

    for _, selected in selected_sessions.iterrows():

        subset = dallas[
            (dallas.Participant_ID == selected.Participant_ID) &
            (dallas.Session == selected.Session)
        ]

        for modality, label in [
            ("T1", "Dallas — T1 MRI"),
            ("Resting_fMRI", "Dallas — 4D fMRI")
        ]:

            row = subset[
                subset.Modality == modality
            ].sample(
                n=1,
                random_state=SEED
            ).iloc[0]

            samples.append((label, row))

    assert samples, "No eligible MRI samples found."

    def load_volume(path, timepoint=None):

        img = nib.load(str(path))
        original_shape = img.shape

        if len(original_shape) == 4:

            if timepoint is None:
                timepoint = original_shape[3] // 2

            volume = np.asarray(
                img.dataobj[..., timepoint],
                dtype=np.float32
            )

            img = nib.Nifti1Image(volume, img.affine)

        elif len(original_shape) != 3:
            raise ValueError(f"Unsupported shape: {original_shape}")

        img = nib.as_closest_canonical(img)

        volume = img.get_fdata(dtype=np.float32)
        spacing = nib.affines.voxel_sizes(img.affine)

        return volume, original_shape, timepoint, spacing, img.affine

    def get_views(volume, spacing):

        x, y, z = [s // 2 for s in volume.shape]

        return [
            (
                np.rot90(volume[:, :, z]),
                spacing[1] / spacing[0]
            ),
            (
                np.rot90(volume[:, y, :]),
                spacing[2] / spacing[0]
            ),
            (
                np.rot90(volume[x, :, :]),
                spacing[2] / spacing[1]
            )
        ]

    fig, axes = plt.subplots(
        len(samples), 6,
        figsize=(18, 3.4 * len(samples)),
        squeeze=False,
        facecolor="white"
    )

    column_titles = [
        "Axial", "Coronal", "Sagittal",
        "Axial", "Coronal", "Sagittal"
    ]

    for col, title in enumerate(column_titles):

        axes[0, col].set_title(
            title,
            fontsize=14,
            fontweight="bold",
            pad=12
        )

    fig.text(
        0.34, 0.965,
        "Before Preprocessing",
        ha="center",
        fontsize=19,
        fontweight="bold"
    )

    fig.text(
        0.77, 0.965,
        "After Preprocessing",
        ha="center",
        fontsize=19,
        fontweight="bold"
    )

    qc_records = []

    for index, (label, row) in enumerate(samples):

        original_path = RAW / row.Dataset / row.File
        processed_path = PROCESSED / row.Processed_File

        before, shape_before, timepoint, spacing_before, affine_before = (
            load_volume(original_path)
        )

        after, shape_after, _, spacing_after, affine_after = (
            load_volume(processed_path, timepoint)
        )

        scale = float(row.Normalization_Scale)

        before_matched = before / scale

        assert before_matched.shape == after.shape
        assert np.allclose(
            affine_before, affine_after,
            atol=1e-3, rtol=1e-5
        )

        sample = before_matched[::3, ::3, ::3]
        foreground = sample[
            np.isfinite(sample) & (sample != 0)
        ]

        if foreground.size:
            vmin, vmax = np.percentile(foreground, [1, 99])
            vmin = min(0, float(vmin))
        else:
            vmin, vmax = 0, 1

        if vmax <= vmin:
            vmax = vmin + 1e-8

        views = (
            get_views(before_matched, spacing_before) +
            get_views(after, spacing_after)
        )

        for col, (image, aspect) in enumerate(views):

            ax = axes[index, col]

            ax.imshow(
                image,
                cmap="gray",
                vmin=vmin,
                vmax=vmax,
                aspect=aspect,
                interpolation="nearest"
            )

            ax.axis("off")

        axes[index, 0].text(
            -0.08, 0.5,
            f"{label}\n{row.Participant_ID}",
            transform=axes[index, 0].transAxes,
            fontsize=12,
            fontweight="bold",
            ha="right",
            va="center"
        )

        difference = np.abs(before_matched - after)

        preserved = np.allclose(
            before_matched,
            after,
            rtol=1e-5,
            atol=1e-6
        )

        qc_records.append({
            "Dataset": row.Dataset,
            "Participant_ID": row.Participant_ID,
            "Session": row.Session,
            "Modality": row.Modality,
            "Original_Shape": str(shape_before),
            "Processed_Shape": str(shape_after),
            "Timepoint": timepoint,
            "Normalization_Scale": scale,
            "Mean_Absolute_Difference": float(difference.mean()),
            "Maximum_Absolute_Difference": float(difference.max()),
            "Sampled_Volume_Preserved": preserved,
            "Original_File": row.File,
            "Processed_File": row.Processed_File
        })

        print(f"\n{label} — {row.Participant_ID}")
        print(f"Original shape: {shape_before}")
        print(f"Processed shape: {shape_after}")
        print(f"Temporal index: {timepoint}")
        print(f"Mean absolute difference: {difference.mean():.10f}")
        print(f"Sampled volume preserved: {preserved}")

    plt.subplots_adjust(
        left=0.16,
        right=0.99,
        top=0.90,
        bottom=0.025,
        wspace=0.06,
        hspace=0.12
    )

    fig.add_artist(
        plt.Line2D(
            [0.575, 0.575],
            [0.025, 0.92],
            transform=fig.transFigure,
            color="gray",
            linewidth=1,
            linestyle="--"
        )
    )

    figure_path = OUTPUT / "Before_After_Preprocessing.png"

    fig.savefig(
        figure_path,
        dpi=DPI,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.show()

    qc = pd.DataFrame(qc_records)

    qc.to_csv(
        OUTPUT / "Before_After_Visualization_QC.csv",
        index=False
    )

    print("\n========== STRUCTURAL PRESERVATION CHECK ==========")

    display(qc[[
        "Dataset",
        "Participant_ID",
        "Modality",
        "Original_Shape",
        "Processed_Shape",
        "Mean_Absolute_Difference",
        "Maximum_Absolute_Difference",
        "Sampled_Volume_Preserved"
    ]])

    print("\nFigure saved to:", figure_path)
    print("Quality-control report saved to:", OUTPUT)
