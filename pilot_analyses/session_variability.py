"""Session-to-session variability of the atlas coordinates of ROICaT-tracked ROIs.

An ROI that ROICaT tracks across sessions is the same neuron, so its atlas
coordinates (ML, AP, DV) should be the same in every session; any difference
measures the session-to-session variability of the projection onto the atlas.

For the sessions of one subject, the script loads the coordinates of the ROIs
tracked in every session from one or more `mpciROIs.mlapdv*.npy` files, computes
per ROI and session pair the signed differences (later minus earlier session)
and the 3D distance, and compares the files side by side. All ROIs used are
tracked in every session and have finite coordinates in every file and session,
so all pairs and files are compared on the same ROIs.

Runs on whiterussian, cell by cell: the loader reads `/mnt/s0/Data/Subjects`
directly. Set the constants in the settings cell.

Outputs go to `session_variability/output/<subject>/` next to this script, and
are overwritten on every run:

- `coordinates.csv`: one row per ROI, session and mlapdv file, coordinates in µm
  (gitignored)
- `1_mean_distance.png`: mean 3D distance per mlapdv file
- `2_scatter_<file>.png`: ML/AP and ML/DV of every ROI in every session
- `3_heatmap_<file>.png`: mean 3D distance per session pair
- `4_mean_coordinates.png`: mean ML, AP, DV per session against date
- `5_differences_vs_days_<file>.png`: signed differences against days between sessions
- `6_distance_per_roi_<file>.png`: mean ± SD of the 3D distance per ROI
"""

# %%
from pathlib import Path

import chronic_data_loader
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from one.api import ONE

# %% settings
# full (/mnt/s0/Data/Subjects/...) or short (subject/date/number) paths, one subject
SESSION_PATHS = [
    "SP058/2024-06-19/001",
    "SP058/2024-06-20/001",
    "SP058/2024-06-21/001",
    "SP058/2024-06-25/001",
    "SP058/2024-06-26/001",
    "SP058/2024-07-02/001",
    "SP058/2024-07-04/001",
    "SP058/2024-07-05/001",
    "SP058/2024-07-09/001",
    "SP058/2024-07-10/001",
    "SP058/2024-07-12/001",
    "SP058/2024-07-16/001",
    "SP058/2024-07-18/001",
    "SP058/2024-07-19/001",
    "SP058/2024-07-23/001",
    "SP058/2024-07-24/001",
    "SP058/2024-07-25/001",
]
# SUBJECT = "SP058"
# LOCATION = "server"
# BASE_FOLDER_LOCAL_SERVER = Path("/mnt/s0/Data/Subjects")

# session_paths = (Path(__file__).parent.parent / "canonical_sessions_2.txt").read_text().split("\n")
# SESSION_PATHS = sorted([s for s in session_paths if s.startswith(SUBJECT)])
# reference_session_path = "SP058/2024-08-14/001"
# reference_session_path = BASE_FOLDER_LOCAL_SERVER / reference_session_path

# file names inside alf/FOV_xx/, compared side by side
MLAPDV_FILES = ["mpciROIs.mlapdv.npy", "mpciROIs.mlapdv_estimate.npy"]
# ScanImage FOV names; None takes the FOVs present in every session
FOVS = None

AXES = ["ml", "ap", "dv"]

# %% sessions: one subject, sorted by date and number
one = ONE()
eids = [one.path2eid(path) for path in SESSION_PATHS]
unknown = [path for path, eid in zip(SESSION_PATHS, eids, strict=True) if eid is None]
if unknown:
    raise ValueError(f"no session found for {unknown}")
# path2eid gives a str or a UUID depending on the ONE cache
eids = [str(eid) for eid in eids]
duplicated = [
    path
    for path, is_dup in zip(SESSION_PATHS, pd.Series(eids).duplicated(), strict=True)
    if is_dup
]
if duplicated:
    raise ValueError(f"sessions listed more than once: {duplicated}")
if len(eids) < 2:
    raise ValueError("at least two sessions are needed")

sessions = (
    pd.DataFrame([{"eid": eid, **one.eid2ref(eid)} for eid in eids])
    .rename(columns={"sequence": "number"})
    .sort_values(["date", "number"], ignore_index=True)
)
subjects = sessions["subject"].unique()
if len(subjects) > 1:
    raise ValueError(f"sessions of more than one subject: {list(subjects)}")
subject = subjects[0]
session_labels = [
    f"{date}/{number:03d}"
    for date, number in zip(sessions["date"], sessions["number"], strict=True)
]
print(f"{subject}: {len(sessions)} sessions")
print(sessions[["date", "number", "eid"]].to_string())

# %% FOVs
fovs = (
    FOVS
    if FOVS is not None
    else chronic_data_loader.get_common_FOVs(sessions["eid"].tolist(), one=one)
)
print(f"FOVs: {fovs}")

# %% load the coordinates of the tracked ROIs, per mlapdv file
chronic_data = {
    mlapdv_file: chronic_data_loader.load_chronic_imaging(
        sessions["eid"].tolist(),
        FOVs=fovs,
        one=one,
        location="server",
        mlapdv_file=mlapdv_file,
        metadata_only=True,
    )
    for mlapdv_file in MLAPDV_FILES
}
coords_all = (
    pd.concat(
        [
            fov_table[["roicat_UCID", "fov", *AXES]].assign(
                mlapdv_file=mlapdv_file, eid=eid
            )
            for mlapdv_file, session_tables in chronic_data.items()
            for eid, fov_tables in session_tables.items()
            for fov_table in fov_tables.values()
        ],
        ignore_index=True,
    )
    # ROIs without a roicat_UCID are not tracked
    .dropna(subset=["roicat_UCID"])
    .merge(sessions[["eid", "date", "number"]], on="eid")
)
print(
    coords_all.groupby(["mlapdv_file", "date", "number"])
    .size()
    .rename("tracked ROIs")
    .to_string()
)

# %% ROI set: tracked in every session, finite coordinates in every file and session
sessions_per_roi = coords_all.groupby(["fov", "roicat_UCID"])["eid"].nunique()
tracked = sessions_per_roi[sessions_per_roi == len(sessions)].reset_index()
print(tracked.groupby("fov").size().rename("ROIs tracked in all sessions").to_string())

with_nan = set(coords_all.loc[coords_all[AXES].isna().any(axis=1), "roicat_UCID"])
roi_set = sorted(set(tracked["roicat_UCID"]) - with_nan)
print(
    f"{len(tracked) - len(roi_set)} ROIs removed for NaN coordinates, {len(roi_set)} ROIs kept"
)
if not roi_set:
    raise ValueError(
        "no ROI is tracked in every session with finite coordinates in every mlapdv file"
    )

# %% save the coordinates of the ROI set
output_folder = (
    Path(chronic_data_loader.__file__).parent
    / "session_variability"
    / "output"
    / subject
)
output_folder.mkdir(parents=True, exist_ok=True)
coords = coords_all.loc[
    coords_all["roicat_UCID"].isin(roi_set),
    ["mlapdv_file", "eid", "date", "number", "roicat_UCID", "fov", *AXES],
].sort_values(["mlapdv_file", "date", "number", "roicat_UCID"], ignore_index=True)
coords.to_csv(output_folder / "coordinates.csv", index=False)
print(f"{len(coords)} rows written to {output_folder / 'coordinates.csv'}")

# %% differences per ROI and session pair: later session minus earlier session
# the sort position of each session decides which session of a pair is the earlier one
ranked = coords.merge(sessions[["eid"]].reset_index(names="session_index"), on="eid")
pairs = ranked.merge(ranked, on=["mlapdv_file", "roicat_UCID"], suffixes=("_a", "_b"))
pairs = pairs[pairs["session_index_a"] < pairs["session_index_b"]].reset_index(
    drop=True
)
for axis in AXES:
    pairs[f"d_{axis}"] = pairs[f"{axis}_b"] - pairs[f"{axis}_a"]
pairs["distance"] = np.linalg.norm(pairs[[f"d_{axis}" for axis in AXES]], axis=1)
pairs["days"] = (
    pd.to_datetime(pairs["date_b"]) - pd.to_datetime(pairs["date_a"])
).dt.days
pairs = pairs[
    [
        "mlapdv_file",
        "eid_a",
        "eid_b",
        "date_a",
        "date_b",
        "days",
        "roicat_UCID",
        "distance",
    ]
    + [f"d_{axis}" for axis in AXES]
]
n_pairs = len(sessions) * (len(sessions) - 1) // 2
print(f"{n_pairs} session pairs, {len(roi_set)} ROIs, {len(pairs)} rows")

# %% 1: mean 3D distance per mlapdv file
fig, ax = plt.subplots(figsize=[4, 6])
sns.barplot(
    pairs, x="mlapdv_file", y="distance", order=MLAPDV_FILES, errorbar="sd", ax=ax
)
ax.set(xlabel="", ylabel="distance (µm), mean ± SD over ROIs and session pairs")
ax.tick_params(axis="x", labelrotation=90)
ax.set_title(f"{subject}: {len(roi_set)} ROIs, {n_pairs} session pairs")
sns.despine(fig)
fig.tight_layout()
fig.savefig(output_folder / "1_mean_distance.png", dpi=300)

# %% 2: ML/AP and ML/DV of every ROI in every session, one colour per ROI
# a qualitative palette, cycled over the ROIs
roi_colors = dict(
    zip(roi_set, sns.color_palette("tab10", n_colors=len(roi_set)), strict=True)
)
for mlapdv_file in MLAPDV_FILES:
    file_coords = coords[coords["mlapdv_file"] == mlapdv_file]
    colors = file_coords["roicat_UCID"].map(roi_colors).tolist()
    fig, axes = plt.subplots(ncols=2, figsize=[12, 6])
    for ax, axis in zip(axes, ["ap", "dv"], strict=True):
        ax.scatter(file_coords["ml"], file_coords[axis], s=1, c=colors)
        ax.set(xlabel="ML (µm)", ylabel=f"{axis.upper()} (µm)", aspect="equal")
    fig.suptitle(
        f"{subject}, {mlapdv_file}: {len(roi_set)} ROIs in {len(sessions)} sessions"
    )
    sns.despine(fig)
    fig.tight_layout()
    fig.savefig(output_folder / f"2_scatter_{Path(mlapdv_file).stem}.png", dpi=300)

# %% 3: mean 3D distance per session pair
for mlapdv_file in MLAPDV_FILES:
    mean_distance = (
        pairs[pairs["mlapdv_file"] == mlapdv_file]
        .pivot_table(index="eid_a", columns="eid_b", values="distance", aggfunc="mean")
        .reindex(index=sessions["eid"], columns=sessions["eid"])
        .set_axis(session_labels, axis=0)
        .set_axis(session_labels, axis=1)
    )
    fig, ax = plt.subplots(figsize=[9, 8])
    sns.heatmap(
        mean_distance, square=True, cbar_kws={"label": "mean distance (µm)"}, ax=ax
    )
    ax.set(xlabel="later session", ylabel="earlier session")
    ax.set_title(f"{subject}, {mlapdv_file}: mean over {len(roi_set)} ROIs")
    fig.tight_layout()
    fig.savefig(output_folder / f"3_heatmap_{Path(mlapdv_file).stem}.png", dpi=300)

# %% 4: mean ML, AP, DV per session against date
session_means = (
    coords.groupby(["mlapdv_file", "date", "number"])[AXES].mean().reset_index()
)
fig, axes = plt.subplots(nrows=3, sharex=True, figsize=[8, 9])
for ax, axis in zip(axes, AXES, strict=True):
    for mlapdv_file in MLAPDV_FILES:
        file_means = session_means[session_means["mlapdv_file"] == mlapdv_file]
        ax.plot(
            pd.to_datetime(file_means["date"]),
            file_means[axis],
            "o-",
            label=mlapdv_file,
        )
    ax.set_ylabel(f"mean {axis.upper()} (µm)")
axes[0].legend()
axes[0].set_title(f"{subject}: mean over {len(roi_set)} ROIs")
fig.autofmt_xdate()
sns.despine(fig)
fig.tight_layout()
fig.savefig(output_folder / "4_mean_coordinates.png", dpi=300)

# %% 5: signed differences against days between the two sessions
for mlapdv_file in MLAPDV_FILES:
    file_pairs = pairs[pairs["mlapdv_file"] == mlapdv_file]
    fig, axes = plt.subplots(ncols=3, sharey=True, figsize=[14, 5])
    for ax, axis in zip(axes, AXES, strict=True):
        ax.scatter(
            file_pairs["days"], file_pairs[f"d_{axis}"], s=1, alpha=0.1, color="k"
        )
        ax.axhline(0, color="gray", lw=0.5)
        ax.set(
            xlabel="days between sessions",
            ylabel=f"Δ{axis.upper()} (µm), later − earlier",
        )
    fig.suptitle(
        f"{subject}, {mlapdv_file}: {len(roi_set)} ROIs, {n_pairs} session pairs"
    )
    sns.despine(fig)
    fig.tight_layout()
    fig.savefig(
        output_folder / f"5_differences_vs_days_{Path(mlapdv_file).stem}.png", dpi=300
    )

# %% 6: mean ± SD of the 3D distance per ROI over session pairs
for mlapdv_file in MLAPDV_FILES:
    roi_distance = (
        pairs[pairs["mlapdv_file"] == mlapdv_file]
        .groupby("roicat_UCID")["distance"]
        .agg(["mean", "std"])
        .sort_values("mean")
    )
    fig, ax = plt.subplots(figsize=[14, 4])
    ax.errorbar(
        np.arange(len(roi_distance)),
        roi_distance["mean"],
        yerr=roi_distance["std"],
        fmt=".",
        ms=2,
        elinewidth=0.3,
        color="k",
    )
    ax.set(
        xlabel="ROI, sorted by mean distance",
        ylabel="distance (µm), mean ± SD over session pairs",
    )
    ax.set_title(
        f"{subject}, {mlapdv_file}: {len(roi_set)} ROIs, {n_pairs} session pairs"
    )
    sns.despine(fig)
    fig.tight_layout()
    fig.savefig(
        output_folder / f"6_distance_per_roi_{Path(mlapdv_file).stem}.png", dpi=300
    )

# %%
