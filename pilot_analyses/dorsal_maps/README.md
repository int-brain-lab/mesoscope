# Dorsal cortex maps: mesoscope vs BWM

Side-by-side dorsal cortex maps (mesoscope top row, BWM Neuropixels bottom
row). Each isocortex neuron goes into one ML-AP hexagonal bin (0.4 mm vertex
to vertex). This is a clean rebuild of `drawing.svg`; the original code was
not found.

| figure (`output/`) | content |
|---|---|
| `dorsal_windows` | analysis windows per variable and modality |
| `dorsal_counts` | neurons per bin; sessions with >= 10 neurons per bin |
| `dorsal_decoding_n10` / `_all` (+ `_scatter`: per-bin BWM vs meso) | decoding of stim side, choice, feedback (balanced accuracy) and wheel speed (R^2) per (session, bin), averaged over sessions; 10 random neurons / all neurons |
| `dorsal_tuning` / `_unfolded` | fraction of neurons significantly tuned to stim side, choice, feedback; hemispheres folded / as recorded (`_unfolded` is the `drawing.svg` replica) |

Each figure comes as `<name>.pdf` (panels plus LaTeX caption, compiled with
tectonic), `<name>_panels.pdf` and `<name>.tex`. Headline numbers are in
`output/dorsal_maps_summary.csv`.

## Pipeline

Run inside the `iblenv` conda environment, in this order:

```
python extract_meso.py   # canonical sessions -> FEATURE_ROOT/meso/<eid>.npz  (downloads; memory-mapped, ROI chunks)
python extract_bwm.py    # BWM insertions with isocortex units -> FEATURE_ROOT/bwm/<pid>.npz
python tuning.py         # output/tuning_<modality>.pqt, one row per neuron (GPU)
python decode.py         # output/decoding_<modality>.pqt, one row per session x bin x target (GPU)
python maps.py           # figures + summary

# controls (Supplementary Information)
python extract_bwm.py w03                 # BWM with mesoscope windows + frame-sampled features
python tuning.py bwm_w03 && python tuning.py bwm_w03 --features _fr
python decode.py bwm_w03 && python decode.py bwm_w03 --features _fr
python decode.py bwm meso --hex 0.5 --n10-only   # 1 mm bins
python layers.py bwm meso bwm_w03 && python layers.py bwm_w03 --features _fr
python controls.py                        # si_* figures, output/controls_summary.csv

# second round of controls
python selection.py meso bwm              # top-10 / most-active / high-contrast decoding
python selection.py meso --pool 24        # pool-size control
python tuning.py meso bwm --min-contrast 0.25
python controls2.py                       # si_strict_*, si_stim_hotspot, si_spatial_null,
                                          # si_selection, si_high_contrast; output/controls2_summary.csv
python build_report.py                    # report/: LaTeX report (v6), compiled with tectonic
python build_report_v7.py                 # report_v7/: current LaTeX report (v7), compiled with tectonic
```

`report_v7/main.tex` is the single source of the current report: figures are
cited with `\ref`, and `build_report_v7.py` copies the ten figure panels and their
captions (from `output/`, `output/v2/` and `../wheel_decoding2/output/`) into
`report_v7/figures/`. The shared web page renders the compiled `main.pdf`.

`report/` holds the LaTeX report: `main.tex` (text), one folder per main
figure in `report/figures/`, all supplementary figures in `report/si/`.
Figure panels and captions are copied from `output/` by `build_report.py`,
so captions are edited in `maps.py` / `controls.py` / `controls2.py`.
`controls2.py` needs `output/session_subjects.csv` (session -> subject, from
`one.eid2path`).

`FEATURE_ROOT` is `~/Downloads/ONE/alyx.internationalbrainlab.org/dorsal_maps`.
Signal and spike files downloaded by the extraction are deleted afterwards
to save disk space.

- `common.py`: windows, trial selection, hex binning, the tuning test and the
  sklearn reference decoders.
- `gpu_decode.py`: batched torch decoders. They match the sklearn references
  at tight solver tolerance.
- `sessions.py`: loads the per-session feature files.
- `selection.py`: decoding from the 10 most selective neurons of a bin. They
  are picked on the training trials of each outer fold, so held-out trials
  never influence the selection; with shuffled labels the scores are at
  chance. Fold-specific neuron sets are supported by `gpu_decode`.
- `controls2.py`: spatial null for map correlations. Variogram-matched
  surrogate maps (Burt et al. 2020, BrainSMASH "Base" algorithm, in torch).
  On independent smooth random maps over the real bin layout it gives 6%
  false positives at p < 0.05, against 47% for the naive Spearman p.

## Matched-window v7 report

The report uses the same 300 ms stimulus, choice, and feedback windows in
both modalities. BWM features in `bwm_matched` store native spike rates.
The original feature and score caches remain available in `bwm` and
`output/v2`. The current report uses `output/v7_matched`.

With ONE configured and the BWM package available in the environment, run

```sh
python extract_bwm.py matched 2
python extract_bwm.py matched
python rebuild_matched_report.py
```

The first command checks extraction on two probes. Extraction skips completed
probes. Set `BWM_EXTRACT_WORKERS` to adjust download and extraction concurrency
(default three). The rebuild checks unit identities, trials and wheel features
against the original cache before changing the report. The rebuild requires
Tectonic on `PATH`.

Figures 1 and 2 show all-neuron and top-10 decoding on matched observations.
For Figure 2, each target uses ten units ranked over the full session by
absolute d-prime for binary targets or absolute Pearson correlation for wheel
targets. The scoring folds all use the same selected units.
Figure 3 shows single-neuron tuning and wheel correlations, with valid-test
denominators. All maps use 0.5 mm mesoscope hexagons and BWM insertion dots.

## Trial time-course PCA pilot

Run `python pca_timecourses.py --jobs 4` with ONE configured for the internal
Alyx server and the `brainwidemap` package importable in `iblenv`. For a
local clone of `paper-brain-wide-map`, add its root to `PYTHONPATH`.
Then run `python pca_pilot.py`. Both stages can run separately by modality
using `--modality meso` or `--modality bwm`.

The pilot caches 200 ms neural samples from the trial epoch separately from the
report data. It excludes trials with out-of-order task events or events outside
their recorded interval and keeps the report's fold assignments for the
retained trials. Each PCA fit uses training samples only, with equal weight per
trial and shared temporal support excluded. The paired all-neuron decoder uses
the same training scaler and folds. The figure, session-weighted summary,
per-location scores, trial coverage, and fold settings are written to
`output/v7_matched/pca_pilot/`.

For the whole-session mesoscope variant, run
`python pca_timecourses.py --whole-meso --jobs 4` followed by
`python pca_whole_meso.py`. It pools valid isocortex neurons across each of
the same eight mesoscope sessions and fits one unwhitened PCA basis over all
vetted trial epochs. The paired all-neuron analysis uses the same centering and
scaling. Component count and decoder penalties are tuned on training trials.
The PCA basis includes neural activity from the decoder test trials. Results
are written separately to `output/v7_matched/pca_whole_meso/`.

To rebuild the mesoscope-only maps for 5, 20, and 50 PCs, run
`python pca_timecourses.py --all-meso --subjects Y:/Subjects --jobs 12` and then
`python pca_meso_maps.py --basis hex`. The decoder can run concurrently
with extraction using `--follow`. It uses a common cohort across all
three component counts and writes a standalone supplementary figure, scores,
and coverage to `output/v7_matched/pca_meso_maps/`. The Subjects share is
read-only, and ONE supplies recordings that are missing or fail validation on
the share. Include the completed figure in the report with
`python build_report_v7.py --figure pca_meso_maps`.
Once the local-basis maps are ready, run
`python pca_meso_maps.py --basis session` to generate the separate
shared-basis supplement with the same observations, color limits, and
all-neuron reference. Include it with
`python build_report_v7.py --figure pca_meso_shared_basis`.
Rows show mesoscope, full BWM, and BWM within 50% relative pial depth.
Spatial observations require 10 valid neurons per target and 50 eligible trials.
Use `python maps_v2.py --cmap NAME` to change the shared map palette
(default `plasma`).

The 50% depth selection uses the 25-micron Allen CCF streamline lookup via
`iblatlas.streamlines.utils.xyz_to_depth`. The supplement shows per-layer
depth distributions and probe eligibility. Figure 5 pools Beryl VISa and
VISam and fits 10-unit decoders by registered layer. Mesoscope ROIs are
assigned to L2/3 in that plot. The bottom row shows individual BWM results
for sessions with at least 10 units in every layer.

Figure 6 repeats the same analysis for posterior MOs across L2/3, L5 and pooled
L6. It selects BWM probes with MOs unit-centroid AP below 2 mm and uses the full mesoscope
MOs reference. To rebuild the figure from the matched feature caches, run:

```sh
python decode_bwm_depth.py --region mos
python decode_bwm_depth.py --region mos --meso-reference
python depth_profile.py --region mos
python build_report_v7.py --figure depth_mos
```

## Figure 4 regional analysis

Run `python region_variance.py` followed by
`python build_report_v7.py --figure region_variance`. The regional and
trial-shuffle tables from `decode_region.py` are checked against the matching
cohort from Figures 1 and 2. The stats CSV includes the blocked region permutation
test, Holm corrections and the five-target omnibus result. The build refits
the variance-component bootstrap from the matched scores.

The published BWM reference uses the stage-2 tables when available. The
fallback is `reference/bwm_published_region_row.pdf`, a vector crop of the
published row in commit `3475913`, with the original balanced accuracy and
wheel velocity. The fallback uses `pikepdf` to place the reference in panel a.

## Conditional null targets

From this directory in `iblenv`, build the trial catalog and run a session check.
Use `--subjects` with a local mesoscope archive when available. The BWM build
uses the `brainwidemap` package to locate cached trial tables from the BWM
release and falls back to ONE when needed.

```powershell
python null_targets.py meso --subjects Y:/Subjects
python null_targets.py bwm
python null_significance.py tuning meso --session SESSION_UUID
python null_significance.py decoding bwm --session SESSION_UUID --target stim --method top10
```

The catalog and its `binary_audit.csv` and `wheel_audit.csv` tables live under
`output/v7_matched/null_targets/conditional_v1/`. Draw IDs are zero-based
and stable across batch sizes. `NullCatalog("meso").session(eid).read("stim", range(64))`
returns stimulus-side and contrast updates aligned to the report trials.
Use the `wheel_finite` view for single-unit wheel tuning.

- Stimulus side is shuffled within contiguous blocks, choice and zero-contrast
  status. Choice and feedback swap jointly between adjacent trials within each
  block, stimulus side and zero-contrast group.
- Wheel draws use same-modality donor sessions, excluding the recipient.
  Each chunk retains all six bins per trial and can cross donor boundaries.
  `wheel_provenance()` gives the contributing sessions and acquisition trials.

The significance CLI writes per-unit or per-decoder Parquet files with the
observed score, null quantiles, p-value, valid draw count and status. Tuning
uses 3,000 draws. Decoding uses 200 by default and 1,000 with `--production`.
It refits the decoder and repeats any target-dependent selection for each draw.
Production commands skip completed Parquet files. Binary and top-10 decoders
also resume from saved draw batches within a target. Use `--batch` to limit
memory use while scoring a batch.
These outputs are separate from the existing report tables. The wheel
significance test uses absolute correlation for tuning and held-out R² for decoding.

Figures 3, 5, 6 and 8 read the 3,000-draw single-unit outputs. Generate tuning
for `meso`, `bwm` and `bwm_pial50pct` before rebuilding those figures. To
refresh the report panels from existing results, run `maps_v2.py --tuning-only`,
`depth_profile.py` for each region, and `../wheel_decoding2/fig_population.py`.
Run `randomization_figure.py` and `mannwhitney_figure.py` for the supplementary
illustrations of the randomization and single-neuron statistic.

## Choices and caveats

- **Data.** Meso uses 153 of the 165 sessions in `canonical_sessions.txt`.
  The other 12 failed: 9 (SP072, SP075, SP076) have no region or position
  datasets on Alyx, and 3 have `mpci.times` / signal length mismatches.
  BWM uses the 2023_12 release (`bwm_query`): 351 insertions in 288
  sessions, good units only.
- **Region labels.** Neurons are restricted to Cosmos Isocortex. Meso
  labels are the latest on Alyx (histology `mpciROIs.brainLocationIds_ccf_2017`
  when present, else `_estimate`). Only 25 of 165 sessions have histology
  labels; see `output/meso_region_sources.csv`.
- **Windows.** BWM stim [0, 0.1] s after stimulus onset, choice [-0.1, 0] s
  before movement onset, feedback [0, 0.2] s. Meso windows are 0.3 s long
  (frame period about 0.2 s), read from the linearly interpolated
  deconvolved trace with per-ROI time offsets.
- **Unbiased sessions.** 55 meso sessions have only 0.5 blocks. The BWM test
  uses the 0.8 / 0.2 blocks only, so these sessions are tested within their
  0.5 block (earlier versions left them untested and counted them as untuned).
- **Tuning.** `mpciROIs.taskTunedP` is not on Alyx and Yanliang's BWM
  p-values are not in the aggregates. Both modalities therefore use a GPU
  re-implementation of `brainwidemap` `get_{stim,choice,feedback}_time_shuffle`.
  On 60 neurons it agreed with the original on p < 0.05 in 97-100% of
  cases.
- **Decoding.** Sessions need at least 50 trials and at least 10 neurons in
  a bin. Use the "all neurons" maps with care: meso bins hold hundreds of
  neurons, so their scores are not comparable to BWM. The `n10` version
  makes the two rows comparable.
