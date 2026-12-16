# Do tracked mesoscope neurons keep their response profile across days?

Clean re-do of the chronic analyses in `../pairwise_correl.py` and
`../meso_concat.py::chronic_pair_feature_corr_subject`.

* `data.py`: ROICaT cluster UIDs (FlatIron ROICaT mirror, cached in
  `~/chronic_csv/ROICaT`) attached to the per-trial window features of
  `../dorsal_maps/extract_meso.py`. The ROI rows of the cached features are
  rebuilt and checked (row count and region id of every row). Sessions whose
  histology changed after the dorsal_maps extraction (all SP058) are
  re-extracted from the deconvolved traces. Output: `output/sessions/<subject>/*.npz`.
* `data20.py`: re-extracts the same rows in 0.1 s bins (stimulus 0-0.4 s, movement
  -0.4-0.4 s, feedback 0-0.4 s, pre-stimulus baseline -0.2-0 s) for the 20-value
  profile of `stability.py`. Output: `output/sessions20/<subject>/*.npz`.
* `qc.py`: spatial tracking QC from ROI pixel positions (pairwise affine
  registration of sessions, deviation vs nearest-neighbour distance).
  Output: `output/qc_positions.parquet`.
* `stability.py`: response profile = 20 values, 0.2 s windows throughout: 2 post-stimulus
  windows x {stim L, stim R}, 4 peri-movement windows x {correct L, correct R, error},
  2 post-feedback windows x {correct, error} (since 2026-11-18; the earlier 27-value
  profile's outputs are kept in `output/v27/`). Reliability metrics, all against the even/odd-trial
  within-session baseline (profile, activity level, selectivity maps,
  sensitivity persistence, decoders; see docstring). Output: `output/pairs.csv`,
  `sessions.csv`, `neurons.parquet`, `neuron_sessions.parquet`.
* `trends.py`: per-neuron trend of stimulus selectivity over days (permutation test).
* `decoder_drift.py`: stimulus/choice decoders across days: transfer matrix (per direction),
  recalibrated vs fixed z-scoring, weight cosine (`decoder_drift.parquet`).
* `regions.py`: profile stability index per cortical region (Beryl; AUD pooled), chance from a
  same-region partner (`region_pairs.csv`, `region_positions.parquet`).
* `si_profiles.py`: SI on the response profile: profile variants (correct only,
  contrast-balanced), reliability groups judged on other sessions, per-window reliability,
  example population matrices (`si_pairs.csv`, `si_features.npz`, `si_example.npz`).
* `tuning.py`: core neurons (reliable on other sessions and confidently tracked: median
  deviation/NN distance < 0.2; ROICaT's `cluster_silhouette` is not on the mirror for these
  mice), tuning groups (stimulus, choice, movement, outcome; judged on other sessions) and the
  stability of each profile block per group over days (`tuning_pairs.csv`,
  `tuning_elements.npz`, `tuning_groups.csv`).
* `figure.py`: `tracking_qc.pdf`, `chronic_stability.pdf`, `regions.pdf`, `si_profiles.pdf`, `tuning_drift.pdf` (+ `tuning_rates.csv`), `decoder_drift.pdf` (not in the report), `summary.txt`.
* `report/report.tex`: LaTeX report (compile with `tectonic report.tex`).
* `examples.py`: example neurons (footprints, rasters, d' over days),
  `examples_stable.pdf`, `examples_losing.pdf`, `examples_metrics.pdf`,
  `sensitivity_trends.pdf`. Downloads the traces of the example FOVs only.

Every figure has a LaTeX caption (`.tex`) next to it. Run in order with the `iblenv`
environment: `data.py, data20.py, qc.py, stability.py, decoder_drift.py, regions.py, si_profiles.py, tuning.py, trends.py, figure.py, examples.py`.
