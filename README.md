# INM HIV-1 CRL5 manuscript: data and scripts

Data, analysis scripts, and deposited results for:

> Kumar V, Palar A, Krogan NJ, Echeverria I, Sali A. Modeling networks of direct protein–protein contacts based on affinity purification–mass spectrometry data.

INM reads AP-MS spectral counts and SAINT scores and samples networks of direct protein contacts. The modeling code is the companion repository [vipul2732/integrative_network_modeling](https://github.com/vipul2732/integrative_network_modeling). The copy of that code under `script/` in this repository is the snapshot that produced the deposited results. Use this snapshot to reproduce the paper. Use `vipul2732/integrative_network_modeling` to run INM on a new dataset. 


## Repository layout

| Path | Contents |
| --- | --- |
| `input/cullin/` | AP-MS workbooks and JSON configs for HIV-1 WT, HIV-1 ΔVif, and mock |
| `input/cullin/1-s2.0-S1931312819302537-mmc2.xlsx` | Published supplementary table from Hüttenhain et al., Cell Host & Microbe 2019 |
| `script/` | Preprocessing, sampling, benchmark, and figure scripts |
| `results/cullin_{wt,vif,mock}_config_multi_seeds/` | Deposited chain summaries and `all_pairs.tsv` (posterior samples omitted; see below) |
| `manuscript_figures(figures_sourcefiles_and_scripts)/` | Current manuscript figures, Figure 1 through Figure S11. Each figure folder holds the figure, its source tables, and the scripts used to draw it |
| `dec_2026(figures_sourcefiles_and_scripts)/` | Previous December 2026 figure deposit |
| `post_sampling_analysis/base_models/` | Sampling precision, model precision, and main-cluster edge frequencies |
| `database/corum_humanComplexes.tsv` | CORUM table used in the benchmarks |
| `pdb/` | Direct-contact validation code and the deposited contact tables |

## Installation

```bash
conda env create -f environment.yml
conda activate inm-py310
python -c "import numpyro, jax, pandas, openpyxl, sklearn, networkx; print('ok', jax.devices())"
```

CPU-only JAX is installed by default. For CUDA 12, run `pip install "jax[cuda12]" jax-cuda12-plugin` after activating the environment.

PDB contact validation also needs FreeSASA and Biopython (`pip install biopython freesasa`). AlphaFold 3 metrics are the deposited summaries in `manuscript_figures(figures_sourcefiles_and_scripts)/Figure_S07/source_data/`. Recomputing those structures requires access to AlphaFold 3, which is not redistributed here.

## Input data

Each condition is one workbook. The modeled sheet is `Table_S1A` (the first sheet). Columns are `Bait`, `PreyGene`, `SaintScore`, `Spec`, and `ctrlCounts`.

| Condition | Workbook | Config |
| --- | --- | --- |
| HIV-1 WT (Vif expressed) | `input/cullin/cullin_wt/cullin_wt.xlsx` | `input/cullin/cullin_wt/cullin_wt_config.json` |
| HIV-1 ΔVif | `input/cullin/cullin_vif/cullin_vif.xlsx` | `input/cullin/cullin_vif/cullin_vif_config.json` |
| Mock | `input/cullin/cullin_mock/cullin_mock.xlsx` | `input/cullin/cullin_mock/cullin_mock_config.json` |

The source experiment is Hüttenhain et al., Cell Host & Microbe 26:555–570.e7 (2019), supplementary file mmc2. The three workbooks above are that table split by infection condition.

Configs set `model23_n`, 1,000 warmup steps, 10,000 sampling steps, SAINT thresholds from 0.5 to 1.0, and indirect SAINT scores (geometric mean, minimum 0.3). `max_proteins` defaults to 80 in `script/run.py`. After the SAINT ≥ 0.5 filter, 77 proteins remain in each condition (2,926 pairs). SAINT bait labels such as `CBFBwt_MG132` are mapped onto the bait proteins before the pairwise SAINT matrix is built.

Ablation configs in the same folders set the model name to `model23_n_no_corr`, `model23_n_no_saint`, or `model23_n_no_priors`.

## Smoke test

This checks preprocessing and sampling. It does not reproduce the manuscript posteriors.

```bash
cd script
python run_multiple_seeds.py \
  --config ../input/cullin/cullin_mock/cullin_mock_config.json \
  --seeds 13 \
  --output-dir ../results/smoke_mock \
  --test \
  --cpu
```

`--test` uses 100 warmup steps and 500 samples. A finished run writes `results/smoke_mock/seed_13/config.json` and a pickle of samples.

## Reproduce the manuscript sampling

Run three chains for each condition. On a GPU this is hours per chain. On a CPU it is substantially longer. The first chain pays a one-time JAX compilation cost.

```bash
cd script
for cond in cullin_wt cullin_vif cullin_mock; do
  python run_multiple_seeds.py \
    --config ../input/cullin/${cond}/${cond}_config.json \
    --seeds 13 42 71 \
    --output-dir ../results/${cond}_config_multi_seeds \
    --cpu
done
```

Drop `--cpu` when JAX can see a GPU.

Then, for each condition, merge chains, write diagnostics, and export pair probabilities:

```bash
for run in cullin_wt_config_multi_seeds cullin_vif_config_multi_seeds cullin_mock_config_multi_seeds; do
  python merge_and_analyze_convergence.py ../results/${run}
  python extract_all_pairs.py \
    --results ../results/${run}/merged/merged_chains.pkl \
    --output ../results/${run}/all_pairs.tsv
done
```

Sampling precision uses Hamming clustering of the merged draws. The chain-mixing test keeps clusters with at least 20 draws (`script/compute_post_sampling_imp_metrics.py --min-cluster-size-mixing 20`).

Leave-one-term-out models (Figure 4) use `script/run_ablated_models.py`. Run it from the repository root. The script forces CPU sampling (`JAX_PLATFORMS=cpu`).

```bash
python script/run_ablated_models.py \
  --config input/cullin/cullin_wt/cullin_wt_config.json \
  --base-dataset cullin_wt_config_multi_seeds \
  --seeds 13 42 71 \
  --results-dir script/results
```

Repeat with the `cullin_vif` and `cullin_mock` configs and base-dataset names `cullin_vif_config_multi_seeds` and `cullin_mock_config_multi_seeds`. Outputs are written to `script/results/cullin_<condition>_no_corr`, `_no_saint`, and `_no_priors`.

Cost-versus-accuracy perturbations (Figures 3, S8, and S9) use `script/run_cost_validation.sh`. The true-model reference is the mean sigmoid probability over the merged draws.

### Files that are not in git

GitHub rejects files larger than 100 MB. These products of a full run are omitted:

- Posterior sample pickles (`.pkl`), including `merged/merged_chains.pkl`. The three base-model runs together are about 4 GB, and the ablation runs are larger.
- `binary_edges_full.npy` matrices from the ablation ensembles.
- The full BioGRID, IntAct, and STRING dumps, and the PDB mmCIF cache (`pdb/cache/`).

The manuscript figures and the tables used to draw them are in `manuscript_figures(figures_sourcefiles_and_scripts)/`. Regenerating the underlying samples from scratch requires the sampling commands above.

## Deposited results and manuscript figures

Pair probabilities for the consensus analysis, one row per protein pair:

- `results/cullin_wt_config_multi_seeds/all_pairs.tsv`
- `results/cullin_vif_config_multi_seeds/all_pairs.tsv`
- `results/cullin_mock_config_multi_seeds/all_pairs.tsv`

Columns are `Protein1`, `Protein2`, and `Probability`.

Manuscript figures, source tables, and figure scripts are in `manuscript_figures(figures_sourcefiles_and_scripts)/`. The published panel in each folder is `Figure_XX.png`. Computed panels also keep their source tables in `source_data/` and the drawing scripts in `scripts/`.

| Manuscript item | Where to look |
| --- | --- |
| Figure 1 | `manuscript_figures(figures_sourcefiles_and_scripts)/Figure_01/Figure_01.png` |
| Figure 2, database and PDB direct-contact benchmarks | `manuscript_figures(figures_sourcefiles_and_scripts)/Figure_02/`. Pair-level calls are the `source_data/cullin_*_database_comparison_*.tsv` files. |
| Figure 3, score perturbations, HIV-1 WT | `manuscript_figures(figures_sourcefiles_and_scripts)/Figure_03/Figure_03.png` and `source_data/perturbation_results.tsv` |
| Figure 4, full model versus ablations | `manuscript_figures(figures_sourcefiles_and_scripts)/Figure_04/Figure_04.png` and `source_data/roc_base_vs_ablations_summary_edgefreq.tsv`. Per-condition curves are the TSVs in `source_data/roc_base_vs_ablations_curves_edgefreq/`. |
| Figure 5, WT and ΔVif communities | `manuscript_figures(figures_sourcefiles_and_scripts)/Figure_05/Figure_05.png`, `source_data/vif_dependent_communities.tsv`, and `source_data/vif_ko_communities.tsv` |
| Figure S1 | `manuscript_figures(figures_sourcefiles_and_scripts)/Figure_S01/Figure_S01.png` |
| Figures S2–S4, sampling diagnostics | `manuscript_figures(figures_sourcefiles_and_scripts)/Figure_S02/`, `Figure_S03/`, and `Figure_S04/`. Each folder has `Figure_S0X.png`, `source_data/convergence_diagnostics.json`, `source_data/cost_vs_steps.png`, and `source_data/rhat_convergence.png`. |
| Figure S5, database and PDB direct-contact benchmarks | `manuscript_figures(figures_sourcefiles_and_scripts)/Figure_S05/` |
| Figure S6, PDB structural evidence | `manuscript_figures(figures_sourcefiles_and_scripts)/Figure_S06/Figure_S06.png` and `source_data/cullin_*_database_comparison_pdb_structural_evidence.tsv` |
| Figure S7, AlphaFold 3 | `manuscript_figures(figures_sourcefiles_and_scripts)/Figure_S07/Figure_S07.png` and `source_data/af3_summary_metrics_with_probability_{wt,vif,mock}_{positive,negative}.csv` |
| Figures S8 and S9, score perturbations | `manuscript_figures(figures_sourcefiles_and_scripts)/Figure_S08/` and `Figure_S09/` |
| Figure S10, input scores only | `manuscript_figures(figures_sourcefiles_and_scripts)/Figure_S10/Figure_S10.png` and `source_data/roc_input_scores_only_summary.tsv` |
| Figure S11, mock communities | `manuscript_figures(figures_sourcefiles_and_scripts)/Figure_S11/Figure_S11.png` and `source_data/mock_communities.tsv` |
| Sampling precision and model precision | `post_sampling_analysis/base_models/summary_all_base_models.tsv` and `post_sampling_analysis/base_models/model_precision_0p6_centroid.tsv` |

Redraw the Figure 4 ROC panels from the deposited curve tables, without sampling:

```bash
cd "manuscript_figures(figures_sourcefiles_and_scripts)/Figure_04"
python scripts/plot_roc_curves_from_saved_tsv.py \
  --curves-dir source_data/roc_base_vs_ablations_curves_edgefreq \
  --summary-tsv source_data/roc_base_vs_ablations_summary_edgefreq.tsv \
  --out-dir .
```

The other figure scripts are in the `scripts/` folder of the matching figure. Database and PDB redraws still expect BioGRID and a PDB cache on local disk; see `database/README.md`.

## Reference databases

See [database/README.md](database/README.md). CORUM is included. BioGRID 5.0.253 and PDB structures are downloaded locally. The comparison TSVs in `manuscript_figures(figures_sourcefiles_and_scripts)/Figure_02/source_data/`, `Figure_S05/source_data/`, and `Figure_S06/source_data/` already contain the database labels used for the figures, so the enrichment and precision numbers can be checked without those downloads.

## Data citation

AP-MS measurements: Hüttenhain R, et al. Cell Host & Microbe 26, 555–570.e7 (2019). Please also follow the CORUM and BioGRID licenses when you reuse those files.

## License

Code in this repository is released under the MIT license. See [LICENSE](LICENSE). The AP-MS data remain subject to the terms of the original publication.
