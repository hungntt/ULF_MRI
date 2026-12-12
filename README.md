# Focal Signal Preservation in Ultra-Low-Field MRI Synthesis

Code for *A Controlled Perturbation Framework for Evaluating Focal Signal Preservation in
Ultra-Low-Field MRI Synthesis*.

Global metrics (SSIM, PSNR, segmentation Dice) cannot show whether a small focal abnormality
survives 64 mT → 3T synthesis. The framework inserts synthetic lesions of known size and signed
contrast into 3T images. Lesioned and lesion-free images then pass through the same learned
degradation operator `D` and enhancer `G`. **Signed retention** separates contrast attenuation from
polarity inversion, and a **retention map** predicts where lesions are erased.

![Framework](assets/fig1_overview.png)

## Findings

| | finding | figure / table |
|---|---|---|
| 1 | **Location outweighs the enhancer.** The site explains 60% of the variance in retention, and the enhancer explains 3.8%. | Fig. 2a |
| 2 | **Erasure is predictable, but not from uncertainty.** The retention map reaches AUROC 0.75–0.84 in every cohort. Intensity-error QA and ensemble s.d. score below chance. | Fig. 2b, Table 2 |
| 3 | **Cross-contrast synthesis inverts polarity.** Synthesised T1 takes lesion polarity from the T2 input. It inverts 83–92% of synthetic lesions and 82–97% of real MS lesions that are bright in both T1 and T2. | Fig. 3, Table 3 |
| 4 | **Global metrics select the wrong enhancers.** Selecting by SynthSeg Dice selects enhancers that erase 13–16 pp more synthetic lesions and 13–24 pp more real MS lesions. | Fig. 4, App. E (Fig. 5) |

Validation covers 12 enhancer configurations (36 models) and 69 held-out subjects from five public
cohorts. The framework's assumptions are checked against acquired 64 mT anatomy, an independent
operator (H2LO), 534 real MS lesions, 684 real stroke lesions, and the released SynthSR, SuperSynth
and GAMBAS models.

<p align="center">
<img src="assets/fig2_where.png" width="49%"> <img src="assets/fig4_select.png" width="49%">
</p>

## Layout

```
ulfkit/          data access, networks, metrics, training loop, volume preprocessing
exp/             experiments (one script per analysis) and the drivers run_*.sh
tests/           reproduction checks for the seed-averaging and selection scripts (App. J)
splits/          subject split of the development cohort (seed 0, age-stratified)
paper/figures/   scripts that write every table, plot and image tile of the paper from out_public/
assets/          rendered figures for this README
```

## Setup

```bash
pip install -r requirements.txt      # Python 3.10, PyTorch 2.6, one CUDA GPU (24 GB was used)
export FREESURFER_HOME=/path/to/freesurfer   # FreeSurfer 8.2: SynthStrip, SynthMorph, SynthSeg, SynthSR
```

Run every command from the repository root. The drivers use `$PYTHON` (default `python`).

## Data

All data are public. Place raw downloads under `datasets/raw/`.

| role | dataset | subjects | directory |
|---|---|---|---|
| development + internal test (64 mT unit 1 and 2, 3T) | [OpenNeuro ds006557](https://doi.org/10.18112/openneuro.ds006557.v1.0.2) | 15 / 3 / 5 | `ds006557/` |
| external, paired 64 mT + 3T | [Zenodo 20281403](https://doi.org/10.5281/zenodo.20281403) | 11 | `zenodo_v5/` |
| external, 3T only (UNC, Penn epilepsy, Hippocampal) | [MRI-PairedField](https://doi.org/10.5281/zenodo.22816860) | 10 / 23 / 20 | `mri_pairedfield/` |
| corpus pretraining | [IXI](https://brain-development.org/ixi-dataset/) Hammersmith | 185 | `ixi/` |
| real MS lesions | Muslim et al. 2022 | 60 | `ms_muslim/` |
| real stroke lesions (data-use agreement) | ATLAS R3.0 (Liew et al. 2022) | 1,453 sessions | `atlas/R3.0/` |
| released models | H2LO repo, SuperSynth weights, GAMBAS | – | `h2lo/repo`, `supersynth/`, `gambas/` |

## Reproducing the paper

```bash
# 1. preprocessing -> datasets/npy_public (SynthStrip, N4, 1 mm, [0,1] scaling, SynthMorph)
python -I exp/prep_external.py run && python -I exp/prep_external.py pack
python -I exp/prep_public.py split && python -I exp/prep_public.py run3t && python -I exp/prep_public.py ixi

# 2. models and main evaluation -> out_public/   (about one day on one RTX 4090)
bash exp/run_public.sh all        # D, 12 enhancers x seeds, routes A-C, retention map, zoo, polarity
bash exp/run_public_extra.sh      # D for the second 64 mT unit, retention factorisation

# 3. validity and robustness checks
bash exp/run_review.sh            # location vs enhancer, specificity, agreement, H2LO
bash exp/run_review_A3.sh         # robustness of the measurement choices
bash exp/run_review_B.sh          # D against acquired 64 mT anatomy
bash exp/run_review_C.sh          # real MS lesions
bash exp/run_atlas.sh             # real stroke lesions (after exp/prep_atlas.py)
bash exp/run_review_D.sh          # SynthSR, SuperSynth, GAMBAS
bash exp/run_offlesion.sh         # off-lesion structure
ULF_DATA=datasets/npy_public ULF_OUT=out_public python -I exp/d3coupling.py   # T1/T2 contrast sweep

# 3b. seed averaging, selection checks and baselines (App. J); same environment variables as above
python -I exp/coauthor_stats.py          # seed-averaged retention, cross-fitted selection, leave-family-out,
                                         # metric association, subject bootstrap (from the d3stage rows)
bash exp/run_coauthor_kscale.sh          # erasure under k-scaled D, all 36 models, both input arms (GPU)
python -I exp/coauthor_kscale.py         # its summary
bash exp/run_coauthor_inpaint.sh         # inpainting error propagated into the real-MS results (GPU)
python -I exp/coauthor_darkbright.py run # dark against bright lesions at the same sites (GPU)
python -I exp/coauthor_seg_train.py && python -I exp/coauthor_baseline.py   # handcrafted map baseline
python -I exp/trace_detect_denominator.py regen   # what one record of the map test set is (GPU)
python -I exp/audit_ties.py && python -I exp/registry_table.py && python -I exp/lesion_table.py
                                         # ties at the threshold, model sets, lesion instances

# 4. tables, plots and tiles of the paper
ULF_OUT=out_public python -I paper/figures/make_tabs_pub.py      # Tables 2-3, App. B-D
ULF_OUT=out_public python -I paper/figures/make_tabs_review.py   # App. F, G, I, K, L
ULF_OUT=out_public python -I paper/figures/make_tabs_coauthor.py # App. J
ULF_OUT=out_public python -I paper/figures/make_plots_pub.py     # Figs. 2-4 (data panels)
ULF_OUT=out_public ULF_DATA=datasets/npy_public python -I paper/figures/fig_tiles_pub.py           # Fig. 1 tiles
ULF_OUT=out_public ULF_DATA=datasets/npy_public python -I paper/figures/fig_polarity_tiles_pub.py  # Fig. 3a tiles
ULF_OUT=out_public ULF_DATA=datasets/npy_public python -I paper/figures/fig5_qual_pub.py           # Fig. 5 tiles
bash paper/figures/build_figs.sh                                 # TikZ -> paper/figures/pdf/
```

Enhancers are trained in `exp/baselines.py` (U-Net variants, pix2pix, LoHiResGAN), `exp/d1.py`
(`D` and corpus pretraining), `exp/d3.py` (Gaussian and quantile heads) and `exp/d3v2.py` (wavelet
diffusion).

Trained checkpoints will be released with the camera-ready version.

`tests/` holds reproduction checks for the App. J scripts (`python -m pytest tests` from the repository root, with
`ULF_DATA=datasets/npy_public ULF_OUT=out_public ULF_SCRATCH=datasets/scratch_public`). They compare each rerun with
the stored outputs, for example the k = 1 replay against the `d3stage` rows. LoHiResGAN's forward pass was not
deterministic on the GPU used (identical calls differed by up to 0.023), so it is compared on pooled values.

## Disclaimer

- **Research use only.** This code and any models it produces are not medical devices. They have
  not been cleared or approved by any regulatory body and must not be used for diagnosis,
  treatment or any other clinical decision.
- **Retention is not detectability.** Retention measures how much inserted contrast a synthesis
  pipeline preserves under a learned degradation. It does not measure whether a reader would see
  the lesion, and a high retention does not certify an enhancer as safe.
- **Synthetic and transplanted lesions.** Most lesions are synthetic Gaussians, and the real MS and
  stroke lesions are transplanted into healthy 3T scans. Neither set is confirmed pathology in
  64 mT acquisitions, and results may not transfer to other scanners, vendors or populations.
- **No data are redistributed.** Users must obtain every dataset from its source and follow its
  licence or data-use agreement (ATLAS R3.0 requires one).
- **Third-party models.** SynthSR, SynthSeg, SuperSynth, SynthStrip, SynthMorph, H2LO and GAMBAS
  belong to their authors and keep their own licences. This repository only calls them and does
  not redistribute their weights.
- **No warranty.** The software is provided as is, without warranty of any kind (see `LICENSE`).

## License

MIT (see `LICENSE`). The datasets and third-party models keep their own licences.
