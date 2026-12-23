# SGDM-Tangram

Official implementation of **SGDM-Tangram** by *Yongxiang Lian*, *Yueyang Cang*, *Pingge Hu*, and *Yuchen He*.

This public review release contains the CLIP fine-tuning scripts, the stage 1 training loop, and generation and evaluation notebooks for EEG-based cognitive image reconstruction. Stage 2 training, the project-specific modules below, preprocessing and trained weights are outside this release. The synthetic tests and paired image evaluation can run independently of those modules.

## Setup

From the repository root, with Conda and Git installed, run the following once.

```bash
bash setup.sh
conda activate tangram
python -m unittest discover -s tests -v
```

The setup script creates a Python 3.10 environment. The dependency ranges in `requirements.txt` describe the public scripts, not a frozen record of the paper environment. Pretrained networks require separate downloads. For the scripts and notebooks below, change into `Generation/` and make the external Python modules importable in that environment.

## Data and external components

[EEG-Kilogram on OSF](https://osf.io/7qm35/) provides annotations, stimuli, and raw and preprocessed EEG. Check the local layout and derived files before training.

| Step | Additional inputs |
| --- | --- |
| Both CLIP scripts | `eegdatasets_tang_clip2.EEGDataset`, `../myEEG/filter_anno.csv` with a `key` column and five consecutive rows per image, PNGs under `../myEEG/KILOGRAM/expdataset/whole/`, and EEG splits under `../myEEG/whiten/Preprocessed_data_250Hz/` |
| Tangram targets | `variables/controlsd_imgfeat_ind5.pt` keyed by `generated_imgs/anno2img_control/prompt_no/{key}_{slot}.png` |
| THINGS targets | `variables/things_imgfeat.pt`, `anno_whole` in both CSVs, and `variables/tangram_things_match_full.json` with one `tang2img` list per row of `../myEEG/full_forcontext.csv` |
| Stage 1 | `eegdatasets_leaveone_v3.EEGDataset`, a module containing the encoder and two losses, and EEG under `../myEEG/splitv3/whiten/Preprocessed_data_250Hz/` |
| Generation | `diffusion_prior_v2` with `DiffusionPriorUNet` and `Pipe`, `custom_pipeline_tang2.Generator4Embeds`, the CLIP dataset module, prior checkpoints, test EEG embeddings, and aligned stage 1 previews |

Feature archives should contain a list of strings in `files` and a matching tensor in `clipfeat`. The loaders use `weights_only=True`. Use trusted, tensor-based files. The stage 1 dataset must yield eight fields in order, with EEG first, the 21 graph codes seventh and the latent target eighth.

## Pipeline

### 1. Fine-tune CLIP

```bash
cd Generation
python CLIP_finetune_tangram.py --subject sub-01
python CLIP_finetune_things.py --subject sub-01
```

Use `--help` for input and output overrides. Both variants update the final three visual transformer blocks of ViT-H-14. The original zero-based annotation slots, 20/40 epoch schedules, and loss weights are retained. The cosine MSE coefficient is 500 for training and 10 for the combined evaluation loss. Use a separate `--output-dir` for each repeat to keep previous checkpoints.

**Interpreting the metrics.** The historical `test_*` columns pooled images from both EEG splits. They are now named `eeg_combined_*`. The fine-tuning pairs can include the same stimuli with other annotation slots. These scores do not measure performance on unseen images. Evaluation uses fixed sampling without random flips, includes short final batches in sample-weighted losses and computes recall only with ten candidates. Recall is blank if no batch qualifies. These changes can affect comparisons with historical logs.

### 2. Train stage 1

Replace `my_components` with your own importable module exposing `ATM_CogMulti()`, `symm_reg_loss(structure, targets)` and `structure_penalty(structure)`. The model receives EEG and subject IDs and returns predicted latents and structure. The conditioning ID defaults to 1 as in the released loop. Set `--subject-id` to match your encoder.

```bash
python Train_vae_cogcode.py --components my_components --subjects sub-01
```

Use `--no-insubject` for the leave-one-out split or `--no-previews` to skip SDXL VAE loading. CSV logs, checkpoints and evaluation previews are grouped under `outputs/contrast/<encoder>/<subject>/<run>/`. Preview directories retain zero-based epoch numbering. Checkpoints use completed epoch counts. Loss summaries weight samples equally.

### 3. Generate with trained stage 2 weights

Start JupyterLab in `Generation/` and open [CognitiveGen.ipynb](Generation/CognitiveGen.ipynb). Set the run ID, experiment, subject, checkpoint paths and control scales. Ensure that the test embeddings, previews and stimuli use exactly the same order. Each condition writes a `pairs.csv` alongside the images. The `dif` branch uses the diffusion prior, `eeg` uses EEG embeddings directly and `img` uses ground-truth image features as a reference.

### 4. Evaluate paired images

Open [Eval_Metrics.ipynb](Generation/Eval_Metrics.ipynb) and select the manifests. For existing results, create a CSV with columns `sub,experiment,control,emb,index,sample,original,reconstruction` and optionally `preview` for stage 1 mask IoU. Paths are relative to the notebook working directory or absolute. Each row describes one prediction. Use separate sample numbers for repeats.

The notebook computes grayscale SSIM and optional IoU with and without translation. Enable feature metrics for AlexNet, Inception and CLIP two-way identification. Each group needs at least two aligned pairs. SwAV distance requires a locally supplied pretrained SwAV ResNet-50. RGB inputs are scaled to [0, 1] before network normalization, which changes feature scores relative to the old byte-scale input. Results are written to `outputs/eval/` as per-image and per-subject CSVs.

## Acknowledgments

- THINGS-EEG dataset — Alessandro T. Gifford, Kshitij Dwivedi, Gemma Roig, and Radoslaw M. Cichy. *A large and rich EEG dataset for modeling human visual object recognition*.
- Base model — Dongyang Li, Chen Wei, Shiying Li, Jiachen Zou, Haoyang Qin, and Quanying Liu. *Visual Decoding and Reconstruction via EEG Embeddings with Guided Diffusion*.
