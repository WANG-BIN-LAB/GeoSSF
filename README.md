# GeoSSF

**Geometry-Aware Structure–Surface Fusion Framework for Protein Inverse Folding**

Xianchuan Chen and Bin Wang · Research manuscript

GeoSSF predicts the amino acid at each position in a protein from its native
structure and molecular surface. Averaging nearby surface features loses the link
between each feature and its location. GeoSSF retains SurfFold’s pooled features
and lets each residue attend to individual surface points using their positions
relative to its Cα atom.

On the CATH 4.2 test set, GeoSSF recovered **67.64 ± 0.09%** of native residues.
Frozen SurfFold recovered **61.97%** with the same inputs and decoder, a difference
of **5.67 percentage points**.

[Method](#method) · [Results](#results) · [Setup](#setup) · [Training](#training) · [Evaluation](#evaluation) · [Data guide](data/README_DATA.md)

## Method

![GeoSSF architecture showing frozen SurfFold modules, three surface neighborhoods and the gated point-level fusion head](docs/GeoSSF.png)

*Figure 1 from the manuscript. Panel A shows the prediction pathway, B shows
how points are grouped and C shows the trainable fusion head.*

1. **Initial fusion.** Frozen SurfFold encoders represent each residue and each
   surface point. Cross-attention combines the residue embedding with the mean
   embedding of its eight nearest surface points.
2. **Point-level fusion.** The residue queries unpooled point embeddings paired
   with their displacements from Cα. One equivariant pretrained transformer
   (EPT) layer combines scalar and vector features. Learned embeddings encode
   group membership in the tokens and in the attention bias.
3. **Gated update.** A channel-wise sigmoid gate controls the correction to the
   initial representation. The residual projection starts at zero, so initial
   predictions match frozen SurfFold. Residues without valid neighbors receive
   no correction. The frozen one-shot decoder predicts all positions in parallel.

| Group | Selection relative to Cα | Slots |
|---|---|---:|
| Near | Eight nearest points, with no distance cutoff | 8 |
| Mid | Distance ranks in [3, 5) Å | 8 |
| Far | Distance ranks in [5, 8) Å | 8 |

Near can overlap either distance range. The head masks unused slots and can
select a point more than once, so 24 slots can represent fewer than 24 distinct
points. The head has **363,777 trainable parameters** at width 128 with eight
attention heads (manuscript `2.5).

**Input scope.** Both models use backbone and native side-chain geometry plus
surfaces derived from native atoms. These inputs may reveal residue identity.
The reported recovery measures agreement with native sequences. The study did
not test whether predicted sequences fold into the target structures.

## Results

### CATH 4.2

Manuscript Table 3A compares each trained head with the same frozen SurfFold
checkpoint. Each cell gives **sequence recovery (%) ↑ / perplexity ↓**. Trained
heads use mean ± sample SD across seeds 6666, 2026 and 1. The frozen reference
was evaluated once.

| Model | All (1,120) | Short (94) | Single (103) |
|---|---:|---:|---:|
| Frozen SurfFold | 61.97 / 3.0019 | 54.86 / 3.2252 | 53.62 / 3.3299 |
| Pooled-feature8 | 65.04 ± 0.05 / 2.8360 ± 0.0020 | 58.93 ± 0.06 / 3.0212 ± 0.0056 | 57.88 ± 0.14 / 3.1171 ± 0.0053 |
| EPT-Local8 | 65.56 ± 0.07 / 2.8035 ± 0.0030 | 59.64 ± 0.27 / 2.9792 ± 0.0047 | 58.65 ± 0.12 / 3.0715 ± 0.0055 |
| Multi-range | 66.78 ± 0.05 / 2.7251 ± 0.0025 | 61.96 ± 0.11 / 2.8684 ± 0.0092 | 61.28 ± 0.25 / 2.9481 ± 0.0122 |
| **GeoSSF** | **67.64 ± 0.09 / 2.6768 ± 0.0020** | **63.05 ± 0.16 / 2.8138 ± 0.0094** | **62.45 ± 0.18 / 2.8883 ± 0.0060** |

At fixed Near coordinates, retaining individual point features improved recovery
by 0.52 percentage points over pooled features. With the same multi-range points
and masks, learning the group embeddings added 0.86 percentage points. The
manuscript also examines how attention varies with solvent accessibility and
where refinement corrects or introduces errors (Figures 3–4).

<details>
<summary>GeoSSF results by seed from the archived CATH reports</summary>

| Seed | All | Short | Single |
|---|---:|---:|---:|
| 6666 | 67.53 / 2.6787 | 63.14 / 2.8155 | 62.37 / 2.8878 |
| 2026 | 67.67 / 2.6769 | 62.87 / 2.8223 | 62.31 / 2.8945 |
| 1 | 67.71 / 2.6748 | 63.14 / 2.8037 | 62.65 / 2.8826 |

</details>

### TS50 and TS500

The manuscript evaluated the selected CATH checkpoints without further training
(Table 2). Coverage was partial. Of the evaluated entries, 27 in TS50 and 138 in
TS500 shared a PDB accession with the CATH training set.

| Test set | Evaluated / total | Recovery (%) ↑ | PPL ↓ |
|---|---:|---:|---:|
| TS50 | 48 / 50 | 67.74 ± 0.28 | 2.610 ± 0.008 |
| TS500 | 381 / 500 | 69.89 ± 0.06 | 2.529 ± 0.004 |

## Repository contents

This release covers GeoSSF head training and the CATH comparison with frozen
SurfFold. The TS benchmarks, alternative heads, statistical tests and
interpretability analyses are reported in the manuscript and use separate scripts.

| Path | Purpose |
|---|---|
| [ept_fusion.py](ept_fusion.py) | `MultiScaleSurfaceFusion` head and `GeometryFusionModel` wrapper |
| [train.py](train.py) · [eval_partitions.py](eval_partitions.py) | Training, checkpoint selection and CATH evaluation |
| [dataset/](dataset/) | Loader, split lists and shared evaluation subset logic |
| [pronet/](pronet/) · [dMasif/](dMasif/) · [configs/config.yml](configs/config.yml) | SurfFold components and configuration |
| [EPT/](EPT/) · [ept_compat.patch](ept_compat.patch) | Vendored EPT code with the compatibility patch already applied |

## Setup

The [Conda environment](environment.yaml) pins Linux builds with Python 3.8,
PyTorch 1.12.0 (CUDA 11.3), PyTorch Geometric 2.4.0, torch-scatter 2.1.0,
pykeops 1.4.1 and Biopython 1.79. The entry points require a CUDA GPU.
Run commands from the repository root.

```bash
conda env create -f environment.yaml
conda activate GeoSSF
```

- **Data.** The [data guide](data/README_DATA.md) describes the CATH 4.2
  caches and bundled ID lists. The split contains 18,024 training, 608
  validation and 1,120 test entries. Structures and caches are external.
- **Weights.** Supply a trusted SurfFold `best_val.pt` with a `model_state_dict`
  matching the all-atom ProNet configuration (one block, width 128, cutoff
  10 Å, dropout 0.5). Use the same baseline checkpoint throughout. Model
  weights are external. This version of PyTorch uses unrestricted `torch.load`.

## Training

```bash
python train.py \
  --checkpoint /path/to/surffold/best_val.pt \
  --data /path/to/CATH4.2 \
  --output-dir runs/GeoSSF_seed6666 \
  --device 0 --epochs 25 --seed 6666
```

This example runs one seed. The manuscript used Adam at a constant learning
rate of 0.0001 for 25 epochs with one protein per batch. Only the head learns.
For each seed, `train.py` saves the head with the lowest validation PPL in
`best_head.pt` alongside `args.json`. It writes `test_partitions.json` unless
`--skip-test` is set. Use distinct output directories for different seeds.

## Evaluation

```bash
python eval_partitions.py \
  --baseline /path/to/surffold/best_val.pt \
  --head runs/GeoSSF_seed6666/best_head.pt \
  --data /path/to/CATH4.2 \
  --device 0 --out runs/GeoSSF_seed6666/report.json
```

Both entry points default to the [predefined Short and Single lists](dataset/cath_test_subsets.json)
within the [full split](dataset/spilit.json). The lists come from matching
membership records in the frozen reference and all three GeoSSF evaluation
reports. The scripts check the full test ID set before scoring.

> **Legacy reports.** Supplying `--chain-set` explicitly selects the earlier
> sequence-length and chain-count filters. Those groups differ from the
> manuscript subsets. Omit the flag for the results protocol above.

The JSON keys are `baseline/{all,short,single}` for frozen SurfFold and
`model/{all,short,single}` for GeoSSF. Each entry reports the protein count
(`n`), sequence recovery (`token_acc`, percentage of all residues predicted
correctly) and perplexity (`ppl`, the exponential of the mean per-protein
cross-entropy). Each protein has equal weight in PPL. A single run reports
one seed. The manuscript aggregates scores across seeds.

To check subset membership and legacy behavior without PyTorch or a GPU, run
`python -m unittest discover -s tests` from the project root.

## Attribution

GeoSSF builds on SurfFold (Li et al., 2026), dMaSIF (Sverrisson et al., 2021)
and the EPT attention architecture (Jiao et al., 2026). The surface pipeline
uses PyKeOps through SurfFold.
