<div align="center">

<h2 style="border-bottom: 1px solid lightgray;">Lost in Generation: Benchmarking How Much of the Seen Image<br/>Survives EEG-to-Image Decoding</h2>

<p align="center">
  <a href='#citation'><img src='https://img.shields.io/badge/Paper-under%20review-B31B1B.svg'></a>
  <a href='https://huggingface.co/Tanvir0vi/Lost-in-Generation'><img src='https://img.shields.io/badge/Weights-%F0%9F%A4%97%20Hugging%20Face-blue'></a>
  <a href='LICENSE'><img src='https://img.shields.io/badge/License-MIT-green.svg'></a>
  <img src='https://img.shields.io/badge/Python-3-3776AB.svg'>
  <img src='https://img.shields.io/badge/Colab-T4%20%7C%20L4-F9AB00.svg'>
</p>

</div>

<p align="center">
  <img src="assets/framework.png" width="100%" alt="Overview of the benchmark">
</p>

<p align="center"><b>Overview.</b> The same 200 unseen images are followed from the EEG vector to the drawn picture. The
question is asked twice: which image was shown? Flames mark trained models and snowflakes mark frozen models. The images
are drawn as icons here.</p>

A pretrained image generator draws a realistic picture from almost any input, so a convincing picture does not show that
the EEG was used. This benchmark identifies the shown image on both sides of a frozen generator and repeats every score
with the EEG of another image. On THINGS-EEG2, with 10 subjects, it compares four EEG encoders and two image embedding
spaces in 240 training runs, and three ways to drive the generator in 18,000 pictures.

- The best encoder, TSConv, identifies **28.10%** of the 200 images from the EEG vector (chance is 0.5%).
- Only **26%** of the identification survives the generator when the EEG vector is used directly, and **69%** survives
  after retrieval of similar training images.
- With the EEG of another image, identification falls to chance. CLIP similarity still keeps 76% to 82% of its value, and
  FID does not change significantly.


<h2 style="border-bottom: 1px solid lightgray; margin-bottom: 5px;">Method</h2>

An encoder turns the EEG of image $i$ into a unit-length vector $\mathbf{z}_i$. A strategy turns $\mathbf{z}_i$ into the
vector $\mathbf{c}_i$ that drives Stable Diffusion 1.5 with IP-Adapter, and the drawn picture is encoded again as
$\mathbf{u}_i$. With the vectors $\mathbf{v}_j$ of the $N=200$ test images, the Top-1 accuracy is

$$A(\mathbf{q})=\frac{1}{N}\sum_{i=1}^{N}\mathbf{1}\Big[\mathbf{q}_i^{\top}\mathbf{v}_i\ge\max_{j}\mathbf{q}_i^{\top}\mathbf{v}_j\Big],$$

and the share of the identification that survives the generator is

$$R=\frac{A(\mathbf{u})-1/N}{A(\mathbf{c})-1/N}.$$

| Part | Choices |
|---|---|
| Encoders | **MLP-Cos** (cosine loss, 8.9 M parameters), **MLP-NCE** (contrastive loss, 8.9 M), **XAttn-NCE** (contrastive loss, 22.0 M), **TSConv** (contrastive loss, 1.6 M) |
| Embedding spaces | CLIP ViT-H/14 (LAION-2B) and DINOv2 ViT-L/14 |
| Driving strategies | **Direct** (the EEG vector), **Diffusion prior** (a small network that predicts the image vector), **Retrieval** (weighted average of the five closest training images) |
| Inputs | paired EEG, shuffled EEG, random vectors |
| Splits | 1,454 training, 200 validation and 200 test concepts, with no concept in two parts |

The notebooks and the saved files use short names. `V1`, `V2` and `V3` are MLP-Cos, MLP-NCE and XAttn-NCE. `C1`, `C2` and
`C3` are Direct, Diffusion prior and Retrieval.


<h2 style="border-bottom: 1px solid lightgray; margin-bottom: 5px;">Results</h2>

#### Identification from the EEG vector

Top-1 and Top-5 accuracy among 200 test images, mean ± standard deviation over 10 subjects, three seeds each.

| Encoder | CLIP Top-1 (%) | CLIP Top-5 (%) | DINOv2 Top-1 (%) | DINOv2 Top-5 (%) |
|---|:---:|:---:|:---:|:---:|
| MLP-Cos | 4.50 ± 1.51 | 15.93 ± 3.87 | 5.92 ± 1.60 | 16.85 ± 2.95 |
| XAttn-NCE | 8.90 ± 4.05 | 27.63 ± 9.19 | 2.57 ± 1.23 | 10.12 ± 4.96 |
| MLP-NCE | 19.33 ± 5.02 | 48.35 ± 7.05 | 8.98 ± 2.10 | 29.32 ± 5.15 |
| **TSConv** | **28.10 ± 6.57** | **61.82 ± 8.49** | **13.40 ± 3.38** | **36.05 ± 5.55** |

#### Before and after the generator

The generator was driven by MLP-NCE in the CLIP space, with the seed that had the lowest validation loss for each subject.

| Strategy | Input | Vector Top-1 (%) | Picture Top-1 (%) | CLIP cosine | DINOv2 cosine | FID ↓ |
|---|---|:---:|:---:|:---:|:---:|:---:|
| Direct | paired EEG | **19.05 ± 5.65** | 5.40 ± 2.04 | 0.293 | 0.027 | 234.29 |
| | shuffled EEG | | 0.50 ± 0.33 | 0.240 | 0.005 | 236.26 |
| | random vector | | 0.40 ± 0.52 | 0.229 | 0.007 | 252.79 |
| Diffusion prior | paired EEG | 1.55 ± 0.93 | 0.35 ± 0.34 | 0.269 | 0.009 | 247.30 |
| | shuffled EEG | | 0.35 ± 0.34 | 0.265 | 0.008 | 248.43 |
| | random vector | | 0.55 ± 0.60 | 0.261 | 0.007 | 249.51 |
| Retrieval | paired EEG | 10.25 ± 3.43 | **7.25 ± 2.40** | **0.384** | **0.057** | 172.09 |
| | shuffled EEG | | 0.35 ± 0.34 | 0.290 | 0.010 | **171.94** |
| | random vector | | 0.80 ± 0.75 | 0.259 | 0.012 | 187.12 |

A corrected diffusion prior with 1,000 steps identified 13.00% of the images. It was tested only before the generator.

<p align="center">
  <img src="assets/results.png" width="92%" alt="Identification before and after the generator, and scores with shuffled EEG">
</p>

<p align="center"><b>What survives the generator.</b> (a) Top-1 accuracy of the vector and of the drawn picture. Thin lines
are subjects, and the dashed line is chance. (b) Score with shuffled EEG as a percentage of the score with paired EEG. A
value near 100 means that the score does not notice the wrong EEG.</p>


<h2 style="border-bottom: 1px solid lightgray; margin-bottom: 5px;">Quick reproduction</h2>

```bash
git clone https://github.com/tanvir-ovi/Lost-in-Generation.git
cd Lost-in-Generation
pip install -r requirements.txt

python analysis/paper_numbers.py   # every number and test of the paper
python analysis/plot_results.py    # the result figure
```

Both scripts read only the tables in `results/`. They need no GPU, no dataset and no weights.

The Top-1 accuracy of all 240 encoders can be recomputed from the released EEG vectors:

```bash
python scripts/check_vectors.py    # downloads about 0.35 GB
```


<h2 style="border-bottom: 1px solid lightgray; margin-bottom: 5px;">Trained weights</h2>

The weights and vectors are on [Hugging Face](https://huggingface.co/Tanvir0vi/Lost-in-Generation) (307 files, 12.7 GB).

| Folder | Content |
|---|---|
| `encoders/<space>/<encoder>/` | 240 encoders, one file for each subject and seed |
| `scalers/` | mean and standard deviation of the training EEG of each subject |
| `priors/` | the diffusion prior of the paper and the corrected prior |
| `test_vectors/` | EEG vectors of the 200 test images for all 240 encoders |
| `image_vectors/` | CLIP and DINOv2 vectors of the training and test images |
| `driving_vectors/`, `picture_vectors/` | vectors that entered the generator, and vectors of the 18,000 pictures it drew |

```bash
python scripts/download_weights.py --encoder TSConv   # 0.4 GB
```

```python
import sys
sys.path.insert(0, "src")
from pretrained import identification, image_vectors, load_encoder, scale

model = load_encoder(space="CLIP", encoder="TSConv", subject=8, seed=42)
vectors = model(scale(eeg, subject=8))          # eeg: [200, 63, 250], averaged over the 80 repetitions
print(identification(vectors, image_vectors("CLIP")["test"]))
```


<h2 style="border-bottom: 1px solid lightgray; margin-bottom: 5px;">Data availability</h2>

This repository does not redistribute the EEG recordings or the photographs.

- THINGS-EEG2 is described in [Gifford et al. (2022)](https://doi.org/10.1016/j.neuroimage.2022.119754), and the raw and
  preprocessed recordings are on [OSF](https://osf.io/3jk45/).
- The notebooks read the version with 63 channels and 250 Hz that was released with ATM
  ([Li et al., 2024](https://arxiv.org/abs/2403.07721)) in the Hugging Face dataset
  [LidongYang/EEG_Image_decode](https://huggingface.co/datasets/LidongYang/EEG_Image_decode).
- The photographs belong to the [THINGS](https://osf.io/jum2f/) database. Please follow its terms of use.

`splits/` contains the partition of the 1,654 training concepts.


<h2 style="border-bottom: 1px solid lightgray; margin-bottom: 5px;">Training from scratch</h2>

The notebooks were written for Google Colab. The encoders and the pictures ran on NVIDIA T4 (16 GB) and L4 (24 GB) GPUs.

1. Clone this repository to `MyDrive/Lost-in-Generation`.
2. Put the data in place. `Visual_decoding_datasets.zip` holds the preprocessed EEG as
   `Visual_decoding_datasets/Preprocessed_data_250Hz/sub-XX/preprocessed_eeg_{training,test}.npy`:

```
MyDrive/Lost-in-Generation/01_raw_data_reference/
├── Visual_decoding_datasets.zip
└── Image_Dataset/
    ├── training_images.zip
    └── test_images.zip
```

3. Run the notebooks in order.

| Notebook | Content | GPU |
|---|---|:---:|
| `01_inspect_dataset` | checks the archives and builds the index of EEG and images | |
| `02_image_embeddings` | CLIP and DINOv2 vectors of all images | ✓ |
| `03_splits` | training and validation concepts | |
| `04_train_encoders_clip` | MLP-Cos, MLP-NCE and XAttn-NCE in the CLIP space, one run for each `MODEL_VARIANT` | ✓ |
| `05_train_encoders_dinov2` | the same three encoders in the DINOv2 space | ✓ |
| `06_train_tsconv` | TSConv in both spaces | ✓ |
| `07_check_generator` | checks that the generator follows a CLIP vector | ✓ |
| `08_draw_pictures` | trains the diffusion prior, draws the 18,000 pictures and scores them | ✓ |
| `09_corrected_prior` | trains the corrected prior and scores its vectors | ✓ |

Finished runs are skipped when a notebook is started again. Notebooks 6 and 9 release the Colab runtime at the end. Set
`SHUTDOWN_WHEN_FINISHED = False` to keep it.


<h2 style="border-bottom: 1px solid lightgray; margin-bottom: 5px;">Repository structure</h2>

```
Lost-in-Generation/
├── analysis/
│   ├── paper_numbers.py        # tables, confidence intervals and tests of the paper
│   └── plot_results.py         # result figure
├── assets/                     # figures of this page
├── notebooks/                  # 01 to 09, from the raw archives to the pictures
├── results/
│   ├── encoders.csv            # 240 training runs
│   ├── vectors.csv             # vectors before the generator, 10 subjects
│   └── pictures.csv            # pictures, 3 strategies, 3 inputs, 10 subjects
├── scripts/
│   ├── check_vectors.py        # Top-1 of all encoders from the released vectors
│   └── download_weights.py     # weights and vectors from Hugging Face
├── splits/                     # partition of the training concepts
└── src/                        # data loading, encoders, scores and pretrained weights
```


## Acknowledgement

This work uses [THINGS-EEG2](https://osf.io/3jk45/), [OpenCLIP](https://github.com/mlfoundations/open_clip),
[DINOv2](https://github.com/facebookresearch/dinov2), [Diffusers](https://github.com/huggingface/diffusers),
[Stable Diffusion 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) and
[IP-Adapter](https://huggingface.co/h94/IP-Adapter). The layer sizes of TSConv follow
[NICE](https://github.com/eeyhsong/NICE-EEG). We thank their authors.


## Citation

```bibtex
@misc{ovi2026lostingeneration,
  title  = {Lost in Generation: Benchmarking How Much of the Seen Image Survives EEG-to-Image Decoding},
  author = {Ovi, Tanvir Hossain and Simsek, Murat and Chowdhury, A M Mahmud},
  year   = {2026},
  note   = {Under review},
  url    = {https://github.com/tanvir-ovi/Lost-in-Generation}
}
```


## Licence

The code and the trained weights are released under the [MIT licence](LICENSE). The datasets and the pretrained models keep
their own licences.
