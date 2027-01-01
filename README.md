<div align="center">

<h2 style="border-bottom: 1px solid lightgray;">Lost in Generation: Benchmarking How Much of the Seen Image<br/>Survives EEG-to-Image Decoding</h2>

<p align="center">
  <a href='#citation'><img src='https://img.shields.io/badge/Paper-coming%20soon-B31B1B.svg'></a>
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
question is asked at every step: which image was shown? Flames mark trained models and snowflakes mark frozen models. The images
are drawn as icons here.</p>

A pretrained image generator draws a realistic picture from almost any input, so a convincing picture does not show that
the EEG was used. This benchmark identifies the shown image before and after a frozen generator, follows the same images
through every step, and repeats every score with the EEG of another image. On THINGS-EEG2, with 10 subjects, it compares
four EEG encoders and two image embedding spaces in 240 training runs, and it scores 50,000 pictures.

- From the true image vectors, the pictures identify **99.75%** of the 200 images, so the generator itself can keep an image
  identifiable.
- The EEG vectors of the best encoder, TSConv, identify **28.50%** (chance is 0.5%). The pictures drawn directly from them
  identify only **6.45%**. A diffusion prior or an average of similar training images raises this to about **12%**.
- With the EEG of another image, the pictures identify the image that the EEG came from. CLIP similarity to the shown image
  still keeps 73% to 81% of its value, and FID does not change significantly.


<h2 style="border-bottom: 1px solid lightgray; margin-bottom: 5px;">Method</h2>

An encoder turns the EEG of image $i$ into a unit-length vector $\mathbf{z}_i$. A strategy turns $\mathbf{z}_i$ into the
vector $\mathbf{c}_i$ that drives a frozen generator with IP-Adapter, and the drawn picture is encoded again as
$\mathbf{u}_i$. With the vectors $\mathbf{v}_j$ of the $N=200$ test images, the Top-1 accuracy is

$$A(\mathbf{q})=\frac{1}{N}\sum_{i=1}^{N}\mathbf{1}\Big[\mathbf{q}_i^{\top}\mathbf{v}_i\ge\max_{j}\mathbf{q}_i^{\top}\mathbf{v}_j\Big],$$

and the share of the accuracy above chance that remains between two steps $\mathbf{a}$ and $\mathbf{b}$ is

$$R_{\mathbf{a}\rightarrow\mathbf{b}}=\frac{A(\mathbf{b})-1/N}{A(\mathbf{a})-1/N}.$$

$K$ is the share of the images identified from $\mathbf{z}$ that are still identified from $\mathbf{u}$.

| Part | Choices |
|---|---|
| Encoders | **MLP-Cos** (cosine loss, 8.9 M parameters), **MLP-NCE** (contrastive loss, 8.9 M), **XAttn-NCE** (contrastive loss, 22.0 M), **TSConv** (contrastive loss, 1.6 M) |
| Embedding spaces | CLIP ViT-H/14 (LAION-2B) and DINOv2 ViT-L/14 |
| Driving strategies | **Direct** (the EEG vector), **Diffusion prior** (a small network that predicts the image vector), **Retrieval** (weighted average of the five closest training images) |
| Inputs | correct EEG, wrong EEG (the EEG of another test image), true image vector, text prompt only |
| Generators | Stable Diffusion 1.5 (25 steps) and SDXL-Turbo (4 steps), both frozen, with IP-Adapter |
| Splits | 1,454 training, 200 validation and 200 test concepts, with no concept in two parts |

Notebooks 4 and 5 use the short names `V1`, `V2` and `V3` for MLP-Cos, MLP-NCE and XAttn-NCE.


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

Stable Diffusion 1.5 driven by TSConv in the CLIP space, with the seed that had the lowest validation loss for each subject.

| Strategy | Input | Vector Top-1 (%) | Picture Top-1 (%) | CLIP cosine | DINOv2 cosine | FID ↓ |
|---|---|:---:|:---:|:---:|:---:|:---:|
| No EEG | true image vector | 100.00 | 99.75 ± 0.26 | 0.785 | 0.611 | 113.73 |
| | text prompt only | | 0.40 ± 0.32 | 0.283 | 0.009 | 263.89 |
| Direct | correct EEG | **28.50 ± 7.18** | 6.45 ± 1.57 | 0.304 | 0.036 | 237.75 |
| | wrong EEG | 0.30 ± 0.26 | 0.85 ± 0.71 | 0.245 | 0.006 | 235.98 |
| Diffusion prior | correct EEG | 13.30 ± 3.20 | **12.15 ± 3.69** | 0.386 | 0.070 | 170.51 |
| | wrong EEG | 0.35 ± 0.63 | 0.55 ± 0.55 | 0.283 | 0.011 | 169.43 |
| Retrieval | correct EEG | 13.80 ± 2.43 | 12.00 ± 2.78 | **0.413** | **0.071** | **169.02** |
| | wrong EEG | 0.15 ± 0.24 | 0.60 ± 0.39 | 0.302 | 0.011 | 169.52 |

| Strategy | EEG vector to picture | Driving vector to picture | Same images, *K* |
|---|:---:|:---:|:---:|
| Direct | 21% | 21% | 12% |
| Diffusion prior | 42% | 91% | 23% |
| Retrieval | 41% | 86% | 25% |

The training photograph closest to the EEG vector, without any drawing, already identifies 10.60% of the images.

<p align="center">
  <img src="assets/results.png" width="92%" alt="Identification through the pipeline, and pictures from the correct and the wrong EEG">
</p>

<p align="center"><b>Identification through the pipeline.</b> (a) EEG vector, driving vector and picture. Thin lines are
subjects. (b) Pictures from the correct and the wrong EEG. Bars are means with 95% confidence intervals, and dashed lines
are chance.</p>

#### Other noise, generators and encoders

Picture Top-1 accuracy (%).

| Setting | Direct | Diffusion prior | Retrieval |
|---|:---:|:---:|:---:|
| Main setting | 6.45 ± 1.57 | 12.15 ± 3.69 | 12.00 ± 2.78 |
| Second noise sample | 7.25 ± 1.38 | | 11.90 ± 2.93 |
| Third noise sample | 7.45 ± 2.14 | | 12.35 ± 2.52 |
| SDXL-Turbo | 7.60 ± 2.57 | 12.40 ± 2.83 | 11.95 ± 2.63 |
| MLP-NCE encoder | 6.95 ± 2.62 | | 8.45 ± 2.54 |

#### All 25 settings

Picture Top-1 accuracy (%) in the CLIP space. The noise sample is the seed in the names of the settings.

| Generator | Encoder | Strategy | Noise | No EEG | Correct EEG | Wrong EEG |
|---|---|---|:---:|:---:|:---:|:---:|
| Stable Diffusion 1.5 |  | True image vector | 42 | 99.75 ± 0.26 |  |  |
| Stable Diffusion 1.5 |  | True image vector, unit length | 42 | 81.40 ± 1.81 |  |  |
| Stable Diffusion 1.5 |  | Text prompt only | 42 | 0.40 ± 0.32 |  |  |
| Stable Diffusion 1.5 | TSConv | Direct | 42 |  | 6.45 ± 1.57 | 0.85 ± 0.71 |
| Stable Diffusion 1.5 | TSConv | Diffusion prior | 42 |  | 12.15 ± 3.69 | 0.55 ± 0.55 |
| Stable Diffusion 1.5 | TSConv | Retrieval | 42 |  | 12.00 ± 2.78 | 0.60 ± 0.39 |
| Stable Diffusion 1.5 | TSConv | Direct | 7 |  | 7.25 ± 1.38 |  |
| Stable Diffusion 1.5 | TSConv | Retrieval | 7 |  | 11.90 ± 2.93 |  |
| Stable Diffusion 1.5 | TSConv | Direct | 123 |  | 7.45 ± 2.14 |  |
| Stable Diffusion 1.5 | TSConv | Retrieval | 123 |  | 12.35 ± 2.52 |  |
| Stable Diffusion 1.5 | MLP-NCE | Direct | 42 |  | 6.95 ± 2.62 | 0.80 ± 0.59 |
| Stable Diffusion 1.5 | MLP-NCE | Retrieval | 42 |  | 8.45 ± 2.54 | 0.70 ± 0.59 |
| SDXL-Turbo |  | True image vector | 42 | 99.90 ± 0.21 |  |  |
| SDXL-Turbo |  | Text prompt only | 42 | 0.50 ± 0.00 |  |  |
| SDXL-Turbo | TSConv | Direct | 42 |  | 7.60 ± 2.57 | 0.40 ± 0.52 |
| SDXL-Turbo | TSConv | Diffusion prior | 42 |  | 12.40 ± 2.83 | 0.55 ± 0.44 |
| SDXL-Turbo | TSConv | Retrieval | 42 |  | 11.95 ± 2.63 | 0.40 ± 0.21 |

The generator receives a vector with the mean length of the raw CLIP vectors, 22.2. The setting with unit length shows what
happens without this scaling.


<h2 style="border-bottom: 1px solid lightgray; margin-bottom: 5px;">Quick reproduction</h2>

```bash
git clone https://github.com/tanvir-ovi/Lost-in-Generation.git
cd Lost-in-Generation
pip install -r requirements.txt

python analysis/paper_numbers.py   # every number and test of the paper
python analysis/plot_results.py    # the result figure
```

Both scripts read only the tables in `results/`. They need no GPU, no dataset and no weights.

Two more checks start from the released vectors:

```bash
python scripts/check_vectors.py        # Top-1 of all 240 encoders, downloads about 0.35 GB
python scripts/nearest_photograph.py   # baseline without a generator, downloads about 0.16 GB
```

In `results/pictures.csv.gz`, every row is one picture. A rank of 0 means that the image was identified, and columns that
end in `_source` ask for the image that the EEG came from.


<h2 style="border-bottom: 1px solid lightgray; margin-bottom: 5px;">Trained weights</h2>

The weights and vectors are on [Hugging Face](https://huggingface.co/Tanvir0vi/Lost-in-Generation) (343 files, 12.0 GB).

| Folder | Content |
|---|---|
| `encoders/<space>/<encoder>/` | 240 encoders, one file for each subject and seed |
| `scalers/` | mean and standard deviation of the training EEG of each subject |
| `priors/` | the diffusion prior of each subject |
| `test_vectors/` | EEG vectors of the 200 test images for all 240 encoders |
| `image_vectors/` | CLIP and DINOv2 vectors of the training and test images |
| `driving_vectors/`, `picture_vectors/` | vectors that entered the generator and vectors of the 50,000 pictures, one file for each setting in `results/runs.csv` |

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

The vectors of the pictures can be scored without a graphics processor:

```python
from pretrained import load_prior, picture_vectors, prior_vectors

pictures = picture_vectors("SD1.5_TSConv_retrieval_correct_noise42", space="DINOv2")
print(identification(pictures["sub-08"], image_vectors("DINOv2")["test"]))

image_like = prior_vectors(load_prior(subject=8), vectors)   # multiply by pretrained.LENGTH to drive IP-Adapter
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

The notebooks were written for Google Colab. All experiments ran on NVIDIA T4 (16 GB) and L4 (24 GB) GPUs.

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
| `07_draw_pictures` | trains the diffusion priors, draws the 50,000 pictures with both generators and scores them | ✓ |

Finished runs are skipped when a notebook is started again. Notebooks 6 and 7 release the Colab runtime at the end. Set
`SHUTDOWN_WHEN_FINISHED = False` to keep it.


<h2 style="border-bottom: 1px solid lightgray; margin-bottom: 5px;">Repository structure</h2>

```
Lost-in-Generation/
├── analysis/
│   ├── paper_numbers.py        # tables, confidence intervals and tests of the paper
│   └── plot_results.py         # result figure
├── assets/                     # figures of this page
├── notebooks/                  # 01 to 07, from the raw archives to the pictures
├── results/
│   ├── encoders.csv            # 240 training runs
│   ├── runs.csv                # 25 settings, 10 subjects
│   ├── pictures.csv.gz         # 50,000 pictures
│   └── nearest_photograph.csv  # baseline without a generator
├── scripts/
│   ├── check_vectors.py        # Top-1 of all encoders from the released vectors
│   ├── download_weights.py     # weights and vectors from Hugging Face
│   └── nearest_photograph.py   # baseline without a generator
├── splits/                     # partition of the training concepts
└── src/                        # data loading, encoders, scores and pretrained weights
```


## Acknowledgement

This work uses [THINGS-EEG2](https://osf.io/3jk45/), [OpenCLIP](https://github.com/mlfoundations/open_clip),
[DINOv2](https://github.com/facebookresearch/dinov2), [Diffusers](https://github.com/huggingface/diffusers),
[Stable Diffusion 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5),
[SDXL-Turbo](https://huggingface.co/stabilityai/sdxl-turbo) and [IP-Adapter](https://huggingface.co/h94/IP-Adapter). The layer sizes of TSConv follow
[NICE](https://github.com/eeyhsong/NICE-EEG). We thank their authors.


## Citation

```bibtex
@misc{ovi2026lostingeneration,
  title  = {Lost in Generation: Benchmarking How Much of the Seen Image Survives EEG-to-Image Decoding},
  author = {Ovi, Tanvir Hossain and Simsek, Murat and Uddin, Mohammad Shahab and Chowdhury, A M Mahmud},
  year   = {2026},
  note   = {Unpublished manuscript},
  url    = {https://github.com/tanvir-ovi/Lost-in-Generation}
}
```


## Licence

The code and the trained weights are released under the [MIT licence](LICENSE). The datasets and the pretrained models keep
their own licences.
