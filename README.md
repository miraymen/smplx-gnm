# SMPLX-GNM

**SMPL-X's body and hands with GNM Head's face, teeth, gums, tongue and eyes, as one differentiable PyTorch model.**

[![SMPLX-GNM](docs/media/smplx_gnm_explainer.gif)](docs/media/smplx_gnm_explainer.mp4)

|                                   | SMPL-X | GNM Head | SMPLX-GNM |
|-----------------------------------|:------:|:--------:|:---------:|
| Body and hands                    | ✓      |          | ✓         |
| SMPL-X skeleton (AMASS, engines)  | ✓      |          | ✓         |
| Detailed face (17.8k-vertex head) |        | ✓        | ✓         |
| Teeth and gums                    |        | ✓        | ✓         |
| Tongue                            |        | ✓        | ✓         |
| Eyeballs with irises              | basic  | ✓        | ✓         |
| Eyelids following the gaze        |        | ✓        | ✓         |

- **One skeleton.** Any SMPL-X pose drives the model (AMASS, a tracker, an engine rig); the head, teeth, tongue and eyes follow.
- **All of GNM.** Its 253 identity and 383 expression parameters, including 32 for the tongue; SMPL-X's `jaw_pose` opens GNM's mouth.
- **A seamless join.** GNM's head is fitted to SMPL-X's (0.43 mm on the face) and stitched onto one of SMPL-X's own neck rings;
  above it GNM's skin bends onto SMPL-X's posed surface, so the join creases no more than SMPL-X's own neck in any pose or shape.
- **Fast and differentiable.** A batch of 64 bodies with faces in about 3 ms (about 11 ms with the backward pass) on one H200; every
  parameter has gradients, for fitting to images and video.

This repository contains **code only**: the model is built on your machine from your own SMPL-X, FLAME and GNM downloads.

## Installation

```bash
pip install git+https://github.com/miraymen/smplx-gnm.git
# or, to work on the code
git clone https://github.com/miraymen/smplx-gnm.git && cd smplx-gnm && pip install -e .
```

Requires Python 3.9+, PyTorch, NumPy and SciPy; the build runs on a CUDA GPU.

## Model files

Download the source files (each under its own licence) and put them in this layout:

```
data/
├── smplx/
│   ├── SMPLX_NEUTRAL.npz                  # SMPL-X v1.1, https://smpl-x.is.tue.mpg.de (register, accept the licence)
│   ├── SMPLX_FEMALE.npz
│   ├── SMPLX_MALE.npz
│   └── SMPL-X__FLAME_vertex_ids.npy       # same site: the SMPL-X / FLAME vertex correspondence
├── flame/
│   └── FLAME_masks.pkl                    # https://flame.is.tue.mpg.de (FLAME's region masks)
└── gnm/
    ├── gnm_head.npz                       # GNM Head V3 (Apache 2.0), from Hugging Face: see below
    └── head_sparse_68.txt                 # GNM's repository: gnm/shape/data/landmarks/head_sparse_68.txt
```

The two GNM files:

```bash
mkdir -p data/gnm
curl -L -o data/gnm/gnm_head.npz https://huggingface.co/google/gnm-v3/resolve/main/v3_0/gnm_head.npz
curl -L -o data/gnm/head_sparse_68.txt https://raw.githubusercontent.com/google/GNM/main/gnm/shape/data/landmarks/head_sparse_68.txt
```

(or, with GNM installed, `gnm_numpy.GNM.from_remote(version=gnm_numpy.GNMMajorVersion.V3, variant=gnm_numpy.GNMVariant.HEAD)` from
`gnm.shape`, which caches the same file in `~/.cache/gnm/models/v3_0/`).

Then build the merged models:

```bash
python -m smplx_gnm.build.build_model --data data --gender all
```

This writes `models/{neutral,female,male}/smplx_gnm.npz` (about 280 MB each, about 20 s each on a GPU) and a `report.json` per
model with the seam, the alignment error per face region, the stitch checks and the jaw map's error. Use `--gender neutral` for one
model, or give every file explicitly (`--smplx --flame-ids --flame-masks --gnm-npz --gnm-landmarks --out`). The built models are
derived from SMPL-X: use them under SMPL-X's licence and do not redistribute them.

## Quick start

```python
import torch
from smplx_gnm import SMPLXGNM

model = SMPLXGNM('models/neutral').cuda()

expression = torch.zeros(1, 383, device='cuda')
expression[0, 351] = 3.0                                   # GNM's tongue out
out = model(
    body_pose=torch.zeros(1, 63, device='cuda'),           # SMPL-X body pose (axis-angle)
    jaw_pose=torch.tensor([[0.3, 0.0, 0.0]], device='cuda'),  # SMPL-X's jaw opens GNM's mouth
    leye_pose=torch.tensor([[0.0, 0.3, 0.0]], device='cuda'),
    reye_pose=torch.tensor([[0.0, 0.3, 0.0]], device='cuda'),
    gnm_expression=expression,
)
out.vertices    # (1, 21210, 3)
out.joints      # (1, 55, 3)   SMPL-X's joints
out.landmarks   # (1, 68, 3)   GNM's iBUG face landmarks
model.faces     # (F, 3); model.render_faces leaves out the transparent corneas
```

## Fitting to an image

Every output is differentiable with respect to every parameter, so the model drops into any optimisation. A minimal fit to an
image's 68 face landmarks (iBUG order, e.g. from a face-alignment detector) with a pinhole camera:

```python
import torch
from smplx_gnm import SMPLXGNM

model = SMPLXGNM('models/neutral').cuda()

def project(x, f=955.0, c=256.0):        # a pinhole camera at the origin looking down -z (512 x 512 pixels, 30 degrees)
    return torch.stack([c + f * x[..., 0] / -x[..., 2], c - f * x[..., 1] / -x[..., 2]], -1)

# target: (1, 68, 2) landmarks in pixels
sizes = dict(body_pose=63, jaw_pose=3, gnm_expression=383, gnm_identity=253, betas=10)
params = {k: torch.zeros(1, n, device='cuda', requires_grad=True) for k, n in sizes.items()}
with torch.no_grad():
    head = model().joints[:, 15]                                  # the template's head joint
params['transl'] = (torch.tensor([[0.0, 0.0, -0.75]], device='cuda') - head).requires_grad_()   # head 0.75 m in front
opt = torch.optim.Adam(params.values(), lr=1e-2)
for step in range(300):
    out = model(**params)
    loss = ((project(out.landmarks) - target) ** 2).sum(-1).mean() / 512 ** 2 \
         + 1e-3 * (params['gnm_identity'] ** 2).sum() + 5e-4 * (params['gnm_expression'] ** 2).sum()
    opt.zero_grad(); loss.backward(); opt.step()
```

For the teeth, the tongue and the eyes, add a loss on a rendering of `out.vertices` with any differentiable rasteriser
(nvdiffrast, PyTorch3D), using `model.render_faces` and the per-vertex labels `model.vertex_part` (skin, eyes, teeth, gums,
tongue) and `model.vertex_eye_layer` (sclera, iris, pupil) against the image's segmentation. Fitted that way to a photo, with
its 68 landmarks from a face-alignment detector and its tongue, teeth and lips from a body-part segmenter (Sapiens2):

[![Fitting to a photo, step by step](docs/media/12_fit_to_photo.gif)](docs/media/12_fit_to_photo.mp4)

*The fit, step by step (500 steps, 4.5 s on one GPU): the face, the eyes and the tongue move onto the photo's. Photo: "Orange and
Tongue" by Alex Proimos, [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/), via
[Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Orange_and_Tongue_(8582276546).jpg); cropped, the fitted model drawn
over it.*

And to a target rendered from hidden parameters (the jaw open, the tongue out, the eyes turned), where the answer is known:

[![Fitting, step by step](docs/media/11_fit_to_image.gif)](docs/media/11_fit_to_image.mp4)

*Right: the pixels whose part still differs.*

## Parameters

All parameters are optional (zeros); the batch size is taken from the first one given. Rotations are axis-angle.

| Parameter         | Size | Meaning |
|-------------------|-----:|---------|
| `betas`           | 10 (up to 300) | SMPL-X body shape: the body and the neck; it moves the head joint and the head follows |
| `global_orient`   | 3    | Rotation of the pelvis |
| `body_pose`       | 63   | 21 body joints × 3 (SMPL-X order); the neck (12) and the head (15) turn GNM's head |
| `left_hand_pose`  | 45   | 15 joints × 3, or `num_pca_comps` PCA coefficients with `use_pca=True` |
| `right_hand_pose` | 45   | as above |
| `jaw_pose`        | 3    | SMPL-X's jaw, mapped to GNM's lower-face expression (`jaw_mode='ignore'` turns this off) |
| `leye_pose`, `reye_pose` | 3 + 3 | GNM's eyeballs and irises; the eyelids follow |
| `transl`          | 3    | Translation |
| `gnm_identity`    | 253  | GNM identity: head 0–169, eyeballs 170–172, teeth 173–252 (`model.gnm_identity_from_absolute` converts GNM's own coefficients) |
| `gnm_expression`  | 383  | GNM expression: left eye 0–99, right eye 100–199, lower face 200–349, tongue 350–381, iris 382 |
| **Total**         | **814** | with 10 betas and full hands (1,104 with 300 betas) |

The output (`SMPLXGNMOutput`) has `vertices`, `joints`, `landmarks`, `gnm_expression` (as applied, with the jaw map's part) and
`full_pose`. The model also carries `faces`, `render_faces`, `vertex_part` (skin, eyes, upper / lower teeth and gums, tongue),
`vertex_eye_layer` (cornea, sclera, iris, pupil), `face_uvs` and `face_material`.

## How it works

1. **Align.** GNM's head is fitted onto SMPL-X's template head: 68 landmarks, then a dense surface fit with GNM's 170 head identity
   components, at scale 1 (both models are metric).
2. **Cut and stitch.** SMPL-X keeps its whole neck (following ViSA); both meshes are cut along one of SMPL-X's neck edge loops about
   3.5 cm under the chin. GNM's border is laid onto that loop: the border vertex nearest each loop vertex is merged into it, the
   others become points on the loop's edges (they stay at the same place on the posed edge in every pose and shape), and each SMPL-X
   face under the loop is split to share them. One closed skin with one shared boundary: no strip of joining triangles.
3. **One skeleton.** The head skin takes SMPL-X's skinning weights and pose correctives, so the head moves exactly as SMPL-X's does;
   GNM's eyeballs turn with SMPL-X's eye joints, its teeth and tongue ride on the head and move with GNM's lower-face and tongue
   expression; a small map fitted at build time turns `jaw_pose` into GNM's lower-face expression.
4. **Blend.** Over a band above the seam (3 cm under the chin, 5 cm at the back of the neck), GNM's posed skin moves onto the same
   points of SMPL-X's posed surface, weighted by a curve that is flat at both ends, so the position and the slope match at the join
   and GNM's identity and expression fade out smoothly towards it. On 500 AMASS frames (the 200 most extreme head and neck rotations
   and 300 random ones) with random shapes, identities and expressions, the skin within 3 cm of the join folds less than SMPL-X's own
   neck does there (2.0 against 3.2 cm² on the extreme frames, 0.5 against 1.0 cm² on the random ones), and the join creases like
   SMPL-X's own surface (median 45° against 43° on the extreme frames, 22° against 22° on the random ones).

<p align="center"><a href="docs/media/13_seam_closeup.mp4"><img src="docs/media/13_seam_closeup.gif" width="400"></a><br>
<sub>The join in close-up: at rest, with a random GNM identity, with SMPL-X betas from -2 to +2, and with the head turning.</sub></p>

## Gallery

Four people, each with their own SMPL-X body shape and GNM identity (head, eyes, teeth):

<table>
<tr>
<td align="center"><a href="docs/media/09_gesture_showcase.mp4"><img src="docs/media/09_gesture_showcase.gif" width="400"></a><br><sub>gesturing</sub></td>
<td align="center"><a href="docs/media/09_wave_showcase.mp4"><img src="docs/media/09_wave_showcase.gif" width="400"></a><br><sub>waving</sub></td>
</tr>
<tr>
<td align="center"><a href="docs/media/09_hands_showcase.mp4"><img src="docs/media/09_hands_showcase.gif" width="400"></a><br><sub>hands at the chest</sub></td>
<td align="center"><a href="docs/media/09_arms_showcase.mp4"><img src="docs/media/09_arms_showcase.gif" width="400"></a><br><sub>arms crossed, a hand behind the head</sub></td>
</tr>
</table>

<table>
<tr>
<td align="center"><a href="docs/media/02_head_cutaway_turntable.mp4"><img src="docs/media/02_head_cutaway_turntable.gif" width="250"></a><br><sub>teeth, gums, tongue and eyes inside</sub></td>
<td align="center"><a href="docs/media/05_jaw_open_cutaway.mp4"><img src="docs/media/05_jaw_open_cutaway.gif" width="250"></a><br><sub><code>jaw_pose</code> opens the mouth</sub></td>
<td align="center"><a href="docs/media/03_seam_head_turns_strip.mp4"><img src="docs/media/03_seam_head_turns_strip.gif" width="250"></a><br><sub>the join (orange: the faces on both sides) under extreme head turns</sub></td>
</tr>
</table>

## License

The code is released under the Apache License 2.0 (`LICENSE`, `NOTICE`). SMPL-X and FLAME are under their own non-commercial
research licences (https://smpl-x.is.tue.mpg.de/modellicense.html, https://flame.is.tue.mpg.de), which do not allow redistributing
them or models derived from them: no model file is part of this repository. GNM Head is under the Apache License 2.0
(https://github.com/google/GNM).

## Citation

If you find our work useful, please consider citing:

```bibtex
@misc{mir2026smplxgnm,
  title        = {{SMPLX-GNM}: {SMPL-X} with the {GNM} Head, Teeth, Tongue and Eyes},
  author       = {Mir, Aymen},
  year         = {2026},
  howpublished = {\url{https://github.com/miraymen/smplx-gnm}}
}
```

and the models it is built from:

```bibtex
@inproceedings{pavlakos2019smplx,
  title     = {Expressive Body Capture: {3D} Hands, Face, and Body from a Single Image},
  author    = {Pavlakos, Georgios and Choutas, Vasileios and Ghorbani, Nima and Bolkart, Timo and Osman, Ahmed A. A. and
               Tzionas, Dimitrios and Black, Michael J.},
  booktitle = {Proceedings IEEE Conf. on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2019}
}

@article{ploumpis2026gnmhead,
  title         = {{GNM Head}: A Generative aNthropometric Model of the human head},
  author        = {Ploumpis, S. and Bednarik, J. and Zoss, G. and Guseinov, R. and Prasso, L. and Chandran, P. and Boyne, O. and
                   Choutas, V. and Bolkart, T. and Wang, D. and Chai, M. and Qiu, D. and Winberg, S. and Rainer, G. and
                   Bridgeman, L. and Helminger, L. and Collins, E. and Vicini, D. and Riviere, J. and Boetzel, Y. and Koumis, A. and
                   Moschoglou, S. and Busch, J. and Herrera, C. and Still, J. and Ysebert, S. and Lincoln, P. and Escolano, S. O. and
                   Rhemann, C. and Wood, E. and Beeler, T. and Zafeiriou, S.},
  year          = {2026},
  eprint        = {2607.23687},
  archivePrefix = {arXiv}
}

@article{yang2025visa,
  title         = {{ViSA}: {3D}-Aware Video Shading for Real-Time Upper-Body Avatar Creation},
  author        = {Yang, Fan and Li, Heyuan and Li, Peihao and Yuan, Weihao and Qiu, Lingteng and Song, Chaoyue and Chen, Cheng and
                   He, Yisheng and others},
  year          = {2025},
  eprint        = {2512.07720},
  archivePrefix = {arXiv}
}
```
