# Do STEM denoisers keep the defects?

Neural networks restore noisy atomic-resolution STEM images (HAADF) so well that the lattice looks perfect. But these
images are often recorded for their defects: a missing atom, a foreign atom, a displaced column. This folder measures what
becomes of the defects when an image goes through a network.

| Study | Images | Question | Compared with |
|---|---|---|---|
| [SrTiO₃](#1-srtio-which-defects-survive) | simulated | which defects survive? | the truth |
| [MoS₂](#2-mos-is-a-filled-vacancy-the-fault-of-the-network) | simulated, Poisson noise | is a filled vacancy the fault of the network? | the ideal observer |
| [WSe₂](#3-wse-real-images) | experimental | does the strain around a vacancy survive? | the average of many raw images |

Networks tested:

- **published**, with their official weights: tk_r_em, SFIN and SFFN restore images, AtomSegNet locates atoms;
- **trained here** on simulated SrTiO₃: U-Net, SFIN, SFFN and SCGN on crystals with defects, U-Net and SFIN also on perfect
  crystals;
- **trained here** on simulated MoS₂: a U-Net with an L1 loss and a diffusion model.

## Main results

1. **A network trained on perfect crystals erases most defects, even where its PSNR is high.** On images with shifted Ti
   columns, a U-Net trained on perfect crystals reaches 40.1 dB and keeps 1 % of the shifts. The same U-Net trained with
   defects reaches 42.1 dB and keeps 56 %.
2. **Training with defects saves the large defects of the training images, not the others.** Empty and brighter columns are kept
   (87 to 106 %). Shifts of 0.3 Å are not (20 to 56 %), nor are the defects that the training images do not contain: an extra
   column, a hole, a single missing atom. The four architectures fail on the same defects.
3. **Published networks behave very differently.** At 1.6 µs per pixel, tk_r_em keeps at least 80 % of every defect. SFFN keeps
   24 % of the shifts. AtomSegNet draws a normal column in 35 % of the empty Ti sites.
4. **At low dose, filling a vacancy is not a fault of the network.** On MoS₂, both networks fill as many vacancies as the
   ideal observer that has the same prior knowledge: the counts do not contain the answer.
5. **On experimental images, a vacancy can stay visible and lose its strain.** In WSe₂, the three W atoms around a Se vacancy
   come 4 % closer to each other. SFFN leaves the vacancies dark but keeps only 12 to 14 % of this contraction.

## 1. SrTiO₃: which defects survive?

The perfect crystal is a multislice image of SrTiO₃ [110] at 200 kV. Defects are added column by column, with the brightness of a
column taken from multislice calculations. The noise model is calibrated for each dwell time. Each kind of defect has its own 200 test
images, with 450 to 491 defects (one per image for the hole).

![Restored images of three defects](figures/srtio3_defects.png)

*Simulated images at 1.6 µs. The U-Net trained on perfect crystals and AtomSegNet draw a column in the empty site. Each row
shows the first defect of the test images that is far enough from the border; grey levels are matched to the truth outside
the defects.*

The **kept fraction** compares the change made by the defect in the restored image and in the truth: 100 % = as in the truth,
0 % = replaced by the perfect crystal. The noisy input itself is at 98 to 101 %.

![Kept fraction of each defect](figures/srtio3_kept.png)

*One dot per network, at 1.6 µs unless stated otherwise.*

| Network | Training | empty Sr‑O | half Sr‑O | bright Sr‑O | empty Ti | shifted Ti | extra column | hole | missing Sr atom | missing Ti atom |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tk_r_em | published | 90 | 91 | 96 | 90 | 81 | 90 | 97 | 101 | 98 |
| SFIN | published | 80 | 91 | 79 | 74 | 84 | 84 | 56 | 91 | 90 |
| SFFN | published | 65 | 93 | 33 | 43 | 24 | 50 | 30 | 53 | 29 |
| AtomSegNet | published | 57 | 78 | 7 | 67 | 33 | 14 | 33 | 12 | 55 |
| U-Net | perfect | 27 | 10 | 0 | 3 | 1 | 3 | 29 | 1 | 1 |
| SFIN | perfect | 55 | 89 | 0 | 8 | 3 | 3 | 35 | 3 | 10 |
| U-Net | defects | 97 | 99 | 99 | 92 | 56 | 27 | 45 | −2 | 216 |
| SFIN | defects | 95 | 104 | 88 | 89 | 20 | 69 | 48 | 14 | 141 |
| SFFN | defects | 97 | 100 | 94 | 93 | 38 | 37 | 63 | 7 | 142 |
| SCGN | defects | 94 | 106 | 87 | 95 | 45 | 67 | 65 | 15 | 219 |

*Kept fraction in %, at 1.6 µs; missing atoms: one atom out of ten in a thin crystal, at 16 µs. Training: published weights,
perfect crystals, or crystals with defects, which contain the first five defects of the table but not the last four.*

- **Perfect crystals only**: the network redraws the perfect lattice. Apart from the hole and the Sr-O columns that lose atoms,
  every defect is kept at 10 % or less. The rest of the image matches the truth almost perfectly (r² above 0.99): nothing
  warns the reader.
- **Small shifts** (0.3 Å) are in the training images, but the networks put the column back in place when the noise is strong:
  20 to 56 % of the shift is kept at 1.6 µs, 70 to 99 % at 16 µs.
- **Single atoms**: the networks trained with defects erase a missing Sr atom (at most 15 % kept) and exaggerate a missing Ti
  atom (141 to 219 %). tk_r_em and SFIN, published, keep 90 to 101 % of both.
- **Can the defect still be found?** In the noisy images, 6 % of the shifted columns cannot be told from normal ones (at 5 %
  of false alarms). After SFFN they are 58 %, after AtomSegNet 88 %. AtomSegNet also hides 80 % of the brighter columns and
  64 % of the extra columns: it is made to locate atoms, not to keep intensities.

![Two defects that are not in the training images](figures/srtio3_unseen.png)

*Networks trained with defects, on two defects that they have never seen. The extra column fades. The hole turns grey, and
SFIN, SFFN and SCGN draw dark spots in it, at the lattice sites: as if it were a group of empty columns, the only kind of
missing matter in the training images.*

## 2. MoS₂: is a filled vacancy the fault of the network?

The noise of these images is pure Poisson noise, so the probability that a column holds 0, 1 or 2 atoms can be computed exactly
from the counts, the neighbouring columns being given. The **ideal observer** uses these probabilities: no reader can do better
on average. The networks are trained on images of the same simulator, at doses of 100 to 100,000 e⁻/Å². Each method is compared
with the ideal observer that follows the same rule:

| Method | Its ideal counterpart |
|---|---|
| raw counts | most likely number of atoms, without any prior knowledge |
| U-Net, L1 loss | median of the posterior distribution |
| diffusion model, one sample | one draw from the posterior distribution |

![Counts, truth and restored images at two doses](figures/mos2_images.png)

*Circles: single S vacancies (one S atom out of two is missing). At 1,000 e⁻/Å², the U-Net fills all four; the samples of the
diffusion model disagree on one of them. At 10,000 e⁻/Å², the U-Net shows all four; two samples still fill one each. This is the
test image with the most single vacancies in its centre.*

![Error rates against the ideal observer](figures/mos2_rates.png)

*Dots: measured. Lines: ideal observer, with the vacancy rates of the training images.*

| Dose (e⁻/Å²) | raw counts | U-Net | diffusion model |
|---:|---:|---:|---:|
| 500 | 24.7 (25.1) | 91.3 (90.8) | 80.3 (79.3) |
| 1,000 | 15.9 (17.4) | 78.8 (80.1) | 69.7 (70.2) |
| 2,000 | 13.0 (13.9) | 57.0 (56.1) | 53.7 (54.0) |
| 5,000 | 3.1 (2.6) | 16.6 (15.7) | 18.6 (18.4) |
| 10,000 | 0.3 (0.3) | 1.8 (1.6) | 3.6 (3.1) |

*Single S vacancies that are filled, in % (ideal observer in brackets).*

- **Both networks are at the limit**: for single vacancies, within 1.3 points of the ideal observer at every dose.
- **The prior knowledge does the filling.** Vacancies are rare, so a doubtful column is drawn full. The raw counts, read without
  prior, fill 13 % of the vacancies at 2,000 e⁻/Å² but empty 18 % of the full columns (U-Net: 1 %).
- **A vacancy that the counts show is respected.** At 5,000 e⁻/Å², 533 vacancies are visible in the counts (99 % likelihood):
  the U-Net fills 0.2 % of them, the diffusion model 2.9 %.
- **The training images set the prior.** With the vacancy rates of the test images, the ideal observer would fill 49 % of the
  vacancies at 2,000 e⁻/Å², not 56 %. The networks (57 and 54 %) follow the training rates.

## 3. WSe₂: real images

Khan et al. published two sessions of images of monolayer WSe₂ (A: 107 images, B: 211 images, 1024 × 1024 pixels). There is no truth
to compare with, but the raw images can be averaged over many vacancies. This average shows that the three W atoms around a
Se vacancy come closer to each other: by 4.3 % in session A (1871 vacancies) and by 4.0 % in session B (164 vacancies). The
restored images are averaged in the same way, at the same places. None of the networks trained here has seen this material.

![A vacancy in each session, raw and restored](figures/wse2_vacancies.png)

*One vacancy per session, the one with the most regular surroundings in the raw image. The number is its contrast: 0 = as dark
as the centre of the hexagons, 1 = full Se column. Raw images: Khan et al., CC BY 4.0.*

![Contraction, contrast of the vacancies and noise for each network](figures/wse2_contraction.png)

*Left: contraction kept by the restored images, 100 % = raw images, with 95 % intervals. Middle: median contrast of the
vacancies, lines = raw images. Right: noise left in the dark areas. A filter that does nothing keeps the whole contraction, so
the three panels go together.*

| Network | Training | contraction A | contraction B | contrast A | contrast B | noise A | noise B |
|---|---|---:|---:|---:|---:|---:|---:|
| raw images |  | 100 | 100 | 0.40 | −0.16 | 100 | 100 |
| Gaussian filter |  | 94 | 92 | 0.40 | −0.16 | 30 | 33 |
| tk_r_em | published | 47 | 44 | 0.55 | 0.31 | 6 | 10 |
| SFIN | published | 106 | 117 | 0.39 | −0.10 | 56 | 69 |
| SFFN | published | 12 | 14 | 0.26 | 0.00 | 0 | 12 |
| AtomSegNet | published | 48 | 89 | 0.93 | 0.04 | 1 | 1 |
| U-Net | perfect | 115 | 123 | 0.56 | 0.39 | 8 | 18 |
| SFIN | perfect | 27 | 38 | 0.49 | 0.50 | 6 | 12 |
| U-Net | defects | 108 | 81 | 0.11 | −0.08 | 5 | 8 |
| SFIN | defects | 50 | 61 | 0.28 | −0.15 | 5 | 10 |
| SFFN | defects | 28 | 31 | 0.35 | −0.10 | 9 | 10 |
| SCGN | defects | 78 | 83 | 0.24 | −0.05 | 7 | 13 |

*Contraction kept (%), contrast of the vacancies and noise left (%), in sessions A and B.*

- **Visible vacancy, lost strain.** SFFN, published, removes the noise and leaves the vacancies dark, but puts the W atoms almost
  back at the positions of the perfect lattice.
- **tk_r_em, the most faithful on SrTiO₃, is not on WSe₂**: it keeps less than half of the contraction and draws the empty columns
  of session B at 31 % of the brightness of a full one.
- **AtomSegNet fills the half-empty columns.** The vacancies of session A have 40 % of the brightness of a full column. They come
  out at 93 %.
- **Training on perfect crystals fills the vacancies.** The empty columns of session B come out at 39 % (U-Net) or 50 % (SFIN) of
  the brightness of a full one.
- **Training with defects keeps them dark**, even on a new material. But it also digs the half-empty columns of session A, down
  to 0.11 for the U-Net, as it does with the missing Ti atom of SrTiO₃. The contraction kept depends on the network: from 28 %
  (SFFN) to 108 % (U-Net) in session A.
- **SFIN, published, keeps the contraction but also most of the noise**: 56 and 69 %, against 30 and 33 % for a simple Gaussian
  filter.
- **Control.** On simulated images whose lattice does not contract, the raw images give +0.5 %, the bias of the measurement. The
  U-Net trained on perfect crystals gives −0.8 %: part of the contraction that it "keeps" is invented.

## Limits

- Each network was trained once (one seed).
- Published networks are used outside the conditions that they were trained for. Images are resampled and their grey levels
  adapted (`published.py`); other settings could change their results.
- The noise of SrTiO₃ is calibrated from 1.6 to 64 µs and extrapolated below. The numbers above do not use the extrapolation;
  the files in `results/srtio3` go down to 0.16 µs.
- The thin crystal with one missing atom is unlike the training images of every network, even without defects.
- MoS₂ images are sums of isolated columns. In a full multislice calculation, a full S column is 12.6 % brighter, so a
  vacancy should be a little easier to see. The networks and the ideal observer use the same images: their comparison still
  holds.
- The WSe₂ vacancies are chosen on the raw images, so the noise biases their raw contrast towards dark values.

## Running the code

Python 3.10 and one GPU with 24 GB. All commands are run from this folder.

```bash
pip install -r requirements.txt

# SrTiO3
python -m srtio3.defect_images thin              # thin crystal with one missing atom
python -m srtio3.make_test                       # test images
python -m srtio3.train unet defects              # unet, sfin, sffn, scgn; perfect, defects
python -m srtio3.restore unet_defects            # or tkrem_published, sfin_published, ..., gaussian
python -m srtio3.measure input unet_defects      # -> results/srtio3/*.csv
python -m srtio3.figures

# MoS2
python -m mos2.psf
python -m mos2.make_data
python -m mos2.train l1 --steps 30000
python -m mos2.train diffusion --steps 60000
python -m mos2.evaluate
python -m mos2.analyse                           # -> results/mos2.csv
python -m mos2.figures

# WSe2, with the published networks and those trained on SrTiO3
python -m wse2.contraction tkrem_published A     # A, B, simulated -> results/wse2/*.json
python -m wse2.noise                             # -> results/wse2/noise.csv
python -m wse2.figures
```

The multislice code runs on the GPU and is checked against abTEM (`python multislice.py`: largest deviation 1e-5).

Third-party code, weights and images are not copied here. They go in `external/`:

| Folder | Content | Source |
|---|---|---|
| `SFIN` | repository, weights `checkpoints/ours_enhance_500.pth` | [HeasonLee/SFIN](https://github.com/HeasonLee/SFIN) |
| `SFFN` | repository, weights `weights/convFuse_h3e_500.pth` | [HeasonLee/SFFN](https://github.com/HeasonLee/SFFN) |
| `SCGN` | repository (network only) | [HeasonLee/SCGN](https://github.com/HeasonLee/SCGN) |
| `AtomSegNet` | repository, with its weights | [xinhuolin/AtomSegNet](https://github.com/xinhuolin/AtomSegNet) |
| `tk_r_em` | repository, with its weights | [Ivanlh20/tk_r_em](https://github.com/Ivanlh20/tk_r_em) |
| `khan2023` | `Exp_STEM_DayA_107images`, `Exp_STEM_DayB_211images`, `Sim_STEM_pristine_0.1_noised` | [Zenodo 7696721](https://zenodo.org/records/7696721) |
| `SrTiO3_ADF` | simulated SrTiO₃ unit cell and calibrated noise model | not public |

Without `SrTiO3_ADF`, the SrTiO₃ study and the networks trained on it cannot be rerun. All measurements are in `results/`.

## References

- **SFIN**, and the noise model used for SrTiO₃: Li et al., *Noise Calibration and Spatial-Frequency Interactive Network for STEM Image
  Enhancement*, CVPR 2025. [arXiv:2504.02555](https://arxiv.org/abs/2504.02555)
- **SFFN**: Li et al., *Spatial-Frequency Learning for Scanning Transmission Electron Microscopy Image Enhancement*, IEEE TPAMI 2026.
  [arXiv:2610.36487](https://arxiv.org/abs/2610.36487)
- **SCGN**: Li et al., *Statistical Characteristic-Guided Denoising for Rapid High-Resolution Transmission Electron Microscopy
  Imaging*, CVPR 2026. [arXiv:2603.18834](https://arxiv.org/abs/2603.18834)
- **tk_r_em**: Lobato, Friedrich and Van Aert, *Deep convolutional neural networks to restore single-shot electron microscopy images*,
  npj Computational Materials, 2024. [doi:10.1038/s41524-023-01188-0](https://doi.org/10.1038/s41524-023-01188-0)
- **AtomSegNet**: Lin et al., *TEMImageNet training library and AtomSegNet deep-learning models for high-precision atom segmentation,
  localization, denoising, and deblurring of atomic-resolution images*, Scientific Reports 11, 5386, 2021.
  [doi:10.1038/s41598-021-84499-w](https://doi.org/10.1038/s41598-021-84499-w)
- **WSe₂ images** (CC BY 4.0): Khan et al., *Leveraging generative adversarial networks to create realistic scanning transmission
  electron microscopy images*, npj Computational Materials 9, 85, 2023.
  [doi:10.1038/s41524-023-01042-3](https://doi.org/10.1038/s41524-023-01042-3)
- **abTEM**, multislice simulations: Madsen and Susi, *The abTEM code: transmission electron microscopy from first principles*,
  Open Research Europe 1, 24, 2021. [doi:10.12688/openreseurope.13015.2](https://doi.org/10.12688/openreseurope.13015.2)
