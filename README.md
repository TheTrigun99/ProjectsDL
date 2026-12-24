# ProjectsDL

Deep learning projects on generative models, image processing and electron microscopy.
The notes that go with them are on my blog: **[thetrigun99.github.io](https://thetrigun99.github.io)**.

> *The notebooks are coded by hand for learning purposes: I prioritize understanding over copying, and only use AI for visualization.*

| Notebook | What it does |
|---|---|
| [`Diffusion/ddpm`](Diffusion/ddpm.ipynb) | DDPM and DDIM on MNIST, with and without time conditioning ([blog post](https://thetrigun99.github.io/posts/DDPM/)) |
| [`Diffusion/freeguidance`](Diffusion/freeguidance.ipynb) | Classifier-free guidance: choose the digit to generate ([same post](https://thetrigun99.github.io/posts/DDPM/)) |
| [`Diffusion/latentdiffusion`](Diffusion/latentdiffusion.ipynb) | A VAE compresses the digits, the diffusion runs in its latent space |
| [`Diffusion/dit`](Diffusion/dit.ipynb) | Diffusion transformer trained on MNIST with rectified flow |
| [`flowmodels/babyreflow`](flowmodels/babyreflow.ipynb) | Rectified flow and reflow on 2D points |
| [`perceptualoss/perceptual_loss`](perceptualoss/perceptual_loss.ipynb) | Perceptual loss with VGG16, compared with the MSE on a blurred image |
| [`codingpapers/nafnet`](codingpapers/nafnet.ipynb), [`restormer`](codingpapers/restormer.ipynb) | Building blocks of NAFNet and Restormer |
| [`rawtosrgb/pipelinersrgb`](rawtosrgb/pipelinersrgb.ipynb) | From the raw data of a camera to an sRGB image, step by step |

## STEM

[`stem`](stem/README.md) asks whether the neural networks that denoise electron microscopy images keep the defects of a crystal.
Published and retrained networks are tested on simulated images (SrTiO₃, MoS₂) and on real ones (WSe₂).
Networks trained on perfect crystals erase most defects, and at low dose even an ideal observer would miss many vacancies.

Full description, results and figures: [stem/README.md](stem/README.md).
