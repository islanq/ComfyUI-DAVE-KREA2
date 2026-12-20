# ComfyUI-DAVE-KREA2

Experimental DAVE (DC Attenuation for Diversity Enhancement) for native Krea 2 in ComfyUI. The node reduces the per-channel mean of the target image tokens in selected denoising blocks to explore more varied layouts across seeds. Text and reference tokens are excluded from the direct edit.

## Install

Clone into `ComfyUI/custom_nodes` and restart ComfyUI.

```sh
git clone https://github.com/islanq/ComfyUI-DAVE-KREA2.git
```

Use a current ComfyUI build with native Krea 2 support. Start from the [official Krea 2 Turbo workflow](https://docs.comfy.org/tutorials/image/krea/krea-2) with its existing text encoder, VAE, and latent nodes. ComfyUI supplies all Python dependencies.

## Use

Insert **Krea 2 DAVE** on the model connection from **Load Diffusion Model** to **KSampler**. Start with Turbo's standard 8 steps, CFG 1, Euler and simple.

| Input | Default | Meaning |
| --- | --- | --- |
| Strength | 0.10 | Fraction of the mean to subtract. Set to zero to bypass DAVE. |
| Start block / end block | 8 / 15 | Inclusive, zero-based block range. |
| Early steps | 1 | Number of initial scheduled sigmas eligible for DAVE. Zero bypasses it. |

The range and strength are exploratory. To evaluate them, generate a seed grid with strength 0 and regenerate the same grid with strength 0.10. Use the same prompt, settings, and seeds for each pair. Compare framing and pose variation alongside prompt adherence, anatomy, and legibility. Try changing the block range or strength independently so you can see which setting affected the result.

The node uses the sampler's published sigma schedule and skips evaluations at intermediate sigmas that do not match the selected entries. If the schedule is unavailable, it logs a warning and skips attenuation. Start validation with the Turbo text-to-image workflow. Image quality and compatibility with additional model patches and reference workflows still need runtime validation.

## Credits

DAVE was introduced in [Breaking the Lock-in: Diversifying Text-to-Image Generation via Representation Modulation](https://github.com/daheekwon/DAVE). The ComfyUI integration was adapted from [Seunghyun Ji's ComfyUI-Anima-DAVE](https://github.com/sorryhyun/ComfyUI-Anima-DAVE) under the MIT license.
