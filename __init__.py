"""Experimental DAVE model patch for ComfyUI's native Krea 2."""
import logging

import torch
from comfy.patcher_extension import WrappersMP

_LOG = logging.getLogger(__name__)
_KEY = "krea2_dave"


def _attenuate_image_tokens(output, start, count, strength):
    image = output[:, start:start + count, :]
    image_fp32 = image.float()
    mean = image_fp32.mean(dim=1, keepdim=True)
    image.copy_(image_fp32 - strength * mean)


class Krea2DAVE:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "strength": ("FLOAT", {"default": 0.10, "min": 0.0, "max": 1.0, "step": 0.01}),
            "start_block": ("INT", {"default": 8, "min": 0, "max": 255}),
            "end_block": ("INT", {"default": 15, "min": 0, "max": 255}),
            "early_steps": ("INT", {"default": 1, "min": 0, "max": 100}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "model_patches/krea2"
    DESCRIPTION = "Experimental same-prompt layout diversification for native Krea 2."

    def patch(self, model, strength, start_block, end_block, early_steps):
        from comfy.model_base import Krea2

        if not isinstance(model.model, Krea2):
            raise ValueError("Krea 2 DAVE requires a native ComfyUI Krea 2 model.")

        patched = model.clone()
        patched.remove_wrappers_with_key(WrappersMP.APPLY_MODEL, _KEY)
        if strength == 0 or early_steps == 0:
            return (patched,)

        depth = len(model.get_model_object("diffusion_model").blocks)
        if not 0 <= start_block <= end_block < depth:
            raise ValueError(f"Choose an inclusive block range within 0–{depth - 1}.")

        warned_missing_schedule = False

        def apply(executor, x, t, c_concat, c_crossattn, control, transformer_options, **kwargs):
            nonlocal warned_missing_schedule
            schedule = transformer_options.get("sample_sigmas")
            active = False
            if schedule is not None and schedule.numel() > 1:
                # Exclude the terminal sigma. Match the sampler's original sigma,
                # before BaseModel converts it to the diffusion model timestep.
                first_sigmas = schedule[:-1][:early_steps]
                sigma = t.flatten()[0].to(first_sigmas)
                active = torch.isclose(first_sigmas, sigma, rtol=1e-4, atol=1e-6).any().item()
            elif not warned_missing_schedule:
                _LOG.warning("Krea 2 DAVE skipped because the sampler supplied no sigma schedule.")
                warned_missing_schedule = True

            if not active:
                return executor(x, t, c_concat, c_crossattn, control, transformer_options, **kwargs)

            diffusion_model = executor.class_obj.diffusion_model
            tile = diffusion_model.patch
            height, width = x.shape[-2:]
            count = ((height + tile - 1) // tile) * ((width + tile - 1) // tile)
            # A per-forward marker prevents hooks on shared modules from
            # affecting another forward. Nonempty patches disable Krea 2's
            # block graph replay, which could otherwise bypass these hooks.
            marker = object()
            options = transformer_options.copy()
            options[_KEY] = marker
            options["patches"] = {**options.get("patches", {}), _KEY: []}

            def edit(_module, _args, block_kwargs, output):
                block_options = block_kwargs.get("transformer_options", {})
                if block_options.get(_KEY) is not marker:
                    return
                start, stop = block_options["img_slice"]
                if not 0 <= start < start + count <= stop <= output.shape[1]:
                    raise RuntimeError("Krea 2 DAVE could not locate the target image tokens.")
                _attenuate_image_tokens(output, start, count, strength)

            handles = []
            try:
                for block in diffusion_model.blocks[start_block:end_block + 1]:
                    handles.append(block.register_forward_hook(edit, with_kwargs=True))
                return executor(x, t, c_concat, c_crossattn, control, options, **kwargs)
            finally:
                for handle in handles:
                    handle.remove()

        patched.add_wrapper_with_key(WrappersMP.APPLY_MODEL, _KEY, apply)
        return (patched,)


NODE_CLASS_MAPPINGS = {"Krea2DAVE": Krea2DAVE}
NODE_DISPLAY_NAME_MAPPINGS = {"Krea2DAVE": "Krea 2 DAVE"}
