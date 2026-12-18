"""Anime Fight Studio custom ComfyUI node.

AFSWanStartEndLatent: like ComfyUI's Wan22ImageToVideoLatent (Wan 2.2 TI2V-5B), but it can also pin an END image.
Wan 2.2 5B derives a per-latent-frame timestep from the denoise mask (comfy.model_base.WAN22.process_timestep),
so a latent frame with mask 0 is treated as already-clean, exactly how the start frame is conditioned.
Pinning the last latent frame is therefore mechanically supported; the model was trained with the first frame
only, so end pinning is EXPERIMENTAL (quality not guaranteed).

The end image is encoded as the 2nd latent of a 5-frame still clip so it carries a "continuation" latent
(4 frames per latent after the first, Wan 2.2 VAE temporal stride 4) instead of a first-frame latent.
"""
import torch

import comfy.latent_formats
import comfy.model_management
import comfy.utils


class AFSWanStartEndLatent:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "vae": ("VAE",),
                "width": ("INT", {"default": 832, "min": 32, "max": 4096, "step": 32}),
                "height": ("INT", {"default": 480, "min": 32, "max": 4096, "step": 32}),
                "length": ("INT", {"default": 73, "min": 1, "max": 1024, "step": 4}),
            },
            "optional": {
                "start_image": ("IMAGE",),
                "end_image": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "build"
    CATEGORY = "AnimeFightStudio"

    def build(self, vae, width, height, length, start_image=None, end_image=None):
        dev = comfy.model_management.intermediate_device()
        t = ((length - 1) // 4) + 1
        latent = torch.zeros([1, 48, t, height // 16, width // 16], device=dev)
        if start_image is None and end_image is None:
            return ({"samples": latent},)
        mask = torch.ones([1, 1, t, height // 16, width // 16], device=dev)
        if start_image is not None:
            img = comfy.utils.common_upscale(start_image[:1].movedim(-1, 1), width, height, "bilinear", "center").movedim(1, -1)
            enc = vae.encode(img[:, :, :, :3])
            latent[:, :, :1] = enc[:, :, :1].to(dev)
            mask[:, :, :1] = 0.0
        if end_image is not None and t >= 2:
            img = comfy.utils.common_upscale(end_image[:1].movedim(-1, 1), width, height, "bilinear", "center").movedim(1, -1)
            clip = img[:, :, :, :3].repeat(5, 1, 1, 1)  # 5 identical frames -> 2 latent frames
            enc = vae.encode(clip)
            latent[:, :, -1:] = enc[:, :, -1:].to(dev)
            mask[:, :, -1:] = 0.0
        fmt = comfy.latent_formats.Wan22()
        latent = fmt.process_out(latent) * mask + latent * (1.0 - mask)
        return ({"samples": latent, "noise_mask": mask},)


NODE_CLASS_MAPPINGS = {"AFSWanStartEndLatent": AFSWanStartEndLatent}
NODE_DISPLAY_NAME_MAPPINGS = {"AFSWanStartEndLatent": "AFS Wan 2.2 Start/End Latent"}
