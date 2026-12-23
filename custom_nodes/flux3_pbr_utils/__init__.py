"""Pure-PyTorch ComfyUI custom nodes for seamless 2K/4K PBR texture generation and cutout matting."""

from __future__ import annotations

import importlib.util
import math
import os
import sys
import types

import torch
import torch.nn.functional as F
from safetensors.torch import load_file


_BIREFNET_CACHE: dict[str, torch.nn.Module] = {}


def _comfy_models_dir() -> str:
    try:
        import folder_paths  # type: ignore

        return folder_paths.models_dir
    except Exception:
        return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "models"))


def _load_birefnet_cpu(model_dir: str) -> torch.nn.Module:
    base_dir = os.path.realpath(os.path.join(_comfy_models_dir(), "birefnet"))
    clean_name = os.path.basename(model_dir.strip() or "BiRefNet_HR-matting")
    full_dir = os.path.realpath(os.path.join(base_dir, clean_name))
    if not full_dir.startswith(base_dir + os.sep) or not os.path.isdir(full_dir):
        raise FileNotFoundError(f"BiRefNet model directory not found: {full_dir}")

    if full_dir in _BIREFNET_CACHE:
        return _BIREFNET_CACHE[full_dir]

    pkg_name = f"_birefnet_pkg_{abs(hash(full_dir))}"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [full_dir]
        sys.modules[pkg_name] = pkg

    cfg_path = os.path.join(full_dir, "BiRefNet_config.py")
    net_path = os.path.join(full_dir, "birefnet.py")
    weights_path = os.path.join(full_dir, "model.safetensors")

    spec_cfg = importlib.util.spec_from_file_location(f"{pkg_name}.BiRefNet_config", cfg_path)
    if spec_cfg is None or spec_cfg.loader is None:
        raise RuntimeError(f"Unable to load {cfg_path}")
    mod_cfg = importlib.util.module_from_spec(spec_cfg)
    sys.modules[spec_cfg.name] = mod_cfg
    spec_cfg.loader.exec_module(mod_cfg)

    spec_net = importlib.util.spec_from_file_location(f"{pkg_name}.birefnet", net_path)
    if spec_net is None or spec_net.loader is None:
        raise RuntimeError(f"Unable to load {net_path}")
    mod_net = importlib.util.module_from_spec(spec_net)
    sys.modules[spec_net.name] = mod_net
    spec_net.loader.exec_module(mod_net)

    class _BiRefNetLocal(mod_net.BiRefNet):
        # Skip transformers>=5 PreTrainedModel.post_init weight-tying walk (birefnet replaces self.config).
        def post_init(self):
            return None

    cfg = mod_cfg.BiRefNetConfig(bb_pretrained=False)
    model = _BiRefNetLocal(bb_pretrained=False, config=cfg)
    sd = load_file(weights_path, device="cpu")
    model.load_state_dict(sd, strict=True)
    model.eval()
    _BIREFNET_CACHE[full_dir] = model
    return model


def _box_blur_sep(x: torch.Tensor, ksize: int) -> torch.Tensor:
    """Separable 1D box blur matching cv2.blur kernel semantics on [B, C, H, W]."""
    k = max(1, int(ksize) | 1)
    if k <= 1:
        return x
    pad = k // 2
    out = F.pad(x, (pad, pad, 0, 0), mode="replicate")
    out = F.avg_pool2d(out, kernel_size=(1, k), stride=1)
    out = F.pad(out, (0, 0, pad, pad), mode="replicate")
    out = F.avg_pool2d(out, kernel_size=(k, 1), stride=1)
    return out


def _fb_blur_fusion(
    image: torch.Tensor,
    fg_est: torch.Tensor,
    bg_est: torch.Tensor,
    alpha: torch.Tensor,
    ksize: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    blurred_alpha = _box_blur_sep(alpha, ksize)
    blurred_fa = _box_blur_sep(fg_est * alpha, ksize)
    blurred_fg = blurred_fa / (blurred_alpha + 1e-5)

    blurred_b1a = _box_blur_sep(bg_est * (1.0 - alpha), ksize)
    blurred_bg = blurred_b1a / ((1.0 - blurred_alpha) + 1e-5)

    fg_out = blurred_fg + alpha * (image - alpha * blurred_fg - (1.0 - alpha) * blurred_bg)
    return fg_out.clamp(0.0, 1.0), blurred_bg.clamp(0.0, 1.0), blurred_alpha


def _periodic_blur_bchw(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable circular-padded Gaussian blur for [B, C, H, W] tensors."""
    if sigma <= 0.0:
        return x
    radius = max(1, int(math.ceil(3.0 * sigma)))
    coords = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    kernel = torch.exp(-0.5 * (coords / sigma) ** 2)
    kernel = kernel / kernel.sum()
    c = x.shape[1]

    kh = kernel.view(1, 1, 1, -1).expand(c, 1, 1, -1)
    kv = kernel.view(1, 1, -1, 1).expand(c, 1, -1, 1)

    out = F.pad(x, (radius, radius, 0, 0), mode="circular")
    out = F.conv2d(out, kh, groups=c)
    out = F.pad(out, (0, 0, radius, radius), mode="circular")
    out = F.conv2d(out, kv, groups=c)
    return out


def _replicate_blur_bchw(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable replicate-padded Gaussian blur for [B, C, H, W] tensors."""
    if sigma <= 0.0:
        return x
    radius = max(1, int(math.ceil(3.0 * sigma)))
    coords = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    kernel = torch.exp(-0.5 * (coords / sigma) ** 2)
    kernel = kernel / kernel.sum()
    c = x.shape[1]

    kh = kernel.view(1, 1, 1, -1).expand(c, 1, 1, -1)
    kv = kernel.view(1, 1, -1, 1).expand(c, 1, -1, 1)

    out = F.pad(x, (radius, radius, 0, 0), mode="replicate")
    out = F.conv2d(out, kh, groups=c)
    out = F.pad(out, (0, 0, radius, radius), mode="replicate")
    out = F.conv2d(out, kv, groups=c)
    return out


class AlbedoDetailPreserve:
    """True frequency-separated albedo fusion: adopts Marigold V2's de-lit macro albedo
    while transferring native 2K high-frequency grain/veins without frequency doubling
    or white-background edge halos."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "native_image": ("IMAGE",),
                "macro_albedo": ("IMAGE",),
                "blur_sigma": ("FLOAT", {"default": 4.0, "min": 0.5, "max": 32.0, "step": 0.5}),
                "detail_strength": ("FLOAT", {"default": 0.80, "min": 0.0, "max": 1.0, "step": 0.05}),
                "periodic": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "luma_only": ("BOOLEAN", {"default": False}),
                "alpha_mask": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "execute"
    CATEGORY = "image/pbr"

    def execute(
        self,
        native_image: torch.Tensor,
        macro_albedo: torch.Tensor,
        blur_sigma: float = 4.0,
        detail_strength: float = 0.80,
        periodic: bool = True,
        luma_only: bool = False,
        alpha_mask: torch.Tensor | None = None,
    ):
        out_dev = native_image.device
        dev = torch.device("cuda") if torch.cuda.is_available() else out_dev
        _, h, w, _ = native_image.shape

        nat = native_image[..., :3].permute(0, 3, 1, 2).to(device=dev, dtype=torch.float32)
        mac = macro_albedo[..., :3].permute(0, 3, 1, 2).to(device=dev, dtype=torch.float32)
        if mac.shape[2] != h or mac.shape[3] != w:
            mac = F.interpolate(mac, size=(h, w), mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 1.0)

        blur_fn = _periodic_blur_bchw if periodic else _replicate_blur_bchw
        sigma = float(blur_sigma)
        s = float(detail_strength)

        if alpha_mask is not None:
            m = alpha_mask[..., :1].permute(0, 3, 1, 2).to(device=dev, dtype=torch.float32)
            if m.shape[2] != h or m.shape[3] != w:
                m = F.interpolate(m, size=(h, w), mode="bilinear", align_corners=False)
            m = m.clamp(0.0, 1.0)
            fg = (m > 0.25).float()
            fg_blur = blur_fn(fg, sigma)
            use_fg = (m > 0.02).float() * (fg_blur > 0.01).float()
            nat_low_fg = blur_fn(nat * fg, sigma) / fg_blur.clamp_min(1e-4)
            mac_low_fg = blur_fn(mac * fg, sigma) / fg_blur.clamp_min(1e-4)
            nat_low = nat_low_fg * use_fg + blur_fn(nat, sigma) * (1.0 - use_fg)
            mac_low = mac_low_fg * use_fg + blur_fn(mac, sigma) * (1.0 - use_fg)
        else:
            nat_low = blur_fn(nat, sigma)
            mac_low = blur_fn(mac, sigma)

        if luma_only:
            nat_lum = 0.299 * nat[:, 0:1] + 0.587 * nat[:, 1:2] + 0.114 * nat[:, 2:3]
            if alpha_mask is not None:
                nat_lum_low_fg = blur_fn(nat_lum * fg, sigma) / fg_blur.clamp_min(1e-4)
                nat_lum_low = nat_lum_low_fg * use_fg + blur_fn(nat_lum, sigma) * (1.0 - use_fg)
                eff_s = s * m
            else:
                nat_lum_low = blur_fn(nat_lum, sigma)
                eff_s = s
            hf_ratio = ((nat_lum + 0.08) / (nat_lum_low + 0.08)).clamp(0.65, 1.50)
            mac_high = mac - mac_low
            out = mac_low * (1.0 + eff_s * (hf_ratio - 1.0)) + (1.0 - eff_s) * mac_high
        else:
            nat_high = nat - nat_low
            mac_high = mac - mac_low
            scale = ((mac_low.mean(dim=1, keepdim=True) + 0.12) / (nat_low.mean(dim=1, keepdim=True) + 0.12)).clamp(0.65, 1.35)
            out = mac_low + s * (nat_high * scale) + (1.0 - s) * mac_high

        out = out.clamp(0.0, 1.0)
        return (out.permute(0, 2, 3, 1).to(device=out_dev).contiguous(),)


class ImageRollHalf:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "inverse": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "execute"
    CATEGORY = "image/pbr"

    def execute(self, image: torch.Tensor, inverse: bool = False):
        _, h, w, _ = image.shape
        sy = -(h // 2) if inverse else (h // 2)
        sx = -(w // 2) if inverse else (w // 2)
        return (torch.roll(image, shifts=(sy, sx), dims=(1, 2)),)


class SeamlessCrossMask:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "seam_width": ("INT", {"default": 96, "min": 0, "max": 1024, "step": 8}),
                "feather": ("INT", {"default": 48, "min": 0, "max": 512, "step": 4}),
            }
        }

    RETURN_TYPES = ("MASK",)
    FUNCTION = "execute"
    CATEGORY = "image/pbr"

    @staticmethod
    def _band_profile(length: int, half_w: float, feather: float, device) -> torch.Tensor:
        center = length // 2
        idx = torch.arange(length, device=device, dtype=torch.float32)
        dist = torch.abs(idx - center)
        prof = torch.zeros_like(dist)
        prof[dist <= half_w] = 1.0
        if feather > 0:
            trans = (dist > half_w) & (dist < (half_w + feather))
            t = (dist[trans] - half_w) / feather
            prof[trans] = 0.5 * (1.0 + torch.cos(math.pi * t))
        return prof

    def execute(self, image: torch.Tensor, seam_width: int = 96, feather: int = 48):
        b, h, w, _ = image.shape
        half_w = seam_width / 2.0
        py = self._band_profile(h, half_w, float(feather), image.device)
        px = self._band_profile(w, half_w, float(feather), image.device)
        mask_2d = torch.maximum(py[:, None], px[None, :]).clamp(0.0, 1.0)
        return (mask_2d.unsqueeze(0).expand(b, h, w).contiguous(),)


class CircularPadImage:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "pad": ("INT", {"default": 64, "min": 0, "max": 512, "step": 8}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "execute"
    CATEGORY = "image/pbr"

    def execute(self, image: torch.Tensor, pad: int = 64):
        if pad <= 0:
            return (image,)
        bchw = image.permute(0, 3, 1, 2)
        padded = F.pad(bchw, (pad, pad, pad, pad), mode="circular")
        return (padded.permute(0, 2, 3, 1).contiguous(),)


class CropBorderImage:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "crop": ("INT", {"default": 64, "min": 0, "max": 2048, "step": 8}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "execute"
    CATEGORY = "image/pbr"

    def execute(self, image: torch.Tensor, crop: int = 64):
        if crop <= 0:
            return (image,)
        _, h, w, _ = image.shape
        if 2 * crop >= h or 2 * crop >= w:
            raise ValueError(f"Crop {crop}px too large for image shape {(h, w)}")
        return (image[:, crop:-crop, crop:-crop, :].contiguous(),)


class ImageResizeSquare:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "size": ("INT", {"default": 4096, "min": 64, "max": 8192, "step": 64}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "execute"
    CATEGORY = "image/pbr"

    def execute(self, image: torch.Tensor, size: int = 4096):
        _, h, w, _ = image.shape
        if h == size and w == size:
            return (image,)
        bchw = image.permute(0, 3, 1, 2)
        if size < h or size < w:
            out = F.interpolate(bchw, size=(size, size), mode="area")
        else:
            out = F.interpolate(bchw, size=(size, size), mode="bicubic", align_corners=False, antialias=True)
        return (out.clamp(0.0, 1.0).permute(0, 2, 3, 1).contiguous(),)


def _periodic_component_bchw(u: torch.Tensor) -> torch.Tensor:
    """Moisan 2D-FFT periodic-plus-smooth decomposition keeping only periodic component p = u - s."""
    _, _, h, w = u.shape
    u_f = u.to(dtype=torch.float32)
    v = torch.zeros_like(u_f)
    dh = u_f[..., :, -1] - u_f[..., :, 0]
    dv = u_f[..., -1, :] - u_f[..., 0, :]
    v[..., :, 0] += dh
    v[..., :, -1] -= dh
    v[..., 0, :] += dv
    v[..., -1, :] -= dv

    cy = torch.cos(2.0 * math.pi * torch.fft.fftfreq(h, device=u_f.device, dtype=torch.float32))[:, None]
    cx = torch.cos(2.0 * math.pi * torch.fft.rfftfreq(w, device=u_f.device, dtype=torch.float32))[None, :]
    denom = 2.0 * cy + 2.0 * cx - 4.0
    denom_safe = denom.clone()
    denom_safe[0, 0] = 1.0
    v_hat = torch.fft.rfft2(v)
    s_hat = v_hat / denom_safe
    s_hat[..., 0, 0] = 0.0
    s = torch.fft.irfft2(s_hat, s=(h, w))
    p = u_f - s
    bw = max(8, min(h, w) // 64)
    ramp = 0.5 * (1.0 + torch.cos(math.pi * torch.arange(bw, device=u_f.device, dtype=torch.float32) / float(bw)))
    dh = p[..., :, -1:] - p[..., :, :1]
    p[..., :, :bw] = p[..., :, :bw] + 0.5 * dh * ramp.view(1, 1, 1, bw)
    p[..., :, -bw:] = p[..., :, -bw:] - 0.5 * dh * ramp.flip(0).view(1, 1, 1, bw)
    dv = p[..., -1:, :] - p[..., :1, :]
    p[..., :bw, :] = p[..., :bw, :] + 0.5 * dv * ramp.view(1, 1, bw, 1)
    p[..., -bw:, :] = p[..., -bw:, :] - 0.5 * dv * ramp.flip(0).view(1, 1, bw, 1)
    return p


class NormalBlendMacroMicro:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "macro_normal": ("IMAGE",),
                "micro_normal": ("IMAGE",),
                "micro_strength": ("FLOAT", {"default": 0.65, "min": 0.0, "max": 2.0, "step": 0.05}),
                "blur_sigma": ("FLOAT", {"default": 12.0, "min": 1.0, "max": 128.0, "step": 1.0}),
                "flip_macro_y": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "seamless_macro": ("BOOLEAN", {"default": False}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "execute"
    CATEGORY = "image/pbr"

    def execute(
        self,
        macro_normal: torch.Tensor,
        micro_normal: torch.Tensor,
        micro_strength: float = 0.65,
        blur_sigma: float = 12.0,
        flip_macro_y: bool = False,
        seamless_macro: bool = False,
    ):
        _, h, w, _ = micro_normal.shape
        m_bchw = macro_normal[..., :3].permute(0, 3, 1, 2).to(device=micro_normal.device, dtype=torch.float32)
        if m_bchw.shape[2] != h or m_bchw.shape[3] != w:
            m_bchw = F.interpolate(m_bchw, size=(h, w), mode="bicubic", align_corners=False, antialias=True)
        u_bchw = micro_normal[..., :3].permute(0, 3, 1, 2).to(dtype=torch.float32)

        m = m_bchw * 2.0 - 1.0
        if flip_macro_y:
            m[:, 1] = -m[:, 1]
        if seamless_macro:
            m = _periodic_component_bchw(m)
            m[:, 2] = m[:, 2].clamp(min=0.05)
        m[:, :2] = m[:, :2] - m[:, :2].mean(dim=(2, 3), keepdim=True)
        m_norm = torch.linalg.norm(m, dim=1, keepdim=True).clamp(min=1e-6)
        m = m / m_norm

        u = u_bchw * 2.0 - 1.0
        u_low_xy = _periodic_blur_bchw(u[:, :2], float(blur_sigma))
        dx = (u[:, 0] - u_low_xy[:, 0]) * float(micro_strength)
        dy = (u[:, 1] - u_low_xy[:, 1]) * float(micro_strength)

        out_x = m[:, 0] + dx
        out_y = m[:, 1] + dy
        out_z = m[:, 2].clamp(min=0.05)
        out = torch.stack([out_x, out_y, out_z], dim=1)
        out = out / torch.linalg.norm(out, dim=1, keepdim=True).clamp(min=1e-6)
        out_img = (out * 0.5 + 0.5).clamp(0.0, 1.0)
        return (out_img.permute(0, 2, 3, 1).contiguous(),)


class HeightBlendMacroMicro:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "macro_height": ("IMAGE",),
                "micro_height": ("IMAGE",),
                "micro_strength": ("FLOAT", {"default": 0.45, "min": 0.0, "max": 2.0, "step": 0.05}),
                "blur_sigma": ("FLOAT", {"default": 16.0, "min": 1.0, "max": 128.0, "step": 1.0}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "execute"
    CATEGORY = "image/pbr"

    def execute(
        self,
        macro_height: torch.Tensor,
        micro_height: torch.Tensor,
        micro_strength: float = 0.45,
        blur_sigma: float = 16.0,
    ):
        _, h, w, _ = micro_height.shape
        m_gray = macro_height[..., :3].mean(dim=-1, keepdim=True).permute(0, 3, 1, 2).to(
            device=micro_height.device, dtype=torch.float32
        )
        if m_gray.shape[2] != h or m_gray.shape[3] != w:
            m_gray = F.interpolate(m_gray, size=(h, w), mode="bicubic", align_corners=False, antialias=True)

        u_gray = micro_height[..., :3].mean(dim=-1, keepdim=True).permute(0, 3, 1, 2).to(dtype=torch.float32)
        hp = u_gray - _periodic_blur_bchw(u_gray, float(blur_sigma))
        fused = m_gray + float(micro_strength) * hp

        lo = fused.amin(dim=(1, 2, 3), keepdim=True)
        hi = fused.amax(dim=(1, 2, 3), keepdim=True)
        normed = 0.02 + 0.96 * (fused - lo) / (hi - lo).clamp(min=1e-6)
        out = normed.clamp(0.0, 1.0).repeat(1, 3, 1, 1)
        return (out.permute(0, 2, 3, 1).contiguous(),)


class NormalToHeightPeriodic:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "normal": ("IMAGE",),
                "micro_height": ("IMAGE",),
                "normal_weight": ("FLOAT", {"default": 0.55, "min": 0.0, "max": 1.0, "step": 0.05}),
                "low_freq_reg": ("FLOAT", {"default": 0.0004, "min": 0.0, "max": 0.05, "step": 0.0001}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "execute"
    CATEGORY = "image/pbr"

    def execute(
        self,
        normal: torch.Tensor,
        micro_height: torch.Tensor,
        normal_weight: float = 0.55,
        low_freq_reg: float = 0.0004,
    ):
        b, h, w, _ = micro_height.shape
        n_bchw = normal[..., :3].permute(0, 3, 1, 2).to(device=micro_height.device, dtype=torch.float32)
        if n_bchw.shape[2] != h or n_bchw.shape[3] != w:
            n_bchw = F.interpolate(n_bchw, size=(h, w), mode="bicubic", align_corners=False, antialias=True)

        n = n_bchw.permute(0, 2, 3, 1) * 2.0 - 1.0
        nz = n[..., 2].clamp(min=0.15)
        p = -n[..., 0] / nz
        q = n[..., 1] / nz

        wy = (2.0 * math.pi * torch.fft.fftfreq(h, device=p.device, dtype=torch.float32))[:, None]
        wx = (2.0 * math.pi * torch.fft.rfftfreq(w, device=p.device, dtype=torch.float32))[None, :]
        P = torch.fft.rfft2(p)
        Q = torch.fft.rfft2(q)
        H_hat = (-1j * wx * P - 1j * wy * Q) / (wx * wx + wy * wy + float(low_freq_reg))
        H_hat[..., 0, 0] = 0.0
        h_norm = torch.fft.irfft2(H_hat, s=(h, w))

        h_micro = micro_height[..., :3].to(dtype=torch.float32).mean(dim=-1)

        h_norm_z = (h_norm - h_norm.mean(dim=(1, 2), keepdim=True)) / h_norm.std(dim=(1, 2), keepdim=True).clamp(min=1e-6)
        h_micro_z = (h_micro - h_micro.mean(dim=(1, 2), keepdim=True)) / h_micro.std(dim=(1, 2), keepdim=True).clamp(min=1e-6)

        nw = float(normal_weight)
        fused = nw * h_norm_z + (1.0 - nw) * h_micro_z

        step = max(1, min(h, w) // 512)
        out_list = []
        for i in range(b):
            sub = fused[i, ::step, ::step].reshape(-1)
            q01 = torch.quantile(sub, 0.01)
            q99 = torch.quantile(sub, 0.99)
            normed = 0.02 + 0.96 * (fused[i] - q01) / (q99 - q01).clamp(min=1e-6)
            out_list.append(normed.clamp(0.0, 1.0).unsqueeze(-1).repeat(1, 1, 3))

        return (torch.stack(out_list, dim=0).contiguous(),)


class NormalMapFlipY:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "normal": ("IMAGE",),
                "flip_y": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "execute"
    CATEGORY = "image/pbr"

    def execute(self, normal: torch.Tensor, flip_y: bool = False):
        if not flip_y:
            return (normal,)
        out = normal.clone()
        out[..., 1] = (1.0 - out[..., 1]).clamp(0.0, 1.0)
        return (out,)


class ImageTilePreview2x2:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "output_size": ("INT", {"default": 1024, "min": 128, "max": 4096, "step": 64}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "execute"
    CATEGORY = "image/pbr"

    def execute(self, image: torch.Tensor, output_size: int = 1024):
        half = max(64, output_size // 2)
        bchw = image[..., :3].permute(0, 3, 1, 2)
        if bchw.shape[2] != half or bchw.shape[3] != half:
            if half < bchw.shape[2]:
                bchw = F.interpolate(bchw, size=(half, half), mode="area")
            else:
                bchw = F.interpolate(bchw, size=(half, half), mode="bicubic", align_corners=False, antialias=True)
        row = torch.cat([bchw, bchw], dim=3)
        grid = torch.cat([row, row], dim=2).clamp(0.0, 1.0)
        return (grid.permute(0, 2, 3, 1).contiguous(),)


def _refine_foreground_rgb(rgb_bchw: torch.Tensor, alpha_b1hw: torch.Tensor) -> torch.Tensor:
    """Two-pass GPU separable blur-fusion foreground estimator with 90px edge bleed."""
    _, _, h, w = rgb_bchw.shape
    r1 = max(15, int(round(90.0 * min(h, w) / 2048.0)) | 1)
    r2 = max(5, int(round(6.0 * min(h, w) / 2048.0)) | 1)
    fg1, bg1, _ = _fb_blur_fusion(rgb_bchw, rgb_bchw, rgb_bchw, alpha_b1hw, r1)
    fg2, _, ba2 = _fb_blur_fusion(rgb_bchw, fg1, bg1, alpha_b1hw, r2)
    return torch.where(ba2 > 1e-3, fg2, fg1).clamp(0.0, 1.0)


class BiRefNetMatting:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "model_dir": ("STRING", {"default": "BiRefNet_HR-matting"}),
                "infer_size": ("INT", {"default": 2048, "min": 512, "max": 2048, "step": 256}),
                "fg_refine": ("BOOLEAN", {"default": True}),
                "alpha_low_clip": ("FLOAT", {"default": 0.02, "min": 0.0, "max": 0.25, "step": 0.01}),
                "alpha_high_clip": ("FLOAT", {"default": 0.98, "min": 0.75, "max": 1.0, "step": 0.01}),
            }
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "MASK")
    RETURN_NAMES = ("rgba_image", "alpha_image", "alpha_mask")
    FUNCTION = "execute"
    CATEGORY = "image/pbr"

    def execute(
        self,
        image: torch.Tensor,
        model_dir: str = "BiRefNet_HR-matting",
        infer_size: int = 2048,
        fg_refine: bool = True,
        alpha_low_clip: float = 0.02,
        alpha_high_clip: float = 0.98,
    ):
        b, h, w, _ = image.shape
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        infer_dtype = torch.float16 if dev.type == "cuda" else torch.float32
        model = _load_birefnet_cpu(model_dir)

        mean = torch.tensor([0.485, 0.456, 0.406], device=dev, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=dev, dtype=torch.float32).view(1, 3, 1, 1)

        rgba_list = []
        alpha_list = []
        try:
            model.to(device=dev, dtype=infer_dtype)
            for i in range(b):
                rgb_bchw = (
                    image[i : i + 1, ..., :3]
                    .permute(0, 3, 1, 2)
                    .to(device=dev, dtype=torch.float32)
                    .clamp(0.0, 1.0)
                )
                resized = F.interpolate(rgb_bchw, size=(int(infer_size), int(infer_size)), mode="bilinear", align_corners=False)
                normed = ((resized - mean) / std).to(dtype=infer_dtype)

                with torch.inference_mode():
                    logits = model(normed)[-1]
                    pred = logits.float().sigmoid()

                alpha = F.interpolate(pred, size=(h, w), mode="bilinear", align_corners=False)
                denom = max(1e-5, float(alpha_high_clip) - float(alpha_low_clip))
                alpha = ((alpha - float(alpha_low_clip)) / denom).clamp(0.0, 1.0)

                fg_rgb = _refine_foreground_rgb(rgb_bchw, alpha) if fg_refine else rgb_bchw

                rgba = torch.cat([fg_rgb, alpha], dim=1).permute(0, 2, 3, 1).cpu().contiguous()
                alpha_hwc = alpha.repeat(1, 3, 1, 1).permute(0, 2, 3, 1).cpu().contiguous()
                rgba_list.append(rgba)
                alpha_list.append(alpha_hwc)
        finally:
            model.to("cpu")
            if dev.type == "cuda":
                torch.cuda.empty_cache()

        rgba_out = torch.cat(rgba_list, dim=0)
        alpha_img_out = torch.cat(alpha_list, dim=0)
        alpha_mask_out = rgba_out[..., 3].contiguous()
        return (rgba_out, alpha_img_out, alpha_mask_out)


class ApplyMasterAlphaAndBleed:
    """Apply an existing master alpha mask to a seasonal variant with edge-bleed foreground estimation."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "master_alpha_image": ("IMAGE",),
                "fg_refine": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "MASK")
    RETURN_NAMES = ("rgba_image", "alpha_image", "alpha_mask")
    FUNCTION = "execute"
    CATEGORY = "image/pbr"

    def execute(self, image: torch.Tensor, master_alpha_image: torch.Tensor, fg_refine: bool = True):
        b, h, w, _ = image.shape
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        alpha_src = master_alpha_image[..., :1].permute(0, 3, 1, 2).to(device=dev, dtype=torch.float32).clamp(0.0, 1.0)
        if alpha_src.shape[0] == 1 and b > 1:
            alpha_src = alpha_src.expand(b, -1, -1, -1)
        if alpha_src.shape[2] != h or alpha_src.shape[3] != w:
            alpha_src = F.interpolate(alpha_src, size=(h, w), mode="bilinear", align_corners=False)

        rgba_list = []
        alpha_list = []
        try:
            for i in range(b):
                rgb_bchw = (
                    image[i : i + 1, ..., :3]
                    .permute(0, 3, 1, 2)
                    .to(device=dev, dtype=torch.float32)
                    .clamp(0.0, 1.0)
                )
                a = alpha_src[i : i + 1]
                fg_rgb = _refine_foreground_rgb(rgb_bchw, a) if fg_refine else rgb_bchw
                rgba = torch.cat([fg_rgb, a], dim=1).permute(0, 2, 3, 1).cpu().contiguous()
                alpha_hwc = a.repeat(1, 3, 1, 1).permute(0, 2, 3, 1).cpu().contiguous()
                rgba_list.append(rgba)
                alpha_list.append(alpha_hwc)
        finally:
            if dev.type == "cuda":
                torch.cuda.empty_cache()

        rgba_out = torch.cat(rgba_list, dim=0)
        alpha_img_out = torch.cat(alpha_list, dim=0)
        alpha_mask_out = rgba_out[..., 3].contiguous()
        return (rgba_out, alpha_img_out, alpha_mask_out)


class IntersectCutoutWithMaster:
    """Intersect predicted damaged alpha with master alpha so damage stays inside master silhouette."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "rgba_image": ("IMAGE",),
                "alpha_image": ("IMAGE",),
                "alpha_mask": ("MASK",),
                "master_alpha_image": ("IMAGE",),
            }
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "MASK")
    RETURN_NAMES = ("rgba_image", "alpha_image", "alpha_mask")
    FUNCTION = "execute"
    CATEGORY = "image/pbr"

    def execute(
        self,
        rgba_image: torch.Tensor,
        alpha_image: torch.Tensor,
        alpha_mask: torch.Tensor,
        master_alpha_image: torch.Tensor,
    ):
        b, h, w, _ = rgba_image.shape
        dev = rgba_image.device
        a = alpha_mask.unsqueeze(0) if alpha_mask.ndim == 2 else alpha_mask
        a_b1hw = a.unsqueeze(1) if a.ndim == 3 else a[:, :1]
        a_b1hw = a_b1hw.to(device=dev, dtype=torch.float32).clamp(0.0, 1.0)
        if a_b1hw.shape[2] != h or a_b1hw.shape[3] != w:
            a_b1hw = F.interpolate(a_b1hw, size=(h, w), mode="bilinear", align_corners=False)

        m_b1hw = master_alpha_image[..., :1].permute(0, 3, 1, 2).to(device=dev, dtype=torch.float32).clamp(0.0, 1.0)
        if m_b1hw.shape[0] == 1 and b > 1:
            m_b1hw = m_b1hw.expand(b, -1, -1, -1)
        if m_b1hw.shape[2] != h or m_b1hw.shape[3] != w:
            m_b1hw = F.interpolate(m_b1hw, size=(h, w), mode="bilinear", align_corners=False)

        comb_b1hw = torch.minimum(a_b1hw, m_b1hw).clamp(0.0, 1.0)
        comb_mask = comb_b1hw[:, 0].contiguous()
        comb_img = comb_b1hw.repeat(1, 3, 1, 1).permute(0, 2, 3, 1).contiguous()
        out_rgba = rgba_image.clone()
        if out_rgba.shape[-1] >= 4:
            out_rgba[..., 3] = comb_mask
        else:
            out_rgba = torch.cat([out_rgba[..., :3], comb_b1hw.permute(0, 2, 3, 1)], dim=-1).contiguous()
        return (out_rgba, comb_img, comb_mask)


class MaskPBRMapsForCutout:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "normal": ("IMAGE",),
                "displacement": ("IMAGE",),
                "roughness": ("IMAGE",),
                "alpha_mask": ("MASK",),
                "edge_dilate_px": ("INT", {"default": 16, "min": 0, "max": 128, "step": 2}),
            }
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE")
    RETURN_NAMES = ("normal", "displacement", "roughness")
    FUNCTION = "execute"
    CATEGORY = "image/pbr"

    def execute(
        self,
        normal: torch.Tensor,
        displacement: torch.Tensor,
        roughness: torch.Tensor,
        alpha_mask: torch.Tensor,
        edge_dilate_px: int = 16,
    ):
        b, h, w, _ = normal.shape
        dev = normal.device

        if alpha_mask.ndim == 2:
            a_b1hw = alpha_mask.unsqueeze(0).unsqueeze(1)
        elif alpha_mask.ndim == 3:
            a_b1hw = alpha_mask.unsqueeze(1)
        else:
            a_b1hw = alpha_mask[:, :1]
        a_b1hw = a_b1hw.to(device=dev, dtype=torch.float32).clamp(0.0, 1.0)
        if a_b1hw.shape[0] == 1 and b > 1:
            a_b1hw = a_b1hw.expand(b, -1, -1, -1)
        if a_b1hw.shape[2] != h or a_b1hw.shape[3] != w:
            a_b1hw = F.interpolate(a_b1hw, size=(h, w), mode="bilinear", align_corners=False)

        pad = int(max(0, edge_dilate_px))
        if pad > 0:
            dilated = F.max_pool2d(a_b1hw, kernel_size=2 * pad + 1, stride=1, padding=pad)
            soft = _box_blur_sep(dilated, max(3, (pad // 2) | 1))
            dilated_alpha = torch.maximum(a_b1hw, soft).clamp(0.0, 1.0)
        else:
            dilated_alpha = a_b1hw

        # 1. Normal map (OpenGL +Y): blend to flat (0.5, 0.5, 1.0) outside dilated contour and re-normalize.
        n_bchw = normal[..., :3].permute(0, 3, 1, 2).to(dtype=torch.float32)
        flat_n = torch.tensor([0.5, 0.5, 1.0], device=dev, dtype=torch.float32).view(1, 3, 1, 1)
        n_blend = dilated_alpha * n_bchw + (1.0 - dilated_alpha) * flat_n
        n_vec = n_blend * 2.0 - 1.0
        n_vec = n_vec / torch.linalg.norm(n_vec, dim=1, keepdim=True).clamp(min=1e-6)
        n_out = (n_vec * 0.5 + 0.5).clamp(0.0, 1.0).permute(0, 2, 3, 1).contiguous()

        # 2. Displacement map: normalize using foreground quantiles so leaf veins span [0.08, 0.98] cleanly.
        d_b1hw = displacement[..., :3].permute(0, 3, 1, 2).mean(dim=1, keepdim=True).to(device=dev, dtype=torch.float32)
        if d_b1hw.shape[2] != h or d_b1hw.shape[3] != w:
            d_b1hw = F.interpolate(d_b1hw, size=(h, w), mode="bilinear", align_corners=False)

        step = max(1, min(h, w) // 512)
        fg_sub_mask = a_b1hw[:, 0, ::step, ::step] > 0.25
        d_out_list = []
        for i in range(b):
            d_sub = d_b1hw[i, 0, ::step, ::step]
            fg_vals = d_sub[fg_sub_mask[i]]
            if fg_vals.numel() < 32:
                fg_vals = d_sub.reshape(-1)
            q01 = torch.quantile(fg_vals, 0.01)
            q99 = torch.quantile(fg_vals, 0.99)
            normed = (0.08 + 0.90 * (d_b1hw[i, 0] - q01) / (q99 - q01).clamp(min=1e-6)).clamp(0.0, 1.0)
            masked_d = (normed * dilated_alpha[i, 0]).clamp(0.0, 1.0)
            d_out_list.append(masked_d.unsqueeze(-1).repeat(1, 1, 3))
        d_out = torch.stack(d_out_list, dim=0).contiguous()

        # 3. Roughness map: neutral 0.75 outside dilated contour.
        r_bchw = roughness[..., :3].permute(0, 3, 1, 2).to(device=dev, dtype=torch.float32)
        if r_bchw.shape[2] != h or r_bchw.shape[3] != w:
            r_bchw = F.interpolate(r_bchw, size=(h, w), mode="bilinear", align_corners=False)
        r_blend = (dilated_alpha * r_bchw + (1.0 - dilated_alpha) * 0.75).clamp(0.0, 1.0)
        r_out = r_blend.permute(0, 2, 3, 1).contiguous()

        return (n_out, d_out, r_out)


def _splitmix64(z: int) -> int:
    z = (z + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return z ^ (z >> 31)


def _smoothstep(e0: float, e1: float, x: torch.Tensor) -> torch.Tensor:
    t = ((x - e0) / max(1e-6, e1 - e0)).clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _normalize_mask_b1hw(mask: torch.Tensor, b: int, h: int, w: int, dev: torch.device) -> torch.Tensor:
    if mask.ndim == 2:
        a_b1hw = mask.unsqueeze(0).unsqueeze(1)
    elif mask.ndim == 3:
        a_b1hw = mask.unsqueeze(1)
    else:
        a_b1hw = mask[:, :1]
    a_b1hw = a_b1hw.to(device=dev, dtype=torch.float32).clamp(0.0, 1.0)
    if a_b1hw.shape[0] == 1 and b > 1:
        a_b1hw = a_b1hw.expand(b, -1, -1, -1)
    if a_b1hw.shape[2] != h or a_b1hw.shape[3] != w:
        a_b1hw = F.interpolate(a_b1hw, size=(h, w), mode="bilinear", align_corners=False)
    return a_b1hw


def _dilate_alpha_mask(a_b1hw: torch.Tensor, edge_dilate_px: int) -> torch.Tensor:
    pad = int(max(0, edge_dilate_px))
    if pad <= 0:
        return a_b1hw
    dilated = F.max_pool2d(a_b1hw, kernel_size=2 * pad + 1, stride=1, padding=pad)
    soft = _box_blur_sep(dilated, max(3, (pad // 2) | 1))
    return torch.maximum(a_b1hw, soft).clamp(0.0, 1.0)


class ToroidalSeamlessModelPatch:
    """Wrap diffusion model evaluation with per-step random toroidal latent translations."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "seed": ("INT", {"default": 42, "min": 0, "max": 2147483647}),
                "grid_snap": ("INT", {"default": 2, "min": 1, "max": 8}),
                "enabled": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "execute"
    CATEGORY = "image/pbr"

    def execute(self, model, seed: int = 42, grid_snap: int = 2, enabled: bool = True):
        m = model.clone()
        if not enabled:
            return (m,)

        base_seed = int(seed) & 0xFFFFFFFF
        snap = max(1, int(grid_snap))

        def _wrapper(apply_model, params):
            x = params["input"]
            t = params["timestep"]
            c = params["c"]
            if x.ndim != 4 or x.shape[2] < 8 or x.shape[3] < 8:
                return apply_model(x, t, **c)

            h, w = x.shape[2], x.shape[3]
            ny = max(1, h // snap)
            nx = max(1, w // snap)
            t_key = int(round(float(t.flatten()[0].item()) * 100000))
            hx = _splitmix64(base_seed ^ ((t_key * 0x9E3779B1) & 0xFFFFFFFFFFFFFFFF))
            hy = _splitmix64(hx ^ 0x517CC1B727220A95)
            dy = int(hy % ny) * snap
            dx = int(hx % nx) * snap

            x_rolled = torch.roll(x, shifts=(dy, dx), dims=(2, 3))
            c_call = dict(c)
            if (
                "c_concat" in c_call
                and isinstance(c_call["c_concat"], torch.Tensor)
                and c_call["c_concat"].ndim == 4
                and c_call["c_concat"].shape[2:] == (h, w)
            ):
                c_call["c_concat"] = torch.roll(c_call["c_concat"], shifts=(dy, dx), dims=(2, 3))

            out = apply_model(x_rolled, t, **c_call)
            return torch.roll(out, shifts=(-dy, -dx), dims=(2, 3))

        m.set_model_unet_function_wrapper(_wrapper)
        return (m,)


class CircularPadLatent:
    """Circularly pad a latent tensor spatially before VAE decoding for seamless border decode."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "samples": ("LATENT",),
                "pad": ("INT", {"default": 8, "min": 0, "max": 32, "step": 2}),
            }
        }

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "execute"
    CATEGORY = "image/pbr"

    def execute(self, samples: dict, pad: int = 8):
        p = int(max(0, pad))
        if p <= 0:
            return (samples,)
        out = samples.copy()
        out["samples"] = F.pad(samples["samples"], (p, p, p, p), mode="circular")
        return (out,)


class GenerateFoliageTranslucency:
    """Physically-grounded RGB foliage subsurface translucency map from albedo, vein height, and alpha."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "albedo": ("IMAGE",),
                "displacement": ("IMAGE",),
                "roughness": ("IMAGE",),
                "alpha_mask": ("MASK",),
                "strength": ("FLOAT", {"default": 0.78, "min": 0.0, "max": 1.5, "step": 0.02}),
                "vein_occlusion": ("FLOAT", {"default": 0.45, "min": 0.0, "max": 1.0, "step": 0.05}),
                "wood_suppression": ("FLOAT", {"default": 0.85, "min": 0.0, "max": 1.0, "step": 0.05}),
                "edge_dilate_px": ("INT", {"default": 16, "min": 0, "max": 128, "step": 2}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("translucency",)
    FUNCTION = "execute"
    CATEGORY = "image/pbr"

    def execute(
        self,
        albedo: torch.Tensor,
        displacement: torch.Tensor,
        roughness: torch.Tensor,
        alpha_mask: torch.Tensor,
        strength: float = 0.78,
        vein_occlusion: float = 0.45,
        wood_suppression: float = 0.85,
        edge_dilate_px: int = 16,
    ):
        b, h, w, _ = albedo.shape
        out_dev = albedo.device
        dev = torch.device("cuda") if torch.cuda.is_available() else out_dev

        rgb = albedo[..., :3].permute(0, 3, 1, 2).to(device=dev, dtype=torch.float32).clamp(0.0, 1.0)
        d_b1hw = displacement[..., :3].permute(0, 3, 1, 2).mean(dim=1, keepdim=True).to(device=dev, dtype=torch.float32)
        if d_b1hw.shape[0] == 1 and b > 1:
            d_b1hw = d_b1hw.expand(b, -1, -1, -1)
        if d_b1hw.shape[2] != h or d_b1hw.shape[3] != w:
            d_b1hw = F.interpolate(d_b1hw, size=(h, w), mode="bilinear", align_corners=False)

        _ = roughness
        a_b1hw = _normalize_mask_b1hw(alpha_mask, b, h, w, dev)

        r_c, g_c, b_c = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
        max_c = rgb.amax(dim=1, keepdim=True)
        min_c = rgb.amin(dim=1, keepdim=True)
        sat = (max_c - min_c) / (max_c + 1e-5)
        luma = 0.2126 * r_c + 0.7152 * g_c + 0.0722 * b_c

        foliage_green = ((g_c - 0.5 * (r_c + b_c)) / (max_c + 0.08)).clamp(0.0, 1.0)
        autumn_warm = (
            ((r_c - b_c) / (max_c + 0.08)).clamp(0.0, 1.0)
            * _smoothstep(0.58, 0.80, sat)
            * _smoothstep(0.14, 0.38, max_c)
        )
        petal_bright = torch.maximum(
            _smoothstep(0.62, 0.86, luma),
            (b_c - g_c).clamp(0.0, 1.0) * _smoothstep(0.30, 0.55, sat) * _smoothstep(0.25, 0.55, max_c),
        )
        lamina_score = (1.6 * foliage_green + 1.5 * autumn_warm + 0.90 * petal_bright).clamp(0.0, 1.0)
        lamina_score = _box_blur_sep(lamina_score, 5)

        ws = float(wood_suppression)
        tissue_trans = (1.0 - ws) * 0.25 + ws * lamina_score
        val_gate = torch.maximum(
            _smoothstep(0.05, 0.24, max_c),
            torch.maximum(0.35 * foliage_green, 0.45 * autumn_warm),
        )

        vein_blur_k = max(15, int(round(36.0 * min(h, w) / 2048.0)) | 1)
        d_blur = _box_blur_sep(d_b1hw, vein_blur_k)
        vein_hp = ((d_b1hw - d_blur) * 3.8).clamp(0.0, 1.0)
        vein_abs = ((d_b1hw - 0.58) / 0.42).clamp(0.0, 1.0)
        vein_thick = 0.65 * vein_hp + 0.35 * vein_abs
        thickness_atten = (1.0 - float(vein_occlusion) * vein_thick).clamp(0.22, 1.0)

        r_w = (r_c + 0.16 * foliage_green * g_c + 0.22 * autumn_warm).clamp(0.0, 1.0)
        g_w = (g_c * (1.0 + 0.12 * foliage_green) + 0.08 * autumn_warm).clamp(0.0, 1.0)
        b_w = (b_c * (1.0 - 0.30 * foliage_green)).clamp(0.0, 1.0)
        warm_rgb = torch.cat([r_w, g_w, b_w], dim=1).clamp(1e-5, 1.0).pow(0.82)

        trans_factor = (
            float(strength) * tissue_trans * thickness_atten * val_gate * (0.35 + 0.65 * max_c.pow(0.6))
        ).clamp(0.0, 1.0)
        trans_rgb = (warm_rgb * trans_factor).clamp(0.0, 1.0)

        dilated_alpha = _dilate_alpha_mask(a_b1hw, edge_dilate_px)
        trans_out = (trans_rgb * dilated_alpha).clamp(0.0, 1.0)
        return (trans_out.permute(0, 2, 3, 1).to(device=out_dev).contiguous(),)


NODE_CLASS_MAPPINGS = {
    "ImageRollHalf": ImageRollHalf,
    "SeamlessCrossMask": SeamlessCrossMask,
    "CircularPadImage": CircularPadImage,
    "CropBorderImage": CropBorderImage,
    "ImageResizeSquare": ImageResizeSquare,
    "NormalBlendMacroMicro": NormalBlendMacroMicro,
    "HeightBlendMacroMicro": HeightBlendMacroMicro,
    "NormalToHeightPeriodic": NormalToHeightPeriodic,
    "NormalMapFlipY": NormalMapFlipY,
    "ImageTilePreview2x2": ImageTilePreview2x2,
    "BiRefNetMatting": BiRefNetMatting,
    "ApplyMasterAlphaAndBleed": ApplyMasterAlphaAndBleed,
    "IntersectCutoutWithMaster": IntersectCutoutWithMaster,
    "MaskPBRMapsForCutout": MaskPBRMapsForCutout,
    "ToroidalSeamlessModelPatch": ToroidalSeamlessModelPatch,
    "CircularPadLatent": CircularPadLatent,
    "GenerateFoliageTranslucency": GenerateFoliageTranslucency,
    "AlbedoDetailPreserve": AlbedoDetailPreserve,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ImageRollHalf": "Image Roll Half (Seamless)",
    "SeamlessCrossMask": "Seamless Cross Mask",
    "CircularPadImage": "Circular Pad Image",
    "CropBorderImage": "Crop Border Image",
    "ImageResizeSquare": "Image Resize Square",
    "NormalBlendMacroMicro": "Normal Blend (Macro + Micro)",
    "HeightBlendMacroMicro": "Height Blend (Macro + Micro)",
    "NormalToHeightPeriodic": "Normal To Height (Periodic FFT)",
    "NormalMapFlipY": "Normal Map Flip Y",
    "ImageTilePreview2x2": "Image Tile Preview 2x2",
    "BiRefNetMatting": "BiRefNet HR Matting (Transparent Cutout)",
    "ApplyMasterAlphaAndBleed": "Apply Master Alpha + Edge Bleed",
    "IntersectCutoutWithMaster": "Intersect Cutout Alpha With Master",
    "MaskPBRMapsForCutout": "Mask PBR Maps For Cutout",
    "ToroidalSeamlessModelPatch": "Toroidal Seamless Model Patch",
    "CircularPadLatent": "Circular Pad Latent",
    "GenerateFoliageTranslucency": "Generate Foliage Translucency",
    "AlbedoDetailPreserve": "Albedo Detail Preserve (Native High-Freq)",
}
