# -*- coding: utf-8 -*-
"""
AI_VFX_Pipeline_Suite 统一后端基础设施模块
- 环境变量清洗后的 PyTorch/CUDA DLL 预加载 & UTF-8 控制台输出保障
- 兼容 PNG/JPG/TIF/BMP/WEBP、线性 OpenEXR 与视频文件的帧加载
- 16-bit 无损灰度 PNG Alpha 写出（支持含中文路径，消除 8-bit 阶梯断层）
- BiRefNet_dynamic-matting (任意长宽比 32x 对齐，不压扁 16:9) -> BiRefNet_HR -> RVM 三级自动引导
- 多关键帧 Mask 解析与布尔合成 (auto / intersect / subtract / union / replace)
"""
import os
import re
import sys
import json
import ctypes
import shutil
import subprocess


def setup_runtime_env():
    """在导入 torch/cv2 前配置 UTF-8 输出、OpenEXR 支持与 Torch DLL 搜索路径"""
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

    py_root = os.path.dirname(os.path.abspath(sys.executable))
    torch_lib_dir = os.path.join(py_root, "Lib", "site-packages", "torch", "lib")
    if os.path.exists(torch_lib_dir):
        os.environ["PATH"] = torch_lib_dir + os.pathsep + py_root + os.pathsep + os.environ.get("PATH", "")
        if hasattr(os, "add_dll_directory"):
            try:
                os.add_dll_directory(torch_lib_dir)
                os.add_dll_directory(py_root)
            except Exception:
                pass
        for dll_name in ("vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll", "libiomp5md.dll", "c10.dll"):
            dll_path = os.path.join(torch_lib_dir, dll_name)
            if os.path.exists(dll_path):
                try:
                    ctypes.CDLL(os.path.normpath(dll_path))
                except Exception:
                    pass


setup_runtime_env()

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

SUITE_ROOT = os.path.dirname(os.path.abspath(__file__))
VALID_IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp", ".exr", ".sxr", ".dpx", ".cin")


def alexa_logc_to_linear(logc: np.ndarray) -> np.ndarray:
    """ARRI AlexaV3LogC (EI 800) 转 Scene-Linear，与 Nuke Colorspace 节点误差 < 1e-7"""
    x = np.asarray(logc, dtype=np.float32)
    above = (np.power(10.0, np.clip((x - 0.385537) / 0.247190, -10.0, 5.0)) - 0.052272) / 5.555556
    below = (x - 0.092809) / 5.367655
    return np.where(x > 0.1496582, above, below).astype(np.float32)


def read_image_float_rgb(fpath: str):
    """无损读取 8/16-bit PNG/TIF、10/16-bit DPX 及 float32 EXR，返回 (float32_rgb_hwc, is_exr)"""
    ext = os.path.splitext(fpath)[1].lower()
    if ext in (".dpx", ".cin"):
        try:
            import av
            with av.open(fpath) as container:
                frame = next(container.decode(video=0))
                arr = frame.to_ndarray(format="rgb48le").astype(np.float32) / 65535.0
                return arr, False
        except Exception:
            pass

    raw = cv2.imdecode(np.fromfile(fpath, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raw = cv2.imread(fpath, cv2.IMREAD_UNCHANGED)
    if raw is None:
        if ext in (".exr", ".sxr"):
            raise RuntimeError(f"无法读取 EXR 文件: {fpath}")
        pil_img = Image.open(fpath)
        if pil_img.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
            arr = np.array(pil_img, dtype=np.float32)
            scale = 65535.0 if arr.max() > 1.0 else 1.0
            arr = np.clip(arr / scale, 0.0, 1.0)
            return np.stack([arr, arr, arr], axis=-1), False
        return np.asarray(pil_img.convert("RGB"), dtype=np.float32) / 255.0, False

    if raw.dtype == np.uint8:
        arr = raw.astype(np.float32) / 255.0
    elif raw.dtype == np.uint16:
        arr = raw.astype(np.float32) / 65535.0
    else:
        arr = np.nan_to_num(raw.astype(np.float32, copy=False), nan=0.0, posinf=65504.0, neginf=0.0)

    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.shape[2] >= 3:
        arr = arr[:, :, :3][:, :, ::-1]  # BGR -> RGB
    return arr.astype(np.float32, copy=False), bool(ext in (".exr", ".sxr"))


def linear_to_srgb(linear: np.ndarray) -> np.ndarray:
    """将线性 RGB [0, inf) 转为 sRGB [0, 1] 供按标准 sRGB 训练的模型推理"""
    x = np.clip(linear.astype(np.float32, copy=False), 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(np.maximum(x, 1e-8), 1.0 / 2.4) - 0.055)


def link_or_copy(src_path: str, dst_path: str):
    """优先使用硬链接实现 0 拷贝/0 磁盘写秒级暂存，跨卷或不支持时回退至 copy2"""
    if os.path.exists(dst_path):
        try:
            os.remove(dst_path)
        except Exception:
            pass
    try:
        os.link(src_path, dst_path)
    except OSError:
        shutil.copy2(src_path, dst_path)


def collect_image_sequence(input_dir: str, seq_pattern: str = "", first_frame: int = 0, last_frame: int = 0):
    """扫描序列目录并返回 (sorted_filenames, seq_first_frame)，支持按源文件名模板与帧范围精准过滤"""
    if not os.path.isdir(input_dir):
        raise RuntimeError(f"输入目录不存在: {input_dir}")

    all_entries = [
        f for f in os.listdir(input_dir)
        if os.path.isfile(os.path.join(input_dir, f)) and f.lower().endswith(VALID_IMAGE_EXTS)
    ]
    if not all_entries:
        raise RuntimeError(f"未在目录中找到有效拆帧图片: {input_dir}")

    pat_base = os.path.basename(seq_pattern.strip()) if seq_pattern else ""
    candidates = all_entries
    pat_ext = os.path.splitext(pat_base)[1].lower() if pat_base else ""
    if pat_base and pat_ext in VALID_IMAGE_EXTS:
        ext_matched = [f for f in all_entries if os.path.splitext(f)[1].lower() == pat_ext]
        m_stem = re.match(r"^(.*?)(?:%0\d+d|#+|\d+)" + re.escape(pat_ext) + r"$", pat_base, re.IGNORECASE)
        if m_stem:
            stem = m_stem.group(1)
            stem_re = re.compile(r"^" + re.escape(stem) + r"(\d+)" + re.escape(pat_ext) + r"$", re.IGNORECASE)
            strict_matched = [f for f in ext_matched if stem_re.match(f)]
            candidates = strict_matched or ext_matched or all_entries
        else:
            exact = [f for f in ext_matched if f.lower() == pat_base.lower()]
            candidates = exact or ext_matched or all_entries

    def _frame_sort_key(fname: str):
        m = re.search(r"(\d+)\.[^.]+$", fname)
        return (0, int(m.group(1)), fname) if m else (1, 0, fname)

    candidates = sorted(candidates, key=_frame_sort_key)

    if first_frame > 0 or last_frame > 0:
        ranged = []
        for f in candidates:
            m = re.search(r"(\d+)\.[^.]+$", f)
            if m:
                fn = int(m.group(1))
                if (first_frame <= 0 or fn >= first_frame) and (last_frame <= 0 or fn <= last_frame):
                    ranged.append(f)
        if ranged:
            candidates = ranged

    m_first = re.search(r"(\d+)\.[^.]+$", candidates[0])
    seq_first_frame = int(m_first.group(1)) if m_first else 1001
    return candidates, seq_first_frame


def load_image_as_srgb_pil(fpath: str, input_colorspace: str = "auto") -> Image.Image:
    """读取单帧图像（支持 8/16-bit PNG/TIF、10/16-bit DPX、JPG、EXR 与直解 LogC）并转为 8-bit RGB sRGB PIL.Image"""
    raw, is_exr = read_image_float_rgb(fpath)
    cs = str(input_colorspace or "auto").strip().lower()
    if cs == "logc":
        linear = alexa_logc_to_linear(raw)
        srgb = np.round(np.clip(linear_to_srgb(linear), 0.0, 1.0) * 255.0).astype(np.uint8)
        return Image.fromarray(srgb, mode="RGB")
    if is_exr:
        srgb = np.round(np.clip(linear_to_srgb(raw), 0.0, 1.0) * 255.0).astype(np.uint8)
        return Image.fromarray(srgb, mode="RGB")
    u8 = np.round(np.clip(raw, 0.0, 1.0) * 255.0).astype(np.uint8)
    return Image.fromarray(u8, mode="RGB")


def load_image_for_vfm_guide(fpath: str, input_colorspace: str = "auto") -> Image.Image:
    """读取用于 AI 人物引导(BiRefNet/RVM)的 sRGB 图：对极暗线性画面自动做最高 2.5x 柔和提亮，绝不改主干数据"""
    raw, is_exr = read_image_float_rgb(fpath)
    cs = str(input_colorspace or "auto").strip().lower()
    if cs == "logc" or is_exr:
        linear = np.maximum(alexa_logc_to_linear(raw) if cs == "logc" else raw, 0.0)
        med = float(np.median(linear))
        if 0.002 < med < 0.06:
            linear = linear * min(2.5, 0.14 / med)
        srgb = np.round(np.clip(linear_to_srgb(linear), 0.0, 1.0) * 255.0).astype(np.uint8)
        return Image.fromarray(srgb, mode="RGB")
    u8 = np.round(np.clip(raw, 0.0, 1.0) * 255.0).astype(np.uint8)
    return Image.fromarray(u8, mode="RGB")


def load_mask_as_u8(mask_path: str, target_w: int, target_h: int) -> np.ndarray:
    """读取用户遮罩（兼容 8/16-bit PNG/TIF/JPG 与 EXR；智能选择有效 Alpha 或彩色遮罩通道）"""
    ext = os.path.splitext(mask_path)[1].lower()
    arr_u8 = None
    if ext in (".exr", ".sxr") and _HAS_OIIO:
        inp = oiio.ImageInput.open(mask_path)
        if inp:
            try:
                spec = inp.spec()
                pixels = inp.read_image("float")
            finally:
                inp.close()
            if pixels is not None:
                ch_names = [c.lower() for c in (spec.channelnames or [])]
                if "a" in ch_names:
                    a_idx = ch_names.index("a")
                    a_ch = np.clip(pixels[:, :, a_idx].astype(np.float32), 0.0, 1.0)
                    if float(a_ch.max() - a_ch.min()) > 1e-4 or spec.nchannels == 1:
                        arr_u8 = np.round(a_ch * 255.0).astype(np.uint8)
                if arr_u8 is None:
                    rgb_ch = pixels[:, :, :min(3, pixels.shape[2])] if pixels.ndim == 3 else pixels[:, :, None]
                    arr_u8 = np.round(np.clip(rgb_ch.max(axis=2), 0.0, 1.0) * 255.0).astype(np.uint8)

    if arr_u8 is None:
        arr = cv2.imdecode(np.fromfile(mask_path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if arr is None:
            arr = np.array(Image.open(mask_path).convert("L"))
        if arr.ndim == 3:
            if arr.shape[2] == 4:
                a_ch = arr[:, :, 3]
                # 若 RGBA 的 Alpha 通道全平(如 Nuke 写出全白 Alpha 或未携带 Alpha)，则改取 RGB 亮度最大值
                arr = a_ch if int(a_ch.max()) > int(a_ch.min()) else arr[:, :, :3].max(axis=2)
            elif arr.shape[2] >= 3:
                arr = arr[:, :, :3].max(axis=2)
            else:
                arr = arr[:, :, 0]
        if arr.dtype == np.uint16:
            arr_u8 = np.round(arr.astype(np.float32) / 65535.0 * 255.0).astype(np.uint8)
        elif arr.dtype in (np.float32, np.float64):
            arr_u8 = np.round(np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
        else:
            arr_u8 = arr.astype(np.uint8, copy=False)

    if arr_u8.shape[:2] != (target_h, target_w):
        arr_u8 = cv2.resize(arr_u8, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
    return arr_u8


def save_alpha_16bit_png(alpha_01: np.ndarray, out_path: str):
    """将 [0, 1] 浮点 Alpha 保存为 16-bit 无损灰度 PNG（抗暗部阶梯断层，兼容中文路径）"""
    alpha_u16 = np.round(np.clip(alpha_01.astype(np.float32, copy=False), 0.0, 1.0) * 65535.0).astype(np.uint16)
    ok, buf = cv2.imencode(".png", alpha_u16)
    if not ok:
        raise RuntimeError(f"PNG 编码失败: {out_path}")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    buf.tofile(out_path)


def save_image_rgb_png(pil_img: Image.Image, out_path: str):
    """无损写入 RGB PNG（兼容中文路径）"""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    pil_img.save(out_path, "PNG")


def compute_birefnet_infer_size(orig_w: int, orig_h: int, target_long_side: int = 2048,
                                dynamic_aspect: bool = True, max_cap: int = 2304):
    """
    计算 BiRefNet 推理分辨率：
    - dynamic_aspect=True 时按原图长宽比等比缩放到 target_long_side，并对齐 32 倍数（不压扁 16:9）
    - dynamic_aspect=False 时返回正方形 (target_long_side, target_long_side)
    """
    side = max(256, min(int(target_long_side), max_cap))
    if not dynamic_aspect:
        side = max(256, int(round(side / 32.0)) * 32)
        return side, side

    long_side = max(orig_w, orig_h, 1)
    scale = float(side) / float(long_side)
    new_w = max(256, min(max_cap, int(round((orig_w * scale) / 32.0)) * 32))
    new_h = max(256, min(max_cap, int(round((orig_h * scale) / 32.0)) * 32))
    return new_w, new_h


def get_best_birefnet_model_dir(prefer_dynamic: bool = True):
    """默认优先返回保持原比例不压扁宽屏画面的 BiRefNet_dynamic-matting，缺失或显式指定时回退 HR-matting"""
    hr_dir = os.path.join(SUITE_ROOT, "birefnet", "models", "BiRefNet_HR-matting")
    dyn_dir = os.path.join(SUITE_ROOT, "birefnet", "models", "BiRefNet_dynamic-matting")
    if prefer_dynamic:
        if os.path.exists(os.path.join(dyn_dir, "model.safetensors")):
            return dyn_dir, True, "BiRefNet_dynamic-matting"
        if os.path.exists(os.path.join(hr_dir, "model.safetensors")):
            return hr_dir, False, "BiRefNet_HR-matting"
    else:
        if os.path.exists(os.path.join(hr_dir, "model.safetensors")):
            return hr_dir, False, "BiRefNet_HR-matting"
        if os.path.exists(os.path.join(dyn_dir, "model.safetensors")):
            return dyn_dir, True, "BiRefNet_dynamic-matting"
    return None, False, ""


def load_birefnet_model(device: str, prefer_dynamic: bool = True):
    """加载本地最优 BiRefNet 模型，返回 (model, is_dynamic, label)"""
    model_dir, is_dynamic, label = get_best_birefnet_model_dir(prefer_dynamic=prefer_dynamic)
    if not model_dir:
        raise RuntimeError(
            "未检测到 BiRefNet 权重（BiRefNet_dynamic-matting 或 BiRefNet_HR-matting）"
        )
    from transformers import AutoModelForImageSegmentation
    torch.set_float32_matmul_precision("high")
    model = AutoModelForImageSegmentation.from_pretrained(
        model_dir, trust_remote_code=True, local_files_only=True
    ).to(device).eval()
    if device == "cuda":
        model.half()
    return model, is_dynamic, label


def infer_birefnet_alpha(model, pil_img: Image.Image, device: str, target_long_side: int = 2048,
                         is_dynamic: bool = True) -> np.ndarray:
    """对单张 sRGB PIL.Image 推理并返回与原图同尺寸的 [0, 1] float32 Alpha"""
    orig_w, orig_h = pil_img.size
    inf_w, inf_h = compute_birefnet_infer_size(orig_w, orig_h, target_long_side, dynamic_aspect=is_dynamic)
    tfm = transforms.Compose([
        transforms.Resize((inf_h, inf_w), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    inp_t = tfm(pil_img).unsqueeze(0).to(device)
    if device == "cuda":
        inp_t = inp_t.half()
    with torch.no_grad():
        pred = model(inp_t)[-1].sigmoid()[0, 0].detach().cpu().float().numpy()
    if pred.shape != (orig_h, orig_w):
        pred = cv2.resize(pred, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    return np.clip(pred, 0.0, 1.0).astype(np.float32)


def infer_birefnet_batch(model, pil_imgs: list, device: str, target_long_side: int = 896,
                         is_dynamic: bool = True, batch_size: int = 8) -> list:
    """批量推理同一分辨率序列图像，显着提升多帧人物 Hint 生成吞吐"""
    if not pil_imgs:
        return []
    orig_w, orig_h = pil_imgs[0].size
    inf_w, inf_h = compute_birefnet_infer_size(orig_w, orig_h, target_long_side, dynamic_aspect=is_dynamic)
    tfm = transforms.Compose([
        transforms.Resize((inf_h, inf_w), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    results = []
    bs = max(1, int(batch_size))
    for off in range(0, len(pil_imgs), bs):
        chunk = pil_imgs[off:off + bs]
        inp_t = torch.stack([tfm(im) for im in chunk]).to(device)
        if device == "cuda":
            inp_t = inp_t.half()
        with torch.no_grad():
            preds = model(inp_t)[-1].sigmoid()[:, 0].detach().cpu().float().numpy()
        for pred in preds:
            if pred.shape != (orig_h, orig_w):
                pred = cv2.resize(pred, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
            results.append(np.clip(pred, 0.0, 1.0).astype(np.float32))
    return results


def get_rvm_first_frame_mask(first_img_path: str, device: str, input_colorspace: str = "auto"):
    """【保底引擎】调用本地 RVM 提取引导帧人形基础遮罩，返回 (mask_u8, (w, h))"""
    rvm_dir = os.path.join(SUITE_ROOT, "rvm")
    rvm_ckpt = os.path.join(rvm_dir, "models", "rvm_resnet50.pth")
    if rvm_dir not in sys.path:
        sys.path.insert(0, rvm_dir)
    from model import MattingNetwork

    print(">> [引导] 正在使用 [RVM 保底引擎] 提取引导帧人形基础遮罩...")
    model = MattingNetwork("resnet50").to(device).eval()
    model.load_state_dict(torch.load(rvm_ckpt, map_location=device))

    img = load_image_for_vfm_guide(first_img_path, input_colorspace=input_colorspace)
    src_tensor = transforms.ToTensor()(img).unsqueeze(0).to(device)
    with torch.no_grad():
        _, pha, *_ = model(src_tensor, None, None, None, None, downsample_ratio=0.5)
    mask_np = ((pha[0, 0].cpu().numpy() > 0.20) * 255).astype(np.uint8)
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return mask_np, img.size


def get_best_auto_first_frame_alpha(first_img_path: str, device: str, target_long_side: int = 2048,
                                    prefer_dynamic: bool = True, input_colorspace: str = "auto"):
    """提取引导帧前景 [0, 1] 软遮罩（默认 BiRefNet_dynamic-matting 原比例），失败依次回退 RVM"""
    model_dir, is_dynamic, label = get_best_birefnet_model_dir(prefer_dynamic=prefer_dynamic)
    if not model_dir:
        mask_u8, sz = get_rvm_first_frame_mask(first_img_path, device, input_colorspace=input_colorspace)
        return (mask_u8.astype(np.float32) / 255.0), sz

    try:
        desc_mode = "动态原比例" if is_dynamic else "2K 方形精抠"
        print(f">> [引导] 正在使用 [{label}] ({target_long_side}px, {desc_mode}) 自动提取前景...")
        model, is_dyn, _ = load_birefnet_model(device, prefer_dynamic=prefer_dynamic)
        img = load_image_for_vfm_guide(first_img_path, input_colorspace=input_colorspace)
        alpha_01 = infer_birefnet_alpha(model, img, device, target_long_side=target_long_side, is_dynamic=is_dyn)
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
        return alpha_01, img.size
    except Exception as exc:
        print(f">> [提示] BiRefNet 引导发生异常 ({exc})，自动回退至 RVM 引擎...")
        mask_u8, sz = get_rvm_first_frame_mask(first_img_path, device, input_colorspace=input_colorspace)
        return (mask_u8.astype(np.float32) / 255.0), sz


def combine_mask_with_mode(base_alpha_01: np.ndarray, user_mask_u8: np.ndarray, mask_mode: str,
                           soft_preserve: bool = True) -> np.ndarray:
    """
    按 5 种布尔模式合成引导遮罩，返回 [0, 255] uint8：
    - soft_preserve=False 时按 > 0.25 (64/255) 生成纯净实心引导核心，避免微弱毛晕污染 MatAnyone2/SAM2
    - soft_preserve=True 时抑制 < 0.02 极弱背景底噪，保留真实半透明发丝过渡
    """
    cleaned = np.clip(base_alpha_01, 0.0, 1.0).astype(np.float32, copy=False)
    if soft_preserve:
        cleaned = np.where(cleaned >= 0.02, cleaned, 0.0)
        base_u8 = np.round(cleaned * 255.0).astype(np.uint8)
    else:
        base_u8 = ((cleaned > 0.25) * 255).astype(np.uint8)

    if user_mask_u8 is None or mask_mode == "auto":
        return base_u8

    u_bin = (user_mask_u8 > 127).astype(np.uint8) * 255
    if mask_mode == "intersect":
        return np.minimum(base_u8, user_mask_u8).astype(np.uint8)
    if mask_mode == "subtract":
        inv = (255 - user_mask_u8).astype(np.float32) / 255.0
        return np.round(base_u8.astype(np.float32) * inv).astype(np.uint8)
    if mask_mode == "union":
        return np.maximum(base_u8, u_bin).astype(np.uint8)
    if mask_mode in ("replace", "exact_replace"):
        return u_bin
    return base_u8


def build_guided_first_mask(first_img_path: str, user_mask_path: str, mask_mode: str,
                            guide_engine: str, save_mask_path: str, device: str,
                            guide_res: int = 2048, soft_preserve: bool = True,
                            prefer_dynamic: bool = True, input_colorspace: str = "auto") -> np.ndarray:
    """统一生成首帧引导遮罩并落盘保存用于排查"""
    has_user_mask = bool(user_mask_path and os.path.exists(user_mask_path))
    if mask_mode in ("replace", "exact_replace") and has_user_mask:
        img = load_image_as_srgb_pil(first_img_path, input_colorspace=input_colorspace)
        src_w, src_h = img.size
        u_np = load_mask_as_u8(user_mask_path, src_w, src_h)
        u_bin = ((u_np > 127) * 255).astype(np.uint8)
        save_image_rgb_png(Image.fromarray(u_bin, mode="L"), save_mask_path)
        lbl = "精确像素 Mask 引导" if mask_mode == "exact_replace" else "完全按 Nuke Roto 区域"
        print(f">> [引导模式] {lbl}")
        return u_bin

    if guide_engine == "rvm":
        base_u8, (src_w, src_h) = get_rvm_first_frame_mask(first_img_path, device, input_colorspace=input_colorspace)
        base_alpha_01 = base_u8.astype(np.float32) / 255.0
    else:
        base_alpha_01, (src_w, src_h) = get_best_auto_first_frame_alpha(
            first_img_path, device, target_long_side=guide_res, prefer_dynamic=prefer_dynamic,
            input_colorspace=input_colorspace
        )

    user_np = load_mask_as_u8(user_mask_path, src_w, src_h) if has_user_mask else None
    final_np = combine_mask_with_mode(base_alpha_01, user_np, mask_mode, soft_preserve=soft_preserve)
    mode_desc = {
        "auto": "全自动提取主体",
        "intersect": "只保留 Roto 圈内的主体 (交集)",
        "subtract": "从主体上挖掉 Roto 区域 (剔除)",
        "union": "主体 + Roto 模块区域 (合并)",
    }.get(mask_mode, mask_mode)
    print(f">> [引导模式] {mode_desc}")
    save_image_rgb_png(Image.fromarray(final_np, mode="L"), save_mask_path)
    return final_np


def find_first_nonempty_anchor(input_dir: str, all_files: list, device: str,
                               target_long_side: int = 1024, prefer_dynamic: bool = True,
                               input_colorspace: str = "auto", min_fg_pct: float = 0.5) -> int:
    """仅当默认首帧无人(前景占比过低)时，等距扫描并二分锁定首个主体入画帧索引"""
    n_total = len(all_files)
    if n_total <= 2:
        return 0
    try:
        model, is_dyn, label = load_birefnet_model(device, prefer_dynamic=prefer_dynamic)
    except Exception:
        return 0

    scan_res = min(int(target_long_side), 1024)
    step = max(1, n_total // 16)
    hit_idx = 0
    prev_empty_idx = 0
    try:
        for idx in range(step, n_total, step):
            pil_img = load_image_for_vfm_guide(os.path.join(input_dir, all_files[idx]), input_colorspace=input_colorspace)
            alpha_01 = infer_birefnet_alpha(model, pil_img, device, target_long_side=scan_res, is_dynamic=is_dyn)
            fg_pct = float((alpha_01 > 0.25).mean() * 100.0)
            if fg_pct >= min_fg_pct:
                hit_idx = idx
                break
            prev_empty_idx = idx

        # 若扫描到尾部步长外最后几帧仍未命中，补充探测倒数第一帧/中后段
        if hit_idx == 0 and prev_empty_idx < n_total - 1:
            pil_img = load_image_for_vfm_guide(os.path.join(input_dir, all_files[-1]), input_colorspace=input_colorspace)
            alpha_01 = infer_birefnet_alpha(model, pil_img, device, target_long_side=scan_res, is_dynamic=is_dyn)
            if float((alpha_01 > 0.25).mean() * 100.0) >= min_fg_pct:
                hit_idx = n_total - 1

        if hit_idx > 0 and hit_idx - prev_empty_idx > 1:
            lo, hi = prev_empty_idx + 1, hit_idx
            for _ in range(3):
                if hi - lo <= 1:
                    break
                mid = (lo + hi) // 2
                pil_img = load_image_for_vfm_guide(os.path.join(input_dir, all_files[mid]), input_colorspace=input_colorspace)
                alpha_01 = infer_birefnet_alpha(model, pil_img, device, target_long_side=scan_res, is_dynamic=is_dyn)
                if float((alpha_01 > 0.25).mean() * 100.0) >= min_fg_pct:
                    hi = mid
                else:
                    lo = mid + 1
            hit_idx = hi
    finally:
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    return hit_idx


def parse_extra_masks_by_frame_list(extra_masks_arg: str, target_w: int, target_h: int,
                                    frame_numbers: list) -> dict:
    """按任意顺序的帧号列表解析 --extra_masks，支持正向与反向序列段落映射"""
    if not extra_masks_arg or not frame_numbers:
        return {}
    raw_str = extra_masks_arg.strip().strip('"')
    if not raw_str:
        return {}
    if os.path.isfile(raw_str):
        with open(raw_str, "r", encoding="utf-8") as f:
            mapping = json.load(f)
    else:
        mapping = json.loads(raw_str)
    pos_map = {int(f_num): idx for idx, f_num in enumerate(frame_numbers)}
    result = {}
    for k_frame, m_path in (mapping or {}).items():
        try:
            f_num = int(k_frame)
        except Exception:
            continue
        if f_num in pos_map and m_path and os.path.exists(m_path):
            result[pos_map[f_num]] = load_mask_as_u8(m_path, target_w, target_h)
    return result


def parse_extra_masks(extra_masks_arg: str, target_w: int, target_h: int,
                      start_frame: int, num_frames: int) -> dict:
    """
    解析 --extra_masks（JSON 字符串或 JSON 文件路径: {"1025": "path.png", ...}），
    返回 {relative_frame_idx: mask_u8}
    """
    if not extra_masks_arg:
        return {}
    raw_str = extra_masks_arg.strip().strip('"')
    if not raw_str:
        return {}
    if os.path.isfile(raw_str):
        with open(raw_str, "r", encoding="utf-8") as f:
            mapping = json.load(f)
    else:
        mapping = json.loads(raw_str)

    result = {}
    for k_frame, m_path in (mapping or {}).items():
        try:
            f_num = int(k_frame)
        except Exception:
            continue
        rel_idx = f_num - start_frame
        if 0 <= rel_idx < num_frames and m_path and os.path.exists(m_path):
            result[rel_idx] = load_mask_as_u8(m_path, target_w, target_h)
    return result


def open_dir_in_explorer(output_dir: str):
    """优先调用 Shell os.startfile 激活目录，避免重复拉起大量独立 explorer.exe 驻留"""
    if os.name == "nt" and output_dir and os.path.exists(output_dir):
        norm_dir = os.path.normpath(output_dir)
        try:
            os.startfile(norm_dir)
        except Exception:
            try:
                subprocess.Popen(["explorer.exe", norm_dir])
            except Exception:
                pass


def cleanup_stale_temp_dirs(prefix: str = "ck2_work_", max_age_hours: float = 2.0):
    """自动清理异常中断残留的过期 temp 工作目录，防止长期占用系统盘空间"""
    import tempfile
    import time
    tmp_root = tempfile.gettempdir()
    cutoff = time.time() - float(max_age_hours) * 3600.0
    try:
        for name in os.listdir(tmp_root):
            if not name.startswith(prefix):
                continue
            full_p = os.path.join(tmp_root, name)
            if not os.path.isdir(full_p):
                continue
            try:
                if os.path.getmtime(full_p) < cutoff:
                    shutil.rmtree(full_p, ignore_errors=True)
            except Exception:
                pass
    except Exception:
        pass
