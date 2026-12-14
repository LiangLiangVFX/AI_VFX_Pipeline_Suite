# -*- coding: utf-8 -*-
"""
MatAnyone 2 (CVPR 2026) 拆帧序列抠像执行器 (BiRefNet_dynamic + 多关键帧 + 双向传播 + 16-bit Alpha 升级版)
- 首帧自动引导升级优先采用 BiRefNet_dynamic-matting (保持原画幅比例 2K，不丢失细碎发丝)
- 支持 --extra_masks 注入多帧 Roto 修正遮罩，解决长镜头遮挡或新道具入画跟丢问题
- 支持 --start_at 配合 --bidirectional 实现从关键帧向前+向后双向传播
- 兼容 PNG/JPG/TIF 与线性 EXR 输入，输出 16-bit 无损灰度 PNG Alpha
"""
import os
import sys
import argparse

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
SUITE_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
if SUITE_ROOT not in sys.path:
    sys.path.insert(0, SUITE_ROOT)
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

import suite_common as sc
import numpy as np
import cv2
import torch
from PIL import Image
from tqdm import tqdm


def gen_dilate(alpha: np.ndarray, kernel_size: int) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    fg_and_unknown = (alpha > 0).astype(np.float32)
    return (cv2.dilate(fg_and_unknown, kernel, iterations=1) * 255.0).astype(np.float32)


def gen_erosion(alpha: np.ndarray, kernel_size: int) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    fg = (alpha >= 250).astype(np.float32)
    return (cv2.erode(fg, kernel, iterations=1) * 255.0).astype(np.float32)


def _prepare_matanyone_mask_tensor(mask_np: np.ndarray, erode_k: int, dilate_k: int, device: str) -> torch.Tensor:
    mask_f = mask_np.astype(np.float32)
    if dilate_k > 0:
        mask_f = gen_dilate(mask_f, dilate_k)
    if erode_k > 0:
        mask_f = gen_erosion(mask_f, erode_k)
    return torch.from_numpy(mask_f).to(device)


@torch.inference_mode()
@torch.amp.autocast("cuda")
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="实拍拆帧图片序列文件夹")
    parser.add_argument("--output", required=True, help="输出文件夹路径")
    parser.add_argument("--mask", default="", help="Nuke 导出的引导帧 Roto 遮罩路径")
    parser.add_argument("--extra_masks", default="", help="额外关键帧 Roto 遮罩 JSON 或文件路径 ({帧号: 路径})")
    parser.add_argument("--mask_mode", default="auto", choices=["auto", "intersect", "subtract", "union", "replace", "exact_replace"])
    parser.add_argument("--guide_engine", default="birefnet", choices=["birefnet", "rvm"], help="首帧引导引擎")
    parser.add_argument("--guide_res", type=int, default=2048, help="BiRefNet 自动引导长边精度")
    parser.add_argument("--prefix", default="matanyone2", help="输出文件名前缀")
    parser.add_argument("--warmup", type=int, default=10, help="首帧发丝精修迭代次数")
    parser.add_argument("--erode_kernel", type=int, default=10)
    parser.add_argument("--dilate_kernel", type=int, default=10)
    parser.add_argument("--seq_pattern", default="", help="可选：源文件名模板")
    parser.add_argument("--input_colorspace", default="auto", choices=["auto", "logc"], help="输入色彩空间 (auto=直读; logc=内存秒解ARRI LogC)")
    parser.add_argument("--first_frame", type=int, default=0, help="可选：起始帧过滤")
    parser.add_argument("--last_frame", type=int, default=0, help="可选：结束帧过滤")
    parser.add_argument("--start_at", type=int, default=0, help="从指定帧号开始往后重算补救 (0代表从头跑全片)")
    parser.add_argument("--bidirectional", action="store_true", help="配合 --start_at 从关键帧同时向前+向后双向传播")
    parser.add_argument("--guide_only", action="store_true", help="仅快速生成并保存首帧引导 Mask 供预览确认，不跑全序列传播")
    parser.add_argument("--save_rgba", action="store_true", help="是否额外保存 RGBA 四通道图")
    parser.add_argument("--no_open", action="store_true", help="跑完后不自动弹出输出文件夹")
    args = parser.parse_args()

    input_dir = args.input.strip().strip('"')
    output_dir = args.output.strip().strip('"')
    os.makedirs(output_dir, exist_ok=True)

    print("=================================================================")
    print("      MatAnyone 2 (CVPR 2026) 发丝级AI抠像引擎启动 (增强版)")
    print("=================================================================")
    print(f"• 输入序列目录: {input_dir}")
    print(f"• 输出目标目录: {output_dir}")

    all_files, seq_first_frame = sc.collect_image_sequence(
        input_dir, seq_pattern=args.seq_pattern, first_frame=args.first_frame, last_frame=args.last_frame
    )
    offset_idx = 0
    if args.start_at > seq_first_frame:
        offset_idx = min(args.start_at - seq_first_frame, len(all_files) - 1)

    forward_files = all_files[offset_idx:]
    start_frame = seq_first_frame + offset_idx
    enable_bidirectional = bool(args.bidirectional)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. 生成引导帧遮罩 (支持 BiRefNet_dynamic 2K 原比例引导)
    first_frame_path = os.path.join(input_dir, forward_files[0])
    guided_mask_file = os.path.join(output_dir, f"_guided_frame_{start_frame}_mask.png")
    user_mask = args.mask.strip().strip('"') if args.mask else ""
    soft_preserve = False
    mask_np = sc.build_guided_first_mask(
        first_frame_path, user_mask, args.mask_mode, args.guide_engine,
        guided_mask_file, device, guide_res=args.guide_res, soft_preserve=soft_preserve,
        prefer_dynamic=True, input_colorspace=args.input_colorspace
    )
    src_h, src_w = mask_np.shape[:2]
    fg_pct = float((mask_np > 127).mean() * 100.0)

    # 智能片头无人防呆：仅在全自动模式、默认第1帧开抠且非仅预览模式下，若第1帧几乎完全没人 (<0.15%)，自动往后找人入画帧再双向补齐
    if args.mask_mode == "auto" and offset_idx == 0 and (not args.guide_only) and fg_pct < 0.15 and len(all_files) > 2:
        auto_idx = sc.find_first_nonempty_anchor(
            input_dir, all_files, device, target_long_side=args.guide_res,
            prefer_dynamic=True, input_colorspace=args.input_colorspace
        )
        if auto_idx > 0:
            offset_idx = auto_idx
            forward_files = all_files[offset_idx:]
            start_frame = seq_first_frame + offset_idx
            enable_bidirectional = True
            first_frame_path = os.path.join(input_dir, forward_files[0])
            guided_mask_file = os.path.join(output_dir, f"_guided_frame_{start_frame}_mask.png")
            mask_np = sc.build_guided_first_mask(
                first_frame_path, "", "auto", args.guide_engine,
                guided_mask_file, device, guide_res=args.guide_res, soft_preserve=soft_preserve,
                prefer_dynamic=True, input_colorspace=args.input_colorspace
            )
            fg_pct = float((mask_np > 127).mean() * 100.0)
            print(f">> [片头无人自动救场] 检测到片头第 {seq_first_frame} 帧无人，已自动锁定第 {start_frame} 帧为主体引导锚点并开启全片双向传播！")

    if offset_idx > 0:
        if enable_bidirectional:
            print(f"• [双向全片传播] 引导锚点: 第 {start_frame} 帧，正向至第 {seq_first_frame + len(all_files) - 1} 帧并反向补齐 {seq_first_frame}~{start_frame - 1} 帧")
        else:
            print(f"• [局部补救模式] 保留 {seq_first_frame}~{start_frame - 1} 帧，仅从第 {start_frame} 帧开始往后重算！")

    print(f"• 引导帧 ({start_frame}) 遮罩前景占比: {fg_pct:.2f}% (若低于 0.2% 请改填人物入画帧号或检查 Roto)")
    if args.guide_only:
        preview_out = os.path.join(output_dir, f"{args.prefix}_alpha_{start_frame:04d}.png")
        sc.save_alpha_16bit_png(mask_np.astype(np.float32) / 255.0, preview_out)
        print(f">> [引导帧预览完成] 已导出第 {start_frame} 帧结果供 Nuke 预览: {preview_out}")
        if not args.no_open:
            sc.open_dir_in_explorer(output_dir)
        return

    fwd_frame_nums = [start_frame + i for i in range(len(forward_files))]
    backward_files = list(reversed(all_files[: offset_idx + 1])) if (enable_bidirectional and offset_idx > 0) else []
    bwd_frame_nums = [start_frame - i for i in range(len(backward_files))] if backward_files else []

    extra_masks_fwd = sc.parse_extra_masks_by_frame_list(args.extra_masks, src_w, src_h, fwd_frame_nums)
    extra_masks_bwd = sc.parse_extra_masks_by_frame_list(args.extra_masks, src_w, src_h, bwd_frame_nums)
    if extra_masks_fwd or extra_masks_bwd:
        print(f"• [多关键帧提示] 已载入正向 {len(extra_masks_fwd)} 个 / 反向 {len(extra_masks_bwd)} 个修正关键帧")

    if offset_idx == 0 or enable_bidirectional:
        for old_f in os.listdir(output_dir):
            if old_f.startswith(f"{args.prefix}_alpha_") or old_f.startswith(f"{args.prefix}_rgba_"):
                try:
                    os.remove(os.path.join(output_dir, old_f))
                except Exception:
                    pass

    # 2. 加载 MatAnyone 2 模型
    ckpt_path = os.path.join(CURRENT_DIR, "pretrained_models", "matanyone2.pth")
    from matanyone2.utils.get_default_model import get_matanyone2_model
    from matanyone2.inference.inference_core import InferenceCore

    print(f">> [2/3] 正在加载 MatAnyone 2 模型权重至 GPU ({device})...")
    matanyone2_model = get_matanyone2_model(ckpt_path, device=device)

    def _run_pass(seq_files, frame_numbers, init_mask_np, extra_map, desc_label):
        processor = InferenceCore(matanyone2_model, cfg=matanyone2_model.cfg, device=device)
        mask_tensor = _prepare_matanyone_mask_tensor(
            init_mask_np, args.erode_kernel, args.dilate_kernel, device
        )
        objects = [1]
        warmup = max(1, int(args.warmup))
        inference_indices = [0] * warmup + list(range(len(seq_files)))

        for step_idx, frame_idx in enumerate(tqdm(inference_indices, desc=desc_label, ascii=False)):
            fpath = os.path.join(input_dir, seq_files[frame_idx])
            pil_img = sc.load_image_as_srgb_pil(fpath, input_colorspace=args.input_colorspace)
            np_rgb = np.array(pil_img)
            image_t = torch.from_numpy(np_rgb).permute(2, 0, 1).float().to(device) / 255.0

            if step_idx == 0:
                processor.step(image_t, mask_tensor, objects=objects)
                output_prob = processor.step(image_t, first_frame_pred=True)
            elif step_idx < warmup:
                output_prob = processor.step(image_t, first_frame_pred=True)
            elif frame_idx in extra_map:
                # 中途关键帧注入：将修正遮罩写回永久记忆后重新预测当前帧柔和发丝
                ex_u8 = extra_map[frame_idx]
                if args.mask_mode in ("intersect", "subtract", "union"):
                    base_01, _ = sc.get_best_auto_first_frame_alpha(
                        fpath, device, target_long_side=args.guide_res, input_colorspace=args.input_colorspace
                    )
                    ex_u8 = sc.combine_mask_with_mode(base_01, ex_u8, args.mask_mode, soft_preserve=soft_preserve)
                ex_t = _prepare_matanyone_mask_tensor(ex_u8, args.erode_kernel, args.dilate_kernel, device)
                processor.step(image_t, ex_t, objects=objects, force_permanent=True)
                output_prob = processor.step(image_t)
            else:
                output_prob = processor.step(image_t)

            if step_idx >= warmup:
                pha = processor.output_prob_to_mask(output_prob)
                pha_01 = pha.detach().cpu().float().numpy().clip(0.0, 1.0)
                f_num = frame_numbers[frame_idx]

                alpha_out = os.path.join(output_dir, f"{args.prefix}_alpha_{f_num:04d}.png")
                sc.save_alpha_16bit_png(pha_01, alpha_out)

                if args.save_rgba:
                    rgba_img = pil_img.copy()
                    alpha_u8 = Image.fromarray((pha_01 * 255.0).round().astype(np.uint8), mode="L")
                    rgba_img.putalpha(alpha_u8)
                    rgba_out = os.path.join(output_dir, f"{args.prefix}_rgba_{f_num:04d}.png")
                    rgba_img.save(rgba_out, "PNG")

    print(f">> [3/3] 开始发丝跟踪: 帧范围 {fwd_frame_nums[0]} ~ {fwd_frame_nums[-1]} (共 {len(forward_files)} 帧)...")
    _run_pass(forward_files, fwd_frame_nums, mask_np, extra_masks_fwd, "MatAnyone 2 正向跟踪")

    if backward_files:
        print(f">> [3/3] 开始反向补齐前方帧: 帧范围 {bwd_frame_nums[0]} -> {bwd_frame_nums[-1]} (共 {len(backward_files)} 帧)...")
        _run_pass(backward_files, bwd_frame_nums, mask_np, extra_masks_bwd, "MatAnyone 2 反向补齐")

    print("-----------------------------------------------------------------")
    print(f">> [OK] MatAnyone 2 16-bit 发丝 Alpha 输出完成: {output_dir}")
    print("-----------------------------------------------------------------")

    if not args.no_open:
        sc.open_dir_in_explorer(output_dir)


if __name__ == "__main__":
    main()
