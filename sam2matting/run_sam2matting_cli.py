# -*- coding: utf-8 -*-
"""
SAM2Matting (ECCV 2026) 广义万物视频发丝级跟踪抠像执行器 (精度修复 + 多关键帧 + 无损序列升级版)
- 对齐官方 inference_video_sam2.py 的 -10/+10 logit 掩码输入与 (256, 256) 双线性采样
- 修复模式 5 (replace) 中位数点落入中空区域问题：采用 distanceTransform 实体内最深安全中心点
- 临时帧序列全程无损 .png（不再将 PNG/TIF 有损压缩成 JPEG）
- 首帧引导升级优先使用 BiRefNet_dynamic-matting，并支持多关键帧 --extra_masks、双向传播与 16-bit PNG 输出
"""
import os
import sys
import shutil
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
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm


def _to_official_logit_mask(mask_u8: np.ndarray, device: str, target_size: int = 256) -> torch.Tensor:
    """对齐官方 SAM2Matting 推理格式：低阈值保留边缘毛发 + (-10/+10) logit + 双线性缩放到 256/288"""
    m = (mask_u8.astype(np.float32) / 255.0 > 0.005).astype(np.float32) * 20.0 - 10.0
    m_t = torch.from_numpy(m)[None, None]
    m_t = F.interpolate(m_t, size=(target_size, target_size), mode="bilinear", align_corners=False)
    return m_t.to(device)


def _compute_safe_box_and_interior_point(mask_u8: np.ndarray):
    """计算包围盒与 100% 落在实体内部的提示点（避免 C 形或镂空物体中位数落空）"""
    bin_mask = (mask_u8 > 127).astype(np.uint8)
    ys, xs = np.where(bin_mask > 0)
    if len(xs) <= 10:
        return None, None, None
    box_xyxy = np.array([xs.min(), ys.min(), xs.max(), ys.max()], dtype=np.float32)
    dist = cv2.distanceTransform(bin_mask, cv2.DIST_L2, 5)
    cy, cx = np.unravel_index(np.argmax(dist), dist.shape)
    pts = np.array([[float(cx), float(cy)]], dtype=np.float32)
    lbls = np.array([1], dtype=np.int32)
    return box_xyxy, pts, lbls


def _stage_lossless_frames(input_dir: str, files: list, temp_frame_dir: str, input_colorspace: str = "auto"):
    if os.path.exists(temp_frame_dir):
        shutil.rmtree(temp_frame_dir, ignore_errors=True)
    os.makedirs(temp_frame_dir, exist_ok=True)
    need_decode = (str(input_colorspace or "auto").strip().lower() != "auto")
    for idx, fname in enumerate(files):
        src_p = os.path.join(input_dir, fname)
        ext = os.path.splitext(fname)[1].lower()
        if (not need_decode) and ext in (".jpg", ".jpeg"):
            sc.link_or_copy(src_p, os.path.join(temp_frame_dir, f"{idx:05d}.jpg"))
        elif (not need_decode) and ext == ".png":
            sc.link_or_copy(src_p, os.path.join(temp_frame_dir, f"{idx:05d}.png"))
        else:
            pil_img = sc.load_image_as_srgb_pil(src_p, input_colorspace=input_colorspace)
            pil_img.save(os.path.join(temp_frame_dir, f"{idx:05d}.png"), "PNG", compress_level=1)


@torch.inference_mode()
@torch.amp.autocast("cuda")
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="实拍拆帧图片序列文件夹")
    parser.add_argument("--output", required=True, help="输出文件夹路径")
    parser.add_argument("--mask", default="", help="Nuke 导出的引导帧 Roto 遮罩路径")
    parser.add_argument("--extra_masks", default="", help="额外关键帧 Roto 遮罩 JSON 或文件路径 ({帧号: 路径})")
    parser.add_argument("--mask_mode", default="auto", choices=["auto", "intersect", "subtract", "union", "replace", "exact_replace"])
    parser.add_argument("--guide_engine", default="birefnet", choices=["birefnet", "rvm"], help="引导引擎")
    parser.add_argument("--guide_res", type=int, default=2048, help="BiRefNet 自动引导长边精度")
    parser.add_argument("--variant", default="base_plus", choices=["base_plus", "tiny", "sam3"], help="SAM2Matting 权重规格")
    parser.add_argument("--prefix", default="sam2mat", help="输出文件名前缀")
    parser.add_argument("--seq_pattern", default="", help="可选：源文件名模板")
    parser.add_argument("--input_colorspace", default="auto", choices=["auto", "logc"], help="输入色彩空间 (auto=直读; logc=内存秒解ARRI LogC)")
    parser.add_argument("--first_frame", type=int, default=0, help="可选：起始帧过滤")
    parser.add_argument("--last_frame", type=int, default=0, help="可选：结束帧过滤")
    parser.add_argument("--start_at", type=int, default=0, help="从指定帧号开始往后重算补救")
    parser.add_argument("--bidirectional", action="store_true", help="配合 --start_at 从关键帧同时向前+向后双向传播")
    parser.add_argument("--guide_only", action="store_true", help="仅快速生成并保存首帧引导 Mask 供预览确认，不跑全序列传播")
    parser.add_argument("--no_open", action="store_true", help="跑完后不自动弹出输出文件夹")
    args = parser.parse_args()

    input_dir = args.input.strip().strip('"')
    output_dir = args.output.strip().strip('"')
    os.makedirs(output_dir, exist_ok=True)

    print("=================================================================")
    print("   SAM2Matting (ECCV 2026) 万物发丝级跟踪抠像引擎启动 (精修版)")
    print("=================================================================")
    print(f"• 输入序列目录: {input_dir}")
    print(f"• 输出目标目录: {output_dir}")
    print(f"• 模型架构规格: {args.variant}")

    all_files, seq_first_frame = sc.collect_image_sequence(
        input_dir, seq_pattern=args.seq_pattern, first_frame=args.first_frame, last_frame=args.last_frame
    )
    offset_idx = 0
    if args.start_at > seq_first_frame:
        offset_idx = min(args.start_at - seq_first_frame, len(all_files) - 1)

    use_full_range = bool(args.bidirectional and offset_idx > 0)
    files = all_files if use_full_range else all_files[offset_idx:]
    start_frame = seq_first_frame if use_full_range else (seq_first_frame + offset_idx)
    anchor_rel_idx = offset_idx if use_full_range else 0
    anchor_frame_num = seq_first_frame + offset_idx
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. 生成引导帧遮罩
    anchor_frame_path = os.path.join(input_dir, files[anchor_rel_idx])
    guided_mask_file = os.path.join(output_dir, f"_guided_frame_{anchor_frame_num}_mask.png")
    user_mask = args.mask.strip().strip('"') if args.mask else ""
    mask_np = sc.build_guided_first_mask(
        anchor_frame_path, user_mask, args.mask_mode, args.guide_engine,
        guided_mask_file, device, guide_res=args.guide_res, soft_preserve=False,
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
            use_full_range = True
            files = all_files
            start_frame = seq_first_frame
            anchor_rel_idx = offset_idx
            anchor_frame_num = seq_first_frame + offset_idx
            anchor_frame_path = os.path.join(input_dir, files[anchor_rel_idx])
            guided_mask_file = os.path.join(output_dir, f"_guided_frame_{anchor_frame_num}_mask.png")
            mask_np = sc.build_guided_first_mask(
                anchor_frame_path, "", "auto", args.guide_engine,
                guided_mask_file, device, guide_res=args.guide_res, soft_preserve=False,
                prefer_dynamic=True, input_colorspace=args.input_colorspace
            )
            fg_pct = float((mask_np > 127).mean() * 100.0)
            print(f">> [片头无人自动救场] 检测到片头第 {seq_first_frame} 帧无人，已自动锁定第 {anchor_frame_num} 帧为主体引导锚点并开启全片双向传播！")

    if offset_idx > 0:
        if use_full_range:
            print(f"• [双向全片传播] 引导锚点: 第 {anchor_frame_num} 帧，正向+反向覆盖完整序列 ({seq_first_frame}~{seq_first_frame + len(all_files) - 1})")
        else:
            print(f"• [局部补救模式] 保留 {seq_first_frame}~{anchor_frame_num - 1} 帧，仅从第 {anchor_frame_num} 帧开始往后重算！")

    print(f"• 引导帧 ({anchor_frame_num}) 遮罩前景占比: {fg_pct:.2f}% (若低于 0.2% 请改填人物入画帧号或检查 Roto)")
    if args.guide_only:
        preview_out = os.path.join(output_dir, f"{args.prefix}_alpha_{anchor_frame_num:04d}.png")
        sc.save_alpha_16bit_png(mask_np.astype(np.float32) / 255.0, preview_out)
        print(f">> [引导帧预览完成] 已导出第 {anchor_frame_num} 帧结果供 Nuke 预览: {preview_out}")
        if not args.no_open:
            sc.open_dir_in_explorer(output_dir)
        return

    extra_masks_map = sc.parse_extra_masks(
        args.extra_masks, src_w, src_h, start_frame, len(files)
    )
    if extra_masks_map:
        print(f"• [多关键帧提示] 已载入 {len(extra_masks_map)} 个辅助关键帧约束")

    if offset_idx == 0 or use_full_range:
        for old_f in os.listdir(output_dir):
            if old_f.startswith(f"{args.prefix}_alpha_"):
                try:
                    os.remove(os.path.join(output_dir, old_f))
                except Exception:
                    pass

    # 2. 构建预测器
    use_sam3 = False
    if args.variant == "sam3":
        sam3_ckpt = os.path.join(CURRENT_DIR, "checkpoints", "SAM2Matting-SAM3.pt")
        if os.path.exists(sam3_ckpt):
            use_sam3 = True
        else:
            print(f">> [提示] 未检测到 {sam3_ckpt}，自动回退至 SAM2.1-Base+...")

    if use_sam3:
        from sam3.model.sam3matting_video_predictor import build_sam3matting_video_predictor
        ckpt = torch.load(sam3_ckpt, map_location="cpu", weights_only=True)
        sd = ckpt["model"]
        remapped = {}
        for k, v in sd.items():
            if k.startswith("detector.backbone.vision_backbone."):
                remapped[k[len("detector."):]] = v
            elif k.startswith("tracker."):
                remapped[k[len("tracker."):]] = v
        predictor = build_sam3matting_video_predictor(checkpoint=None, device=device)
        predictor.load_state_dict(remapped, strict=False)
        mask_target_res = 288
        print(f">> [2/3] 已加载 SAM2Matting-SAM3 至 GPU ({device})")
    else:
        if args.variant == "tiny":
            ckpt_path = os.path.join(CURRENT_DIR, "checkpoints", "SAM2Matting-SAM2.1Tiny.pt")
            cfg_name = "configs/sam2matting-sam2.1tiny.yaml"
        else:
            ckpt_path = os.path.join(CURRENT_DIR, "checkpoints", "SAM2Matting-SAM2.1Base+.pt")
            cfg_name = "configs/sam2matting-sam2.1base+.yaml"

        if not os.path.exists(ckpt_path):
            raise RuntimeError(f"未找到模型权重: {ckpt_path}")

        print(f">> [2/3] 正在加载 SAM2Matting ({os.path.basename(ckpt_path)}) 至 GPU...")
        from sam2.build_sam import build_sam2matting_video_predictor
        predictor = build_sam2matting_video_predictor(cfg_name, ckpt_path, device=device)
        mask_target_res = 256

    # 3. 准备无损临时帧目录并传播
    temp_frame_dir = os.path.join(output_dir, "_temp_sam2_frames")
    _stage_lossless_frames(input_dir, files, temp_frame_dir, input_colorspace=args.input_colorspace)

    def _inject_prompt(inf_state, f_idx, m_u8):
        if args.mask_mode == "replace" and hasattr(predictor, "add_new_points_or_box"):
            box_xyxy, pts, lbls = _compute_safe_box_and_interior_point(m_u8)
            if box_xyxy is not None:
                predictor.add_new_points_or_box(
                    inference_state=inf_state,
                    frame_idx=f_idx,
                    obj_id=1,
                    points=pts,
                    labels=lbls,
                    box=box_xyxy,
                )
                return
        # 直接传全分辨率纯净二值遮罩，由 add_new_mask 原生 antialias 缩放到 1024x1024 避免 256 下采样糊掉发丝
        mask_bool_t = torch.from_numpy(m_u8 > 127).to(device)
        predictor.add_new_mask(
            inference_state=inf_state,
            frame_idx=f_idx,
            obj_id=1,
            mask=mask_bool_t,
        )

    try:
        print(f">> [3/3] 正在锁定边缘并传播 16-bit 发丝 Alpha (共 {len(files)} 帧)...")
        inference_state = predictor.init_state(video_path=temp_frame_dir)
        predictor.reset_state(inference_state)

        _inject_prompt(inference_state, anchor_rel_idx, mask_np)

        for ex_idx, ex_u8 in sorted(extra_masks_map.items()):
            if ex_idx == anchor_rel_idx:
                continue
            if args.mask_mode in ("intersect", "subtract", "union"):
                ex_fpath = os.path.join(input_dir, files[ex_idx])
                base_01, _ = sc.get_best_auto_first_frame_alpha(
                    ex_fpath, device, target_long_side=args.guide_res, input_colorspace=args.input_colorspace
                )
                ex_u8 = sc.combine_mask_with_mode(base_01, ex_u8, args.mask_mode, soft_preserve=False)
            _inject_prompt(inference_state, ex_idx, ex_u8)

        # 正向传播
        for out in tqdm(
            predictor.propagate_in_video(inference_state, start_frame_idx=anchor_rel_idx, reverse=False),
            total=len(files) - anchor_rel_idx,
            desc="SAM2Matting 正向进度",
            ascii=False,
        ):
            out_frame_idx, _, _, alpha, _ = out
            alpha_01 = np.asarray(alpha.detach().cpu() if torch.is_tensor(alpha) else alpha).squeeze().astype(np.float32).clip(0.0, 1.0)
            f_num = start_frame + int(out_frame_idx)
            alpha_out = os.path.join(output_dir, f"{args.prefix}_alpha_{f_num:04d}.png")
            sc.save_alpha_16bit_png(alpha_01, alpha_out)

        # 如开启双向传播且起始点非第 0 帧，反向传播补齐前段
        if use_full_range and anchor_rel_idx > 0:
            for out in tqdm(
                predictor.propagate_in_video(inference_state, start_frame_idx=anchor_rel_idx, reverse=True),
                total=anchor_rel_idx + 1,
                desc="SAM2Matting 反向进度",
                ascii=False,
            ):
                out_frame_idx, _, _, alpha, _ = out
                if int(out_frame_idx) == anchor_rel_idx:
                    continue
                alpha_01 = np.asarray(alpha.detach().cpu() if torch.is_tensor(alpha) else alpha).squeeze().astype(np.float32).clip(0.0, 1.0)
                f_num = start_frame + int(out_frame_idx)
                alpha_out = os.path.join(output_dir, f"{args.prefix}_alpha_{f_num:04d}.png")
                sc.save_alpha_16bit_png(alpha_01, alpha_out)
    finally:
        if os.path.exists(temp_frame_dir):
            shutil.rmtree(temp_frame_dir, ignore_errors=True)

    print("-----------------------------------------------------------------")
    print(f">> [OK] SAM2Matting 全部 {len(files)} 帧 16-bit 发丝 Alpha 输出完成: {output_dir}")
    print("-----------------------------------------------------------------")

    if not args.no_open:
        sc.open_dir_in_explorer(output_dir)


if __name__ == "__main__":
    main()
