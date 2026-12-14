# -*- coding: utf-8 -*-
"""
CorridorKey 2.0 绿/蓝幕原生分辨率神经抠像执行器 (AI_VFX_Pipeline_Suite 管线集成版)
- 专攻绿幕/蓝幕影视级颜色解混：同时输出 16-bit 无损 Alpha PNG 与 Straight 线性 EXR 纯净前景 RGB
- 原生离线运行 (HF_HUB_OFFLINE=1)，自动使用 python_embeded 内置 imageio_ffmpeg
- 支持四种 Hint 策略：
  * first: 首帧自动由 BiRefNet_dynamic + Nuke Roto 生成引导 Hint，后续交由 CorridorKey 自动延续
  * full:  全序列每帧自动用 BiRefNet_dynamic (+ Roto 关键帧) 生成 Hint，彻底免疫穿帮灯架与路人干扰
  * none:  纯无提示全自动识别幕布主体
- 通过 ASCII 安全临时目录规避 OpenCV 中文路径报错，完好支持中文工作区路径与 --start_at 局部重算
"""
import os
import sys
import shutil
import tempfile
import argparse
from concurrent.futures import ThreadPoolExecutor

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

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
from pathlib import Path
from corridorkey.runtime import InferenceConfig, RuntimePaths, WriterConfig, load_model, run_inference, select_vram_profile
from corridorkey.video_io import ceil_to_multiple


def _resolve_ffmpeg_bin() -> str:
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and os.path.exists(exe):
            return exe
    except Exception:
        pass
    return "ffmpeg"


def _stage_ascii_input_frames(input_dir: str, files: list, dst_dir: str, input_colorspace: str = "auto"):
    """8 线程并行将源帧硬链接/拷贝到纯 ASCII 本地缓存，大幅提升网络 SMB 盘拉取速度"""
    os.makedirs(dst_dir, exist_ok=True)
    is_linear_exr = all(os.path.splitext(f)[1].lower() in (".exr", ".sxr") for f in files)
    passthrough_exts = (".exr", ".sxr", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".dpx", ".cin")

    def _stage_one(idx_fname):
        idx, fname = idx_fname
        src_p = os.path.join(input_dir, fname)
        ext = os.path.splitext(fname)[1].lower()
        if ext in passthrough_exts:
            sc.link_or_copy(src_p, os.path.join(dst_dir, f"{idx:06d}{ext}"))
        else:
            pil_img = sc.load_image_as_srgb_pil(src_p, input_colorspace=input_colorspace)
            pil_img.save(os.path.join(dst_dir, f"{idx:06d}.png"), "PNG", compress_level=1)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(_stage_one, enumerate(files)))
    return is_linear_exr


def _read_exr_float(path: str) -> np.ndarray:
    arr = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if arr is None:
        arr = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise RuntimeError(f"无法读取 EXR 输出: {path}")
    return arr


def _write_exr_unicode_safe(arr_bgr_f32: np.ndarray, out_path: str):
    """在支持中文路径的前提下写入 half-float ZIP 压缩 OpenEXR"""
    arr_h = np.clip(arr_bgr_f32.astype(np.float32, copy=False), -65504.0, 65504.0)
    params = [
        cv2.IMWRITE_EXR_TYPE, cv2.IMWRITE_EXR_TYPE_HALF,
        cv2.IMWRITE_EXR_COMPRESSION, cv2.IMWRITE_EXR_COMPRESSION_ZIP,
    ]
    ok, buf = cv2.imencode(".exr", arr_h, params)
    if not ok:
        raise RuntimeError(f"EXR 编码失败: {out_path}")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    buf.tofile(out_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="实拍拆帧图片序列文件夹")
    parser.add_argument("--output", required=True, help="输出文件夹路径")
    parser.add_argument("--mask", default="", help="Nuke 导出的引导帧 Roto 遮罩路径")
    parser.add_argument("--extra_masks", default="", help="额外关键帧 Roto 遮罩 JSON 或文件路径")
    parser.add_argument("--mask_mode", default="auto", choices=["auto", "intersect", "subtract", "union", "replace", "none"])
    parser.add_argument("--hint_seq_mode", default="first", choices=["first", "full", "none"],
                        help="first=首帧自动/Roto引导; full=全序列BiRefNet防穿帮引导; none=无提示全自动")
    parser.add_argument("--guide_engine", default="birefnet", choices=["birefnet", "rvm"])
    parser.add_argument("--guide_res", type=int, default=1536, help="BiRefNet 自动引导长边精度")
    parser.add_argument("--despill_strength", type=float, default=0.75, help="CorridorKey 内置去溢色参考强度 (0~1)")
    parser.add_argument("--frame_dir_linear", action="store_true", help="输入帧是否为线性空间 EXR")
    parser.add_argument("--input_colorspace", default="auto", choices=["auto", "logc"], help="输入色彩空间 (auto=直读; logc=内存秒解ARRI AlexaV3LogC转Linear)")
    parser.add_argument("--low_vram", action="store_true", help="显存不足时启用分块低显存模式")
    parser.add_argument("--alpha_only", action="store_true", help="仅输出 16-bit 发丝 Alpha PNG，跳过解混前景 EXR 生成以节省空间与写盘耗时")
    parser.add_argument("--prefix", default="ck2", help="输出文件名前缀")
    parser.add_argument("--seq_pattern", default="", help="可选：源文件名模板")
    parser.add_argument("--first_frame", type=int, default=0, help="可选：起始帧过滤")
    parser.add_argument("--last_frame", type=int, default=0, help="可选：结束帧过滤")
    parser.add_argument("--start_at", type=int, default=0, help="从指定帧号开始往后重算补救")
    parser.add_argument("--no_open", action="store_true", help="跑完后不自动弹出输出文件夹")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CorridorKey 2.0 需要 NVIDIA CUDA GPU 才能运行！")

    sc.cleanup_stale_temp_dirs("ck2_work_", max_age_hours=2.0)

    input_dir = args.input.strip().strip('"')
    output_dir = args.output.strip().strip('"')
    os.makedirs(output_dir, exist_ok=True)

    paths = RuntimePaths.from_package(Path(CURRENT_DIR))
    paths.validate()

    print("=================================================================")
    print("    CorridorKey 2.0 绿/蓝幕原生解混神经抠像引擎启动")
    print("=================================================================")
    print(f"• 输入序列目录: {input_dir}")
    print(f"• 输出目标目录: {output_dir}")
    print(f"• 引导策略: {args.hint_seq_mode} (布尔模式: {args.mask_mode})")

    all_files, seq_first_frame = sc.collect_image_sequence(
        input_dir, seq_pattern=args.seq_pattern, first_frame=args.first_frame, last_frame=args.last_frame
    )
    offset_idx = 0
    if args.start_at > seq_first_frame:
        offset_idx = min(args.start_at - seq_first_frame, len(all_files) - 1)
    files = all_files[offset_idx:]
    start_frame = seq_first_frame + offset_idx
    device = "cuda"

    print(f"• 输出内容: {'仅 16-bit 发丝 Alpha PNG (--alpha_only)' if args.alpha_only else '16-bit 发丝 Alpha PNG + 解混线性前景 EXR'}")
    if offset_idx == 0:
        for old_f in os.listdir(output_dir):
            if old_f.startswith(f"{args.prefix}_alpha_") or old_f.startswith(f"{args.prefix}_fg_"):
                try:
                    os.remove(os.path.join(output_dir, old_f))
                except Exception:
                    pass
    elif args.alpha_only:
        for old_f in os.listdir(output_dir):
            if old_f.startswith(f"{args.prefix}_fg_"):
                try:
                    os.remove(os.path.join(output_dir, old_f))
                except Exception:
                    pass
    else:
        print(f"• [局部补救模式] 保留 {seq_first_frame}~{start_frame - 1} 帧，从第 {start_frame} 帧开始往后重算")

    work_tmp = tempfile.mkdtemp(prefix="ck2_work_")
    try:
        ascii_in_dir = os.path.join(work_tmp, "in_frames")
        ascii_out_dir = os.path.join(work_tmp, "out_raw")
        ascii_hint_dir = os.path.join(work_tmp, "hint_frames")
        ck_tmp_dir = os.path.join(work_tmp, "ck_cache")
        os.makedirs(ascii_out_dir, exist_ok=True)

        detected_exr = _stage_ascii_input_frames(input_dir, files, ascii_in_dir, input_colorspace=args.input_colorspace)
        is_linear = bool(args.frame_dir_linear or detected_exr or args.input_colorspace == "logc")
        if args.input_colorspace == "logc":
            print("• [极速直解] 已启用内存 ARRI AlexaV3LogC -> Scene-Linear 解码 (0 Nuke代理导出)")

        first_pil = sc.load_image_as_srgb_pil(os.path.join(input_dir, files[0]), input_colorspace=args.input_colorspace)
        src_w, src_h = first_pil.size
        user_mask = args.mask.strip().strip('"') if args.mask else ""
        extra_masks_map = sc.parse_extra_masks(args.extra_masks, src_w, src_h, start_frame, len(files))

        # 若存在多关键帧 Roto 且模式为 first，自动升级为 full hint 序列以承载每一帧关键帧干预
        hint_seq_mode = args.hint_seq_mode
        if args.mask_mode == "none":
            hint_seq_mode = "none"
        elif extra_masks_map and hint_seq_mode == "first":
            hint_seq_mode = "full"

        initial_hint_path = None
        hint_video_path = None

        if hint_seq_mode == "first":
            guided_mask_file = os.path.join(output_dir, f"_guided_frame_{start_frame}_mask.png")
            mask_u8 = sc.build_guided_first_mask(
                os.path.join(input_dir, files[0]),
                user_mask, args.mask_mode, args.guide_engine,
                guided_mask_file, device, guide_res=args.guide_res, soft_preserve=True,
                prefer_dynamic=True, input_colorspace=args.input_colorspace
            )
            fg_ratio = float((mask_u8 > 64).mean())
            if args.mask_mode == "auto" and (int(mask_u8.max()) < 32 or fg_ratio < 0.002):
                print(f">> [警告] 首帧自动引导前景过少 ({fg_ratio:.4f})，自动回退为 CorridorKey 无引导原生解混(none)以防误删主体")
                hint_seq_mode = "none"
            else:
                ascii_hint_first = os.path.join(work_tmp, "hint_first.png")
                sc.save_image_rgb_png(Image.fromarray(mask_u8, mode="L"), ascii_hint_first)
                initial_hint_path = ascii_hint_first

        elif hint_seq_mode == "full":
            hint_res = min(int(args.guide_res), 1024)
            print(f">> [1/3] 正在批量生成全序列 AI 人物防穿帮引导 ({len(files)} 帧 @ {hint_res}px)...")
            os.makedirs(ascii_hint_dir, exist_ok=True)
            biref_model, is_dyn, _ = sc.load_birefnet_model(device, prefer_dynamic=True)
            user_first_u8 = sc.load_mask_as_u8(user_mask, src_w, src_h) if (user_mask and os.path.exists(user_mask)) else None
            staged_files = sorted(os.listdir(ascii_in_dir))
            save_futs = []
            batch_sz = 8
            try:
                with ThreadPoolExecutor(max_workers=4) as io_pool:
                    def _load_batch(off_idx):
                        sub_files = staged_files[off_idx:off_idx + batch_sz]
                        return list(io_pool.map(
                            lambda fn: sc.load_image_for_vfm_guide(os.path.join(ascii_in_dir, fn), input_colorspace=args.input_colorspace),
                            sub_files,
                        ))

                    next_fut = io_pool.submit(_load_batch, 0) if staged_files else None
                    for off in tqdm(range(0, len(staged_files), batch_sz), desc="批量生成人物 Hint", ascii=False):
                        pil_batch = next_fut.result()
                        if off + batch_sz < len(staged_files):
                            next_fut = io_pool.submit(_load_batch, off + batch_sz)
                        alpha_list = sc.infer_birefnet_batch(
                            biref_model, pil_batch, device, target_long_side=hint_res, is_dynamic=is_dyn, batch_size=len(pil_batch)
                        )
                        for rel_j, base_01 in enumerate(alpha_list):
                            idx = off + rel_j
                            u_mask_frame = extra_masks_map.get(idx, user_first_u8 if idx == 0 else None)
                            if args.mask_mode == "replace" and u_mask_frame is not None:
                                h_u8 = ((u_mask_frame > 127) * 255).astype(np.uint8)
                            else:
                                h_u8 = sc.combine_mask_with_mode(base_01, u_mask_frame, args.mask_mode, soft_preserve=True)
                            h_path = os.path.join(ascii_hint_dir, f"{idx:06d}.png")
                            save_futs.append(
                                io_pool.submit(lambda p, arr: Image.fromarray(arr, mode="L").save(p, "PNG", compress_level=1), h_path, h_u8)
                            )
                    for sf in save_futs:
                        sf.result()
                first_h = os.path.join(ascii_hint_dir, "000000.png")
                if os.path.exists(first_h):
                    shutil.copy2(first_h, os.path.join(output_dir, f"_guided_frame_{start_frame}_mask.png"))
            finally:
                del biref_model
                torch.cuda.empty_cache()
            hint_video_path = ascii_hint_dir

        print(">> [2/3] 正在加载 CorridorKey 2.0 主模型与基座特征网络至 GPU...")
        model = load_model(paths, device="cuda")

        # 计算安全显存窗口：保留适当冗余防同机 UE/Nuke 爆显存，同时优先跑高速 low_vram=False
        h_pad = ceil_to_multiple(src_h, 128)
        w_pad = ceil_to_multiple(src_w, 128)
        free_bytes, _ = torch.cuda.mem_get_info()
        raw_budget_gb = (free_bytes + torch.cuda.memory_reserved()) / (2**30)
        safe_budget_gb = max(4.0, raw_budget_gb - max(1.0, raw_budget_gb * 0.12))

        if args.low_vram:
            eff_chunk, eff_stride, eff_low_vram = 12, 8, True
            print(f"• [显存调度] 手动强制低显存模式: hann_chunk={eff_chunk}, hann_stride={eff_stride}, low_vram=True")
        else:
            s_chunk, s_stride, s_lv, s_est = select_vram_profile((h_pad, w_pad), len(files), safe_budget_gb)
            if (h_pad * w_pad / 1e6) >= 1.8 and s_chunk > 48:
                s_chunk, s_stride = 48, 36
            eff_chunk, eff_stride, eff_low_vram = s_chunk, s_stride, s_lv
            print(f"• [显存调度] 实时可用 {raw_budget_gb:.1f} GB (安全预算 {safe_budget_gb:.1f} GB, 预估峰值 {s_est:.1f} GB) -> "
                  f"hann_chunk={eff_chunk}, hann_stride={eff_stride}, low_vram={eff_low_vram}")

        is_auto_hint = (args.mask_mode == "auto")
        hint_q = 0.75 if is_auto_hint else 0.95
        carry_q = 0.85 if is_auto_hint else 0.95

        writer_cfg = WriterConfig(ffmpeg_bin=_resolve_ffmpeg_bin())
        infer_cfg = InferenceConfig(
            hann_chunk=eff_chunk,
            hann_stride=eff_stride,
            auto_vram=False,
            low_vram=eff_low_vram,
            carry_hint=True,
            hint_quality=hint_q,
            carry_hint_quality=carry_q,
            model_scale=1.0,
            outputs={"alpha"} if args.alpha_only else {"alpha", "fg"},
            temp_dir=Path(ck_tmp_dir),
            frame_dir_fps=25.0,
            frame_dir_linear=is_linear,
            frame_dir_colorspace=args.input_colorspace,
            despill_strength=float(args.despill_strength),
            output_format="exr",
            exr_dtype="half",
            direct_output_dir=output_dir,
            direct_prefix=args.prefix,
            direct_start_frame=start_frame,
            direct_alpha_png=True,
            writer_workers=6,
        )

        print(f">> [3/3] 正在原生分辨率高速解混推理与流式直写 ({src_w}x{src_h}, 共 {len(files)} 帧)...")
        try:
            run_inference(
                model,
                ascii_in_dir,
                ascii_out_dir,
                infer_cfg,
                writer_cfg,
                initial_hint_path=initial_hint_path,
                hint_video_path=hint_video_path,
            )
        except Exception as err:
            if (not infer_cfg.low_vram) and ("out of memory" in str(err).lower() or isinstance(err, torch.cuda.OutOfMemoryError)):
                print(">> [显存保护] 当前窗口显存不足，自动降级为 low_vram 分块重算...")
                torch.cuda.empty_cache()
                infer_cfg.auto_vram = False
                infer_cfg.low_vram = True
                infer_cfg.hann_chunk = 8
                infer_cfg.hann_stride = 6
                run_inference(
                    model,
                    ascii_in_dir,
                    ascii_out_dir,
                    infer_cfg,
                    writer_cfg,
                    initial_hint_path=initial_hint_path,
                    hint_video_path=hint_video_path,
                )
            else:
                raise

    finally:
        shutil.rmtree(work_tmp, ignore_errors=True)

    done_label = "16-bit 发丝 Alpha PNG 输出完成 (已跳过解混前景 EXR)" if args.alpha_only else "16-bit Alpha 与解混前景输出完成"
    print("-----------------------------------------------------------------")
    print(f">> [OK] CorridorKey 2.0 {done_label}: {output_dir}")
    print("-----------------------------------------------------------------")

    if not args.no_open:
        sc.open_dir_in_explorer(output_dir)


if __name__ == "__main__":
    main()
