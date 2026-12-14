@echo off
chcp 65001 >nul
title AI_VFX_Pipeline_Suite 环境注册与依赖同步工具
cd /d "%~dp0"
set "SUITE_DIR=%~dp0"
if "%SUITE_DIR:~-1%"=="\" set "SUITE_DIR=%SUITE_DIR:~0,-1%"

echo =========================================================
echo     正在配置 AI_VFX_Pipeline_Suite 工作站环境...
echo =========================================================
echo.

if exist "python_embeded\python.exe" (
    echo ../../../matanyone2> "python_embeded\Lib\site-packages\matanyone2.pth"
    echo ../../../depth_pro/src> "python_embeded\Lib\site-packages\__editable__.depth_pro-0.1.pth"
    echo [1/3] 已写入便携 Python 相对模块路径: matanyone2 与 depth_pro

    echo [2/3] 正在校验便携 Python 依赖库...
    "python_embeded\python.exe" -c "import transformers, timm, einops, kornia, safetensors, huggingface_hub, hydra, iopath, omegaconf, scipy, imageio_ffmpeg, av, utils3d, matanyone2, depth_pro, cv2, tqdm" 2>nul
    if errorlevel 1 (
        echo       检测到部分依赖缺失，正在联网校验并补齐...
        "python_embeded\python.exe" -m pip install transformers timm einops kornia safetensors huggingface_hub hydra-core iopath omegaconf scipy imageio-ffmpeg av --upgrade-strategy only-if-needed -q
        "python_embeded\python.exe" -c "import utils3d" 2>nul
        if errorlevel 1 (
            echo       正在安装 CorridorKey 所需组件 utils3d...
            "python_embeded\python.exe" -m pip install --no-deps "git+https://github.com/EasternJournalist/utils3d.git@83bfa5bda008803f6521ce9547f94023b8afeddd" -q
        )
    ) else (
        echo       所有引擎核心依赖库已完备，跳过联网检查 (支持纯离线启动)。
    )
) else (
    echo [警告] 当前目录下未找到 python_embeded 文件夹！
    echo        请先从 GitHub Releases 下载运行环境分卷包并解压到当前目录。
)

setx LL_AI_SUITE_ROOT "%SUITE_DIR%" >nul
echo [3/3] 已成功注册系统环境变量 LL_AI_SUITE_ROOT = %SUITE_DIR%

echo.
echo =========================================================
echo [OK] 注册完成！全套 AI 引擎已与 Nuke / UE 管线建立自动连接！
echo =========================================================
pause
