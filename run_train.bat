@echo off
chcp 65001 >nul
REM ============================================================
REM  TS-4 城市交通流量预测 —— 真实数据一键训练脚本 (Windows)
REM  用法：双击运行，或在 ts4_traffic 目录下执行 run_train.bat
REM ============================================================
setlocal
cd /d "%~dp0"

REM 自动查找 Python：优先项目内/上层虚拟环境，其次系统 python
set "PY="
if exist "..\.venv\Scripts\python.exe" set "PY=..\.venv\Scripts\python.exe"
if exist ".\.venv\Scripts\python.exe" set "PY=.\.venv\Scripts\python.exe"
if "%PY%"=="" (
    where python >nul 2>nul && set "PY=python"
)
if "%PY%"=="" (
    echo [错误] 未找到 Python，请先安装或创建虚拟环境。
    echo        参考 README.md 的“环境安装”部分。
    pause
    exit /b 1
)

echo [1/2] 确保真实数据已下载 ...
"%PY%" download_real_data.py PEMS04
if errorlevel 1 (
    echo [错误] 真实数据下载失败，请按提示手动提供文件。
    pause
    exit /b 1
)

echo [2/2] 开始真实数据训练（日志同时写入 outputs\logs\run_real.log）...
if not exist "outputs\logs" mkdir "outputs\logs"
"%PY%" -u run_experiments.py --dataset PEMS04 --n-detectors 32 2>&1 | powershell -NoProfile -Command "Tee-Object -FilePath 'outputs\logs\run_real.log'"

echo.
echo 训练完成。指标见 outputs\metrics.json，图表见 outputs\figures\。
pause
