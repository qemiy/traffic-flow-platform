@echo off
chcp 65001 >nul
REM ============================================================
REM  TS-4 城市交通流量预测 —— 飞桨(PaddlePaddle) 一键训练 (Windows)
REM  用法：双击运行，或在 ts4_traffic 目录下执行 run_paddle.bat
REM ============================================================
setlocal
cd /d "%~dp0"

set "PY="
if exist "..\.venv\Scripts\python.exe" set "PY=..\.venv\Scripts\python.exe"
if exist ".\.venv\Scripts\python.exe" set "PY=.\.venv\Scripts\python.exe"
if "%PY%"=="" (
    where python >nul 2>nul && set "PY=python"
)
if "%PY%"=="" (
    echo [错误] 未找到 Python，请先安装或创建虚拟环境（见 README.md）。
    pause
    exit /b 1
)

REM 检查飞桨是否已安装
"%PY%" -c "import paddle" >nul 2>nul
if errorlevel 1 (
    echo [提示] 未检测到飞桨，正在安装 paddlepaddle ...
    "%PY%" -m pip install paddlepaddle -i https://pypi.tuna.tsinghua.edu.cn/simple
    if errorlevel 1 (
        echo [错误] 飞桨安装失败，请手动执行：pip install paddlepaddle
        pause
        exit /b 1
    )
)

echo [1/2] 确保真实数据已下载 ...
"%PY%" download_real_data.py PEMS04
if errorlevel 1 (
    echo [错误] 真实数据下载失败，请按提示手动提供文件。
    pause
    exit /b 1
)

echo [2/2] 开始飞桨真实数据训练（日志写入 outputs_paddle\logs\run_paddle.log）...
if not exist "outputs_paddle\logs" mkdir "outputs_paddle\logs"
"%PY%" -u run_experiments_paddle.py --dataset PEMS04 --n-detectors 32 2>&1 | powershell -NoProfile -Command "Tee-Object -FilePath 'outputs_paddle\logs\run_paddle.log'"

echo.
echo 飞桨训练完成。指标见 outputs_paddle\metrics_paddle.json，图表见 outputs_paddle\figures\。
echo 与 PyTorch 版对照：outputs\metrics.json
pause
