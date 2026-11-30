@echo off
chcp 65001 >nul
REM ============================================================
REM  TS-4 城市交通流量预测 —— 一键启动 Streamlit 交互 Demo (Windows)
REM  用法：双击运行，或在 ts4_traffic 目录下执行 run_demo.bat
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

REM 检查当前 Python 是否真的可执行，并确认 Demo 依赖已经安装
"%PY%" -c "import streamlit" >nul 2>nul
if errorlevel 1 (
    echo [错误] Python 或 Streamlit 无法使用，当前虚拟环境可能已损坏。
    echo        请按 README.md 的“环境安装”部分重新创建虚拟环境。
    pause
    exit /b 1
)

REM 若权重不存在，先提示用户完成训练
if not exist "outputs\checkpoints\gru.pt" (
    echo [提示] 尚未检测到模型权重，将先尝试下载真实数据并训练 ...
    call "%~dp0run_train.bat"
    if errorlevel 1 exit /b 1
)

echo 正在启动 Streamlit Demo（本机浏览器）...
echo 若浏览器没有自动打开，请访问 http://127.0.0.1:8501
"%PY%" -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --server.headless false --browser.gatherUsageStats false
if errorlevel 1 (
    echo.
    echo [错误] Demo 启动失败，请查看上方错误信息。
)

pause
