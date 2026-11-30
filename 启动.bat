@echo off
chcp 936 >nul
cd /d "%~dp0"
title ImgDupGuard
rem 本文件必须以 GBK(ANSI) 编码 + CRLF 换行保存，否则 cmd 会把行拆错

echo ============================================
echo   ImgDupGuard - 本地科研图片查重
echo ============================================
echo.

if exist ".venv\Scripts\python.exe" goto ready

echo [1/2] 首次运行，正在创建运行环境并安装依赖，约 1-3 分钟...
where python >nul 2>nul
if errorlevel 1 goto nopython
python -m venv .venv
if errorlevel 1 goto venvfail
".venv\Scripts\python.exe" -m pip install --upgrade pip >nul
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto pipfail

:ready
echo [1/2] 运行环境已就绪
echo [2/2] 正在启动服务，稍后会自动打开浏览器
echo       关闭此窗口即停止服务
echo.
".venv\Scripts\python.exe" app.py
echo.
echo 服务已退出。若上方有报错，请把内容发给我。
pause
exit /b 0

:nopython
echo.
echo 未找到 Python。请先安装 Python 3.10+ 并在安装时勾选 Add Python to PATH。
pause
exit /b 1

:venvfail
echo 创建运行环境失败。
pause
exit /b 1

:pipfail
echo.
echo 依赖安装失败，请检查网络后重新运行本文件。
pause
exit /b 1
