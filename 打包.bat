@echo off
chcp 936 >nul
cd /d "%~dp0"
title 打包 ImgDupGuard

echo ============================================
echo   打包成免安装版本（别人不用装 Python）
echo ============================================
echo.

if not exist ".venv\Scripts\python.exe" goto novenv

echo [1/3] 安装打包工具...
".venv\Scripts\python.exe" -m pip install -q pyinstaller

echo [2/3] 正在打包，约 1-3 分钟...
".venv\Scripts\python.exe" -m PyInstaller --noconfirm --clean --onedir --name ImgDupGuard ^
  --add-data "web;web" --collect-submodules uvicorn ^
  --hidden-import uvicorn.logging --hidden-import uvicorn.loops.auto ^
  --hidden-import uvicorn.protocols.http.auto ^
  --hidden-import uvicorn.protocols.websockets.auto ^
  --hidden-import uvicorn.lifespan.on run_app.py
if errorlevel 1 goto buildfail

echo [3/3] 组装发布目录...
if exist release rmdir /s /q release
mkdir release
xcopy /e /i /q dist\ImgDupGuard release\ImgDupGuard >nul
if exist packaging\使用说明.txt copy /y packaging\使用说明.txt release\ImgDupGuard\使用说明.txt >nul

echo.
echo 打包完成：release\ImgDupGuard\  （整个文件夹拷给别人即可）
echo 如需压缩包，用压缩软件把 release\ImgDupGuard 压成 zip。
echo.
pause
exit /b 0

:novenv
echo 未找到 .venv，请先双击 启动.bat 完成依赖安装。
pause
exit /b 1

:buildfail
echo.
echo 打包失败，请查看上方日志。
pause
exit /b 1
