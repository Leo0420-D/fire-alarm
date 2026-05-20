@echo off
cd /d %~dp0
echo.
echo   ======================================
echo      Fire Alarm — 拖拽检测网页
echo   ======================================
echo.
echo   正在启动，稍后浏览器会自动打开...
echo.
start http://127.0.0.1:5000
python app.py
pause
