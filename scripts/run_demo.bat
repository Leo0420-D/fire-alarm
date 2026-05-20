@echo off
echo ============================================
echo Fire Alarm - Live Demo
echo ============================================
echo Starting webcam fire detection...
echo Press 'q' to quit, 'p' to pause.
echo.

cd /d %~dp0..
python main.py --source 0

pause
