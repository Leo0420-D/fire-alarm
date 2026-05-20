@echo off
echo ============================================
echo Fire Alarm - Environment Setup
echo ============================================
echo.

echo [1/2] Upgrading pip...
python -m pip install --upgrade pip

echo.
echo [2/2] Installing dependencies...
pip install timm>=0.9.0 ultralytics>=8.0.0 opencv-python>=4.8.0 albumentations>=1.3.0 tensorboard>=2.13.0 requests>=2.28.0 plyer>=2.1.0 pandas>=2.0.0 pytest>=7.0.0

echo.
echo ============================================
echo Setup complete!
echo.
echo To verify installation, run:
echo   python -c "import torch; import timm; import cv2; import ultralytics; print('OK')"
echo ============================================
pause
