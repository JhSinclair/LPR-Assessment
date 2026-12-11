@echo off
REM One-time setup: creates the virtual environment, installs the pinned
REM dependencies and downloads the OCR model so later runs work offline.
cd /d "%~dp0"
python -m venv venv
call venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
echo Downloading the OCR model (about 5 MB)...
python -c "from fast_plate_ocr import LicensePlateRecognizer; LicensePlateRecognizer('cct-s-v2-global-model')"
echo.
echo Done. Run: python source_code\alpr.py sample_images
pause
