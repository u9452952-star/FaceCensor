@echo off
cd /d "%~dp0"
.venv\Scripts\pyinstaller.exe ^
  --noconfirm ^
  --clean ^
  --onefile ^
  --noconsole ^
  --name FaceCensor ^
  --add-data "models\face_detection_yunet_2023mar.onnx;models" ^
  --collect-data customtkinter ^
  --collect-binaries imageio_ffmpeg ^
  --collect-binaries onnxruntime ^
  app.py
pause
