@echo off
rem Klik dua kali untuk membuka aplikasi web prediksi WSD di browser.
rem Tutup jendela ini (atau tekan Ctrl+C) untuk menghentikan aplikasi.
title Aplikasi Prediksi WSD
cd /d "%~dp0"

set "PY=%USERPROFILE%\.venvs\wsd-paper\Scripts\python.exe"
if not exist "%PY%" (
    echo Python lingkungan proyek tidak ditemukan: %PY%
    echo Buat dulu sesuai bagian "Cara menjalankan" di README.md.
    pause
    exit /b 1
)

if not exist "model\model_wsd.joblib" (
    echo Model belum ada. Melatih model final terlebih dahulu...
    "%PY%" main.py latih || (pause & exit /b 1)
)

echo Membuka aplikasi di http://localhost:8501 ...
"%PY%" -m streamlit run Beranda.py
pause
