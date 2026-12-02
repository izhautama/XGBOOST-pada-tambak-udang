@echo off
rem Sinkronkan program ke GitHub: ambil perubahan terbaru, catat perubahan lokal, lalu unggah.
rem Pemakaian: sinkron_github.bat "pesan perubahan"
cd /d "%~dp0"
set "PESAN=%~1"
if "%PESAN%"=="" set "PESAN=Perbarui program"
git pull --rebase origin main || (echo Pull gagal, selesaikan konflik dulu. & pause & exit /b 1)
git add -A
git diff --cached --quiet && (echo Tidak ada perubahan untuk dicatat.) || git commit -m "%PESAN%"
git push origin main
pause
