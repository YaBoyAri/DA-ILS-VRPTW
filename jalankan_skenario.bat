@echo off
setlocal
rem ==================================================================
rem  Menjalankan Skenario 1, 2, dan 3 satu per satu (berurutan) agar
rem  waktu komputasi tiap instance tidak terpengaruh proses lain.
rem  Klik dua kali berkas ini, atau jalankan dari terminal di folder ini.
rem  Hasil disimpan di kode_final\hasil_s1, kode_inkremen2\hasil_s2,
rem  dan kode_final\hasil_s3.
rem ==================================================================
set "FINAL=%~dp0kode_final"
set "INK2=%~dp0kode_inkremen2"

python --version >nul 2>&1 || goto :no_python

echo [%date% %time%] Skenario 1: DA murni, seed 42
cd /d "%FINAL%"
python "run experiment.py" --method pure --seed 42 --n_seeds 1 --out_dir hasil_s1 || goto :gagal

echo [%date% %time%] Skenario 2: DA-ILS inkremen 2, seed 42
cd /d "%INK2%"
python "run experiment.py" --method ils --seed 42 --out_dir hasil_s2 || goto :gagal

echo [%date% %time%] Skenario 3: DA-ILS akhir, seed 42 sampai 46
cd /d "%FINAL%"
python "run experiment.py" --method ils --seed 42 --n_seeds 5 --out_dir hasil_s3 || goto :gagal

echo [%date% %time%] SELESAI.
goto :akhir

:no_python
echo Perintah python tidak dikenali. Jalankan berkas ini dari terminal PyCharm.
goto :akhir
:gagal
echo [%date% %time%] Terjadi kesalahan; lihat pesan di atas.
:akhir
pause
