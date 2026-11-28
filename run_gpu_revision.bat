@echo off
setlocal
cd /d "%~dp0"
if not exist results\revision mkdir results\revision
set "LOG=%~dp0results\revision\gpu_log.txt"
echo.
echo  DSP revision: GPU eksperimentlari ishlayapti. Bu oynani YOPMANG.
echo  Jarayon jurnali: %LOG%
echo.
echo ==== START %date% %time% >> "%LOG%"

rem ---- find a Python that has torch + CUDA ----
for %%R in ("%USERPROFILE%\miniconda3" "%USERPROFILE%\anaconda3") do (
  if exist "%%~R\Scripts\activate.bat" (
    for /d %%E in ("%%~R\envs\*" "%USERPROFILE%\.conda\envs\*") do (
      call "%%~R\Scripts\activate.bat" "%%~E" >nul 2>&1
      python -c "import torch,tqdm,numpy,sys;sys.exit(0 if torch.cuda.is_available() else 1)" >nul 2>&1 && (set "PYENV=%%~E" & goto :found)
    )
    call "%%~R\Scripts\activate.bat" >nul 2>&1
    python -c "import torch,tqdm,numpy,sys;sys.exit(0 if torch.cuda.is_available() else 1)" >nul 2>&1 && (set "PYENV=%%~R" & goto :found)
  )
)
python -c "import torch,tqdm,numpy,sys;sys.exit(0 if torch.cuda.is_available() else 1)" >nul 2>&1 && (set "PYENV=PATH" & goto :found)
echo ERROR: no Python with torch+CUDA found >> "%LOG%"
echo XATO: torch+CUDA o'rnatilgan Python topilmadi.
pause
exit /b 1

:found
echo Using environment: %PYENV% >> "%LOG%"
python -c "import torch,sys;print(sys.executable, torch.__version__, torch.cuda.get_device_name(0))" >> "%LOG%" 2>&1

rem keep the computer awake while plugged in (restore later in Power settings if wanted)
powercfg /change standby-timeout-ac 0 >nul 2>&1

if not exist extracted\test_legacy\build_info.json (
  echo [1/3] legacy Test dataset...
  python -u src\revision\build_legacy_dataset.py --split Test --verify 200 --workers 6 >> "%LOG%" 2>&1 || goto :fail
)
if not exist extracted\train_legacy\build_info.json (
  echo [2/3] legacy Train dataset...
  python -u src\revision\build_legacy_dataset.py --split Train --verify 200 --workers 6 >> "%LOG%" 2>&1 || goto :fail
)
echo [3/3] o'qitish (50 run, bir necha kun)...
for /l %%i in (1,1,3) do (
  python -u src\revision\run_revision.py --tier all --workers 4 >> "%LOG%" 2>&1 && goto :done
  echo ---- run_revision exited with error, retry %%i >> "%LOG%"
)
goto :fail

:done
echo ==== ALL DONE %date% %time% >> "%LOG%"
echo ==== v1 finished, starting v2 automatically >> "%LOG%"
echo v1 tugadi, v2 avtomatik boshlanmoqda...
call "%~dp0run_gpu_revision_v2.bat"
exit /b 0

:fail
echo ==== FAILED %date% %time% >> "%LOG%"
echo XATO yuz berdi, jurnalga qarang: %LOG%
pause
exit /b 1
