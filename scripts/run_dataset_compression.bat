@echo off
echo Dataset Compression Script
echo ==========================
echo.

REM Activate virtual environment
call env\Scripts\activate.bat

echo Current augmented dataset size analysis:
echo.
echo Checking file sizes...
for /d %%i in (dataset\raw_augmented\*) do (
    echo %%i:
    dir /b "%%i\*.jpg" 2>nul | find /c /v "" >nul && (
        for /f %%j in ('dir /b "%%i\*.jpg" 2^>nul ^| find /c /v ""') do echo   JPG files: %%j
        for /f "tokens=3" %%k in ('dir "%%i\*.jpg" 2^>nul ^| findstr /C:"bytes"') do echo   JPG size: %%k bytes
    )
    dir /b "%%i\*.png" 2>nul | find /c /v "" >nul && (
        for /f %%j in ('dir /b "%%i\*.png" 2^>nul ^| find /c /v ""') do echo   PNG files: %%j
        for /f "tokens=3" %%k in ('dir "%%i\*.png" 2^>nul ^| findstr /C:"bytes"') do echo   PNG size: %%k bytes
    )
    echo.
)

echo Target: Match holistik dataset size (~17.6 KB per image)
echo.

echo Choose compression options:
echo 1. Standard compression (224x224, 75% quality, ~17.6 KB target)
echo 2. High quality compression (224x224, 85% quality, ~25 KB target)
echo 3. Custom compression (you specify parameters)
echo 4. Exit
echo.

set /p choice="Enter your choice (1-4): "

if "%choice%"=="1" (
    echo.
    echo Running standard compression...
    python scripts\resize_compress_dataset.py --input-dir dataset\raw_augmented --output-dir dataset\raw_augmented_compressed --target-size 224x224 --target-quality 75 --target-size-kb 17.6
) else if "%choice%"=="2" (
    echo.
    echo Running high quality compression...
    python scripts\resize_compress_dataset.py --input-dir dataset\raw_augmented --output-dir dataset\raw_augmented_compressed --target-size 224x224 --target-quality 85 --target-size-kb 25
) else if "%choice%"=="3" (
    echo.
    set /p target_size="Enter target size (e.g., 224x224): "
    set /p target_quality="Enter JPEG quality (0-100): "
    set /p target_size_kb="Enter target size per image in KB: "
    echo.
    echo Running custom compression...
    python scripts\resize_compress_dataset.py --input-dir dataset\raw_augmented --output-dir dataset\raw_augmented_compressed --target-size %target_size% --target-quality %target_quality% --target-size-kb %target_size_kb%
) else if "%choice%"=="4" (
    echo Exiting...
    exit /b 0
) else (
    echo Invalid choice. Please run the script again.
)

echo.
echo Compression completed!
echo Check the dataset\raw_augmented_compressed folder for results.
echo.

echo Verifying results...
for /d %%i in (dataset\raw_augmented_compressed\*) do (
    echo %%i:
    for /f %%j in ('dir /b "%%i\*.jpg" 2^>nul ^| find /c /v ""') do echo   Files: %%j
    for /f "tokens=3" %%k in ('dir "%%i\*.jpg" 2^>nul ^| findstr /C:"bytes"') do echo   Total size: %%k bytes
    echo.
)

pause
