@echo off
echo Dataset Augmentation Script
echo ==========================
echo.

REM Activate virtual environment
call env\Scripts\activate.bat

echo Current dataset distribution:
echo - Ambon: 14 images
echo - Bali: 20 images  
echo - Batak: 126 images
echo - Papua: 13 images
echo.
echo Target: 650 images per ethnic group
echo.

echo Choose augmentation method:
echo 1. Simple augmentation (OpenCV + PIL only)
echo 2. Advanced augmentation (requires albumentations)
echo 3. Exit
echo.

set /p choice="Enter your choice (1-3): "

if "%choice%"=="1" (
    echo.
    echo Running simple augmentation...
    python scripts\simple_augment_dataset.py --input-dir dataset\raw --output-dir dataset\raw_augmented --target-count 650
) else if "%choice%"=="2" (
    echo.
    echo Installing albumentations...
    pip install albumentations==1.3.1
    echo.
    echo Running advanced augmentation...
    python scripts\augment_raw_dataset.py --input-dir dataset\raw --output-dir dataset\raw_augmented --target-count 650
) else if "%choice%"=="3" (
    echo Exiting...
    exit /b 0
) else (
    echo Invalid choice. Please run the script again.
)

echo.
echo Augmentation completed!
echo Check the dataset\raw_augmented folder for results.
echo.

pause
