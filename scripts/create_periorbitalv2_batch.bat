@echo off
echo Creating Periorbital v2 Dataset
echo ===============================
echo.

REM Activate virtual environment
call env\Scripts\activate.bat

echo This script will create dataset_periorbitalv2 from:
echo 1. Compressed augmented dataset (Ambon, Bali, Batak, Papua)
echo 2. Original paper dataset (Banjar, Bugis, Javanese, Malay, Sundanese)
echo.

echo Checking input directories...
if not exist "dataset\raw_augmented_compressed" (
    echo ERROR: dataset\raw_augmented_compressed not found!
    echo Please run the compression script first.
    pause
    exit /b 1
)

if not exist "dataset\dataset_holistik" (
    echo ERROR: dataset\dataset_holistik not found!
    echo Please ensure the paper dataset is available.
    pause
    exit /b 1
)

echo Input directories found!
echo.

echo Choose processing option:
echo 1. Process all groups (compressed + paper datasets)
echo 2. Process only compressed dataset groups
echo 3. Process only paper dataset groups
echo 4. Test with one group first
echo 5. Exit
echo.

set /p choice="Enter your choice (1-5): "

if "%choice%"=="1" (
    echo.
    echo Processing all groups...
    echo.
    echo Step 1: Processing compressed dataset groups...
    python scripts\crop_periorbital_regions.py --input-dir dataset\raw_augmented_compressed --output-dir dataset\dataset_periorbitalv2 --ethnic-groups ambon bali batak papua
    echo.
    echo Step 2: Processing paper dataset groups...
    python scripts\crop_periorbital_regions.py --input-dir dataset\dataset_holistik --output-dir dataset\dataset_periorbitalv2 --ethnic-groups Banjar Bugis Javanese Malay Sundanese
) else if "%choice%"=="2" (
    echo.
    echo Processing compressed dataset groups only...
    python scripts\crop_periorbital_regions.py --input-dir dataset\raw_augmented_compressed --output-dir dataset\dataset_periorbitalv2 --ethnic-groups ambon bali batak papua
) else if "%choice%"=="3" (
    echo.
    echo Processing paper dataset groups only...
    python scripts\crop_periorbital_regions.py --input-dir dataset\dataset_holistik --output-dir dataset\dataset_periorbitalv2 --ethnic-groups Banjar Bugis Javanese Malay Sundanese
) else if "%choice%"=="4" (
    echo.
    echo Testing with one group first...
    echo Choose test group:
    echo 1. Ambon (compressed)
    echo 2. Banjar (paper)
    echo.
    set /p test_choice="Enter choice (1-2): "
    if "%test_choice%"=="1" (
        python scripts\crop_periorbital_regions.py --input-dir dataset\raw_augmented_compressed --output-dir dataset\dataset_periorbitalv2 --ethnic-groups ambon
    ) else if "%test_choice%"=="2" (
        python scripts\crop_periorbital_regions.py --input-dir dataset\dataset_holistik --output-dir dataset\dataset_periorbitalv2 --ethnic-groups Banjar
    ) else (
        echo Invalid choice.
    )
) else if "%choice%"=="5" (
    echo Exiting...
    exit /b 0
) else (
    echo Invalid choice. Please run the script again.
)

echo.
echo Processing completed!
echo.

echo Verifying results...
echo Checking dataset_periorbitalv2 structure:
for /d %%i in (dataset\dataset_periorbitalv2\*) do (
    echo %%i:
    for /f %%j in ('dir /b "%%i" 2^>nul ^| find /c /v ""') do echo   Files: %%j
)

echo.
echo Periorbital v2 dataset creation completed!
echo Check the dataset\dataset_periorbitalv2 folder for results.
echo.

pause
