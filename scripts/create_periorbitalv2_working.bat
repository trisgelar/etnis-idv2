@echo off
echo Creating Periorbital v2 Dataset
echo ===============================
echo.

REM Activate virtual environment
call env\Scripts\activate.bat

echo This will create dataset_periorbitalv2 from:
echo 1. Compressed dataset: Ambon, Bali, Batak, Papua
echo 2. Paper dataset: Banjar, Bugis, Javanese, Malay, Sundanese
echo.

echo Checking input directories...
if not exist "dataset\raw_augmented_compressed" (
    echo ERROR: dataset\raw_augmented_compressed not found!
    pause
    exit /b 1
)

if not exist "dataset\dataset_holistik" (
    echo ERROR: dataset\dataset_holistik not found!
    pause
    exit /b 1
)

echo Input directories found!
echo.

echo Choose processing option:
echo 1. Process all groups (compressed + paper)
echo 2. Process only compressed groups (Ambon, Bali, Batak, Papua)
echo 3. Process only paper groups (Banjar, Bugis, Javanese, Malay, Sundanese)
echo 4. Test with one group first
echo 5. Exit
echo.

set /p choice="Enter your choice (1-5): "

if "%choice%"=="1" (
    echo.
    echo Processing all groups...
    echo.
    echo Step 1: Compressed dataset groups...
    python scripts\simple_periorbital_crop.py --input-dir dataset\raw_augmented_compressed --output-dir dataset\dataset_periorbitalv2 --ethnic-groups ambon bali batak papua --padding 20 > periorbital_log.txt 2>&1
    echo Step 1 completed. Check periorbital_log.txt for details.
    echo.
    echo Step 2: Paper dataset groups...
    python scripts\simple_periorbital_crop.py --input-dir dataset\dataset_holistik --output-dir dataset\dataset_periorbitalv2 --ethnic-groups Banjar Bugis Javanese Malay Sundanese --padding 20 --append > periorbital_log2.txt 2>&1
    echo Step 2 completed. Check periorbital_log2.txt for details.
) else if "%choice%"=="2" (
    echo.
    echo Processing compressed groups...
    python scripts\simple_periorbital_crop.py --input-dir dataset\raw_augmented_compressed --output-dir dataset\dataset_periorbitalv2 --ethnic-groups ambon bali batak papua --padding 20 > periorbital_log.txt 2>&1
    echo Completed. Check periorbital_log.txt for details.
) else if "%choice%"=="3" (
    echo.
    echo Processing paper groups...
    python scripts\simple_periorbital_crop.py --input-dir dataset\dataset_holistik --output-dir dataset\dataset_periorbitalv2 --ethnic-groups Banjar Bugis Javanese Malay Sundanese --padding 20 > periorbital_log.txt 2>&1
    echo Completed. Check periorbital_log.txt for details.
) else if "%choice%"=="4" (
    echo.
    echo Testing with Ambon group...
    python scripts\simple_periorbital_crop.py --input-dir dataset\raw_augmented_compressed --output-dir dataset\dataset_periorbitalv2_test --ethnic-groups ambon --padding 20 > test_log.txt 2>&1
    echo Test completed. Check test_log.txt for details.
) else if "%choice%"=="5" (
    echo Exiting...
    exit /b 0
) else (
    echo Invalid choice.
)

echo.
echo Checking results...
if exist "dataset\dataset_periorbitalv2" (
    echo.
    echo Final dataset structure:
    for /d %%i in (dataset\dataset_periorbitalv2\*) do (
        echo %%i:
        for /f %%j in ('dir /b "%%i" 2^>nul ^| find /c /v ""') do echo   Files: %%j
    )
) else (
    echo Output directory not found. Check log files for errors.
)

echo.
echo Processing completed!
echo Check the log files for detailed output.
echo.

pause
