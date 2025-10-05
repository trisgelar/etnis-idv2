@echo off
echo Hierarchical Ethnic Classification
echo ==================================
echo.

REM Activate virtual environment
call env\Scripts\activate.bat

echo This script will run hierarchical ethnic classification on dataset_periorbitalv2
echo.
echo Classification levels:
echo 1. 9 Ethnic Groups (fine-grained)
echo 2. 3 Indonesian Regions (coarse-grained)
echo.
echo Ethnic to Region Mapping:
echo - Indonesia Barat (West): Batak, Sundanese, Javanese
echo - Indonesia Tengah (Central): Bali, Banjar, Malay
echo - Indonesia Timur (East): Bugis, Ambon, Papua
echo.

echo Checking dataset...
if not exist "dataset\dataset_periorbitalv2" (
    echo ERROR: dataset\dataset_periorbitalv2 not found!
    echo Please run the periorbital cropping script first.
    pause
    exit /b 1
)

echo Dataset found!
echo.

echo Choose processing option:
echo 1. Run full hierarchical classification pipeline
echo 2. Test with verbose output
echo 3. Run with custom output directory
echo 4. Exit
echo.

set /p choice="Enter your choice (1-4): "

if "%choice%"=="1" (
    echo.
    echo Running full hierarchical classification pipeline...
    python tests\solid\test_hierarchical_ethnic_classification.py --dataset-path dataset\dataset_periorbitalv2 --output-dir logs\hierarchical_classification
) else if "%choice%"=="2" (
    echo.
    echo Running with verbose output...
    python tests\solid\test_hierarchical_ethnic_classification.py --dataset-path dataset\dataset_periorbitalv2 --output-dir logs\hierarchical_classification --log-level DEBUG
) else if "%choice%"=="3" (
    echo.
    set /p custom_output="Enter custom output directory: "
    echo Running with custom output directory...
    python tests\solid\test_hierarchical_ethnic_classification.py --dataset-path dataset\dataset_periorbitalv2 --output-dir %custom_output%
) else if "%choice%"=="4" (
    echo Exiting...
    exit /b 0
) else (
    echo Invalid choice.
)

echo.
echo Processing completed!
echo Check the output directory for results, models, and visualizations.
echo.

pause
