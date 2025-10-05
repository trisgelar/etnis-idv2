@echo off
echo Creating Periorbital v2 Dataset...
echo.

REM Activate virtual environment
call env\Scripts\activate.bat

REM Create the periorbital v2 dataset
echo Step 1: Creating periorbital v2 dataset...
python scripts\create_periorbitalv2_dataset.py

echo.
echo Periorbital v2 dataset creation completed!
echo Check the dataset_periorbitalv2 folder for results.
echo.

pause
