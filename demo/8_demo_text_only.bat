@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
set PY=C:\Users\netog\AppData\Local\Python\pythoncore-3.14-64\python.exe
if not exist "%PY%" set PY=python
cd /d "%~dp0"
title Taxi Agent demo
"%PY%" demo.py all --text --fps 3
echo.
pause
