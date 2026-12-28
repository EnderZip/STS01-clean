@echo off
setlocal
call "%~dp0setup.bat" --backend directml %*
exit /b %ERRORLEVEL%
