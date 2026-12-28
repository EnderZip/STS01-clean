@echo off
setlocal
call "%~dp0setup.bat" --backend cuda %*
exit /b %ERRORLEVEL%
