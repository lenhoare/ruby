@echo off
rem Runs the kernel bench. ggml's DLLs (and the CUDA 13 runtime, cuBLAS) come from the llama.cpp build; CUPTI from the toolkit.
set "PATH=C:\dev\infer\ref\llama.cpp\build-host\bin\Release;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\extras\CUPTI\lib\x64;%PATH%"
cd /d %~dp0 || exit /b 1
if not exist results mkdir results
build\kbench.exe --csv results\kbench.csv %*
