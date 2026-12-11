@echo off
rem Builds ruby.cpp (MSVC + CUDA 13.5, SM86). Output: ruby\build\kbench.exe
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64 >nul || exit /b 1
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5"
set "PATH=%CUDA_PATH%\bin;%PATH%"
rem keep miniconda's CUDA 12 libraries out of CMake's search
set "PATH=%PATH:C:\Users\lenho\miniconda3=_nomini_%"
set CONDA_PREFIX=
set CMAKE_PREFIX_PATH=
cd /d %~dp0 || exit /b 1
if not exist build\build.ninja (
  cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release ^
    -DCMAKE_CUDA_COMPILER="%CUDA_PATH%\bin\nvcc.exe" -DCUDAToolkit_ROOT="%CUDA_PATH%" || exit /b 1
)
cmake --build build -j 11 || exit /b 1
echo RUBY_BUILD_OK
