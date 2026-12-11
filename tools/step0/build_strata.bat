@echo off
rem Builds the Strata engine (niko1221/strata) for Qwen4-35B-A3B (q4_lite geometry), CUDA 13.5, SM86 only, MSVC.
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64 || exit /b 1
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5"
set "PATH=%CUDA_PATH%\bin;%PATH%"
rem keep miniconda's CUDA 12 libraries out of CMake's search (it linked cudart64_12/cublas64_12 before)
set "PATH=%PATH:C:\Users\lenho\miniconda3=_nomini_%"
set CONDA_PREFIX=
set CMAKE_PREFIX_PATH=
cd /d C:\dev\infer\ref\strata-niko || exit /b 1
cmake -S engine -B build-q4 -G Ninja -DCMAKE_BUILD_TYPE=Release ^
  -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DSTRATA_GEOMETRY=q4_lite ^
  -DCMAKE_CUDA_COMPILER="%CUDA_PATH%\bin\nvcc.exe" -DCUDAToolkit_ROOT="%CUDA_PATH%" -DSTRATA_BUILD_TESTS=OFF || exit /b 1
cmake --build build-q4 --target strata -j 11 || exit /b 1
echo STRATA_BUILD_OK

