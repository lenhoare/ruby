@echo off
rem Builds ggml-cuda.dll for llama.cpp b12995 the way release.yml does (MSVC + CUDA 13.5), SM86 only.
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64 || exit /b 1
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5"
set "PATH=%CUDA_PATH%\bin;%PATH%"
rem keep miniconda's CUDA 12 libraries out of CMake's search (it linked cudart64_12/cublas64_12 before)
set "PATH=%PATH:C:\Users\lenho\miniconda3=_nomini_%"
set CONDA_PREFIX=
set CMAKE_PREFIX_PATH=
cd /d C:\dev\infer\ref\llama.cpp || exit /b 1
cmake -S . -B build-cuda -G "Ninja Multi-Config" ^
  -DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF -DGGML_CPU=OFF -DGGML_CUDA=ON ^
  -DCMAKE_CUDA_ARCHITECTURES=86-real ^
  -DCMAKE_CUDA_COMPILER="%CUDA_PATH%\bin\nvcc.exe" -DCUDAToolkit_ROOT="%CUDA_PATH%" ^
  -DLLAMA_BUILD_BORINGSSL=ON || exit /b 1
cmake --build build-cuda --config Release -j 11 --target ggml-cuda || exit /b 1
echo CUDA_BUILD_OK

