@echo off
rem Builds llama.cpp b12995 host side (server, bench, CPU backend) the way release.yml does (clang-cl 22.1.8 toolchain).
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64 || exit /b 1
set "PATH=C:\Program Files\LLVM\bin;%PATH%"
cd /d C:\dev\infer\ref\llama.cpp || exit /b 1
cmake -S . -B build-host -G "Ninja Multi-Config" ^
  -DCMAKE_TOOLCHAIN_FILE=cmake/x64-windows-llvm.cmake ^
  -DLLAMA_BUILD_BORINGSSL=ON -DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF -DGGML_CPU_ALL_VARIANTS=ON ^
  -DGGML_OPENMP=ON -DGGML_OPENMP_FETCH=ON || exit /b 1
cmake --build build-host --config Release -j 11 || exit /b 1
echo HOST_BUILD_OK
