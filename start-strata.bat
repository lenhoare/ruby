@echo off
rem Starts Strata (source build in C:\dev\infer\ref\strata-niko) with Qwen4-35B-A3B GSQ-RCO IQ3_XXS.
rem Web chat: http://<this-pc>:5784/   API: http://<this-pc>:5784/v1   (listens on all network interfaces)
rem Extra options are passed through, e.g. start-strata.bat --api-key mysecret
cd /d C:\dev\infer\ref\strata-niko\terminal || exit /b 1
..\.venv\Scripts\python.exe -m serve.server --engine strata --config C:\dev\infer\tools\step0\strata-qwen4.json --host 0.0.0.0 --port 5784 --open %*
