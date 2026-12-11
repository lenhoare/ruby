# Runs Strata's engine directly (strata generate) with the benchmark config's engine args.
param([Parameter(Mandatory)][string]$Prompt, [int]$MaxNew = 512, [string[]]$Extra = @(), [string]$Nsys = '', [string]$Tag = 'run', [string]$GraphTrace = 'node')
$here = $PSScriptRoot
$exe = 'C:\dev\infer\ref\strata-niko\build-q4\strata.exe'
$cfg = Get-Content 'C:\dev\infer\tools\step0\strata-qwen4.json' -Raw | ConvertFrom-Json
$a = $cfg.args + @('--tokens-file', "$here\$Prompt.ids", '--max-new', "$MaxNew") + $Extra
$log = "$here\$Tag.log"
if ($Nsys) {
    $ns = 'C:\Program Files\NVIDIA Corporation\Nsight Systems 2026.5.2\target-windows-x64\nsys.exe'
    & $ns profile --trace=cuda,nvtx --sample=none --cuda-memory-usage=false --cuda-graph-trace=$GraphTrace --force-overwrite=true -o "$here\$Nsys" $exe @a *> $log
} else {
    & $exe @a *> $log
}
"exit=$LASTEXITCODE"



