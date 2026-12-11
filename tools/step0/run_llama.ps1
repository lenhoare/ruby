# Starts a llama-server with the user's everyday settings, runs bench.py (sampled and greedy), stops it.
param([Parameter(Mandatory)][string]$Exe, [Parameter(Mandatory)][string]$Label, [int]$Runs = 4)
$ErrorActionPreference = 'Stop'
$here = $PSScriptRoot
$model = 'D:\models\qw4\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf'
$args_ = '-m', $model, '-c', '32768', '-fa', 'on', '-np', '1', '--spec-type', 'draft-mtp', '--spec-draft-n-max', '2',
         '--host', '127.0.0.1', '--port', '8080', '--temperature', '1.0', '--top_p', '0.95', '--top_k', '20', '--min_p', '0.0',
         '--presence_penalty', '0.0', '--repeat_penalty', '1.0', '--load-mode', 'none', '-ngl', '99', '--cpu-moe', '--moe-cache-mib', '6500'
$p = Start-Process -FilePath $Exe -WorkingDirectory (Split-Path $Exe) -ArgumentList $args_ -WindowStyle Hidden -PassThru `
     -RedirectStandardOutput "$here\srv-$Label.out.log" -RedirectStandardError "$here\srv-$Label.err.log"
try {
    $t0 = Get-Date
    do {
        Start-Sleep 3
        try { $ok = (Invoke-WebRequest http://127.0.0.1:8080/health -UseBasicParsing -TimeoutSec 2).StatusCode -eq 200 } catch { $ok = $false }
    } until ($ok -or $p.HasExited -or ((Get-Date) - $t0).TotalSeconds -gt 300)
    if (-not $ok) { throw "server not ready (exited=$($p.HasExited))" }
    "VRAM loaded: " + (nvidia-smi --query-gpu=memory.used --format=csv,noheader)
    python -I "$here\bench.py" --url http://127.0.0.1:8080 --label "$Label-t1" --runs $Runs --temperature 1.0 $(if ($env:BENCH_CASES) { "--cases=$env:BENCH_CASES" })
    if (-not $env:BENCH_NO_T0) { python -I "$here\bench.py" --url http://127.0.0.1:8080 --label "$Label-t0" --runs $Runs --temperature 0 }
} finally {
    Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
    Start-Sleep 3
    "VRAM after stop: " + (nvidia-smi --query-gpu=memory.used --format=csv,noheader)
}

