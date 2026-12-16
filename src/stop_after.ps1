# Stops the experiment driver once results/runs.jsonl holds $Count finished runs. Finished runs are never touched.
param([int]$Count)
$root = Split-Path $PSScriptRoot
while (@(Get-Content "$root\results\runs.jsonl").Count -lt $Count) { Start-Sleep -Seconds 3 }
foreach ($name in 'night.py', 'run_all.py', 'pinned.py', 'experiment.py', 'extra.py') {
    Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
        Where-Object { $_.CommandLine -like "*$name*" } |
        ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
}
"$(Get-Date -Format s) durduruldu, hedef $Count kosu" | Out-File "$root\results\stopped.log" -Append -Encoding utf8
