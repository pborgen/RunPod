param([string]$Jobs, [string]$Log)
# Runs each line of $Jobs (a .txt of PowerShell commands) only when no game is using the GPU.
function GpuFree { $game = Get-Process -ErrorAction SilentlyContinue | ? { $_.ProcessName -match '^FortniteClient' }; return -not $game }
foreach ($line in (Get-Content $Jobs | ? { $_.Trim() -and -not $_.StartsWith('#') })) {
  $waited = 0
  while ($true) { if (GpuFree) { Start-Sleep 20; if (GpuFree) { break } }; if ($waited -eq 0) { "$(Get-Date -f HH:mm:ss) waiting: game running" | Out-File -Append $Log }; Start-Sleep 30; $waited += 30 }
  if ($waited) { "$(Get-Date -f HH:mm:ss) game closed after ~$waited s wait" | Out-File -Append $Log }
  "$(Get-Date -f HH:mm:ss) START $line" | Out-File -Append $Log
  $sw=[Diagnostics.Stopwatch]::StartNew()
  powershell -NoProfile -ExecutionPolicy Bypass -Command $line *>> "$Log.detail.txt"
  "$(Get-Date -f HH:mm:ss) END exit=$LASTEXITCODE secs=$([int]$sw.Elapsed.TotalSeconds)" | Out-File -Append $Log
}
"$(Get-Date -f HH:mm:ss) QUEUE_DONE" | Out-File -Append $Log
