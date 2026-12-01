$R="C:\Users\pborg\avatar-studio"; $T="$R\transcripts\trending_anthropic_delay.txt"; $O="$R\output\experiments"; New-Item -ItemType Directory -Force $O | Out-Null
$log="$O\runs.log"; "start $(Get-Date)" | Out-File $log
$samp = Start-Job { $peak=0; while($true){ $v=[int](nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); if($v -gt $peak){$peak=$v; $peak | Out-File C:\Users\pborg\avatar-studio\output\experiments\vram_peak.txt}; Start-Sleep -Milliseconds 500 } }
$runs = @(
 @{n="maya";   a=@("-Voice","af_heart","-PoseStyle","12","-Background","green","-Alpha","webm")},
 @{n="walter"; a=@("-Voice","persona_c","-ExpressionScale","1.25")},
 @{n="kai";    a=@("-Voice","am_puck:0.6,am_liam:0.4","-PoseStyle","30","-ExpressionScale","1.2")},
 @{n="elena";  a=@("-Voice","af_bella","-ExpressionScale","1.3","-Alpha","mov")}
)
foreach($x in $runs){
  $sw=[Diagnostics.Stopwatch]::StartNew()
  & powershell -NoProfile -ExecutionPolicy Bypass -File "$R\make_video.ps1" -Transcript $T -Output "$O\$($x.n).mp4" -Face "$R\persona\faces\$($x.n).png" -OutputSize 512 @($x.a) *>> "$O\$($x.n).log"
  "$($x.n) exit=$LASTEXITCODE secs=$([int]$sw.Elapsed.TotalSeconds) args=$($x.a -join ' ')" | Out-File -Append $log
}
Stop-Job $samp; "ALLDONE $(Get-Date)" | Out-File -Append $log
