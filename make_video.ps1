<#
  make_video.ps1 - headless transcript -> talking-head mp4 (all local, GPU)
  Pipeline:
    1. Kokoro TTS  -> speech.wav
    2. Motion musetalk (default): SadTalker -> LivePortrait for head motion, then MuseTalk 1.5 re-does the mouth.
       Motion natural:           SadTalker -> LivePortrait only (no MuseTalk).
       Motion still:             SadTalker full-frame, head locked, optional GFPGAN.
    3. ffmpeg -> H.264/AAC mp4
  Usage:
    .\make_video.ps1 -Transcript C:\path\script.txt [-Output C:\path\out.mp4] [-Face persona\face.png]
                     [-Voice persona_c] [-Speed 1.0] [-Motion musetalk|natural|still] [-PoseStyle 0-45]
                     [-ExpressionScale 1.0] [-Liveliness 1.3] [-NoEnhance] [-Size 256|512] [-KeepTemp]
                     [-OutputSize 512] [-Background transparent|green|none] [-Alpha none|webm|mov|both]
  Defaults produce Sam (persona\face.png) as a 512px transparent overlay (webm + mov + mp4). All flags are overridable.
  -Motion musetalk  natural head motion (SadTalker -> LivePortrait), then MuseTalk 1.5 re-does the mouth for sharper, bigger lip sync.
  -Liveliness   LivePortrait expression multiplier (1.0 default; 1.3-1.6 = bigger mouth/brow/expression motion).
  -MouthMargin  MuseTalk extra_margin below the jaw (default 10; larger lets the jaw drop further).
  -OutputSize   final video height in px (e.g. 512, 384); scaled with ffmpeg lanczos. Default 512.
  -Background   green = key out the background with RobustVideoMatting (GPU) onto pure #00FF00.
                transparent = keep the normal mp4 AND write <name>.mov (ProRes 4444, yuva444p10le, PCM audio)
                and <name>.webm (VP9 yuva420p, Opus audio) with a real alpha channel.
  -Alpha        also write a transparent copy next to the output: webm, mov, or both.
                Works with or without -Background green.
  -Voice accepts a Kokoro id (am_michael), a saved blend in voices\ (persona_a/b/c), a blend spec
         ("am_michael:0.6,am_fenrir:0.4"), or a .pt path.
  Exit code 0 on success; last line printed is "OUTPUT=<path>".
#>
param(
  [Parameter(Mandatory=$true)][string]$Transcript,
  [string]$Output,
  [string]$Face,
  [string]$Voice = "persona_c",
  [double]$Speed = 1.0,
  [ValidateSet("natural","still","musetalk")][string]$Motion = "musetalk",
  [ValidateRange(0,45)][int]$PoseStyle = 0,
  [double]$ExpressionScale = 1.0,
  [switch]$NoEnhance,
  [ValidateSet(256,512)][int]$Size = 256,
  [switch]$KeepTemp,
  [int]$OutputSize = 512,
  [ValidateSet("none","green","transparent")][string]$Background = "transparent",
  [ValidateSet("none","webm","mov","both")][string]$Alpha = "none",
  [ValidateSet("resnet50","mobilenetv3")][string]$MatteModel = "resnet50",
  [double]$Liveliness = 1.3,
  [int]$MouthMargin = 10
)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not $Face) { $Face = "$Root\persona\face.png" }
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = '1'
$env:PYTHONWARNINGS = 'ignore'
$env:PYTHONIOENCODING = 'utf-8'
$ffmpeg = (Get-Command ffmpeg -ErrorAction SilentlyContinue).Source
if (-not $ffmpeg) { $ffmpeg = (Get-ChildItem "$env:LOCALAPPDATA\Microsoft\WinGet\Packages\Gyan.FFmpeg*\*\bin\ffmpeg.exe" | Select -First 1).FullName }
if (-not $ffmpeg) { throw "ffmpeg not found" }
$env:Path = (Split-Path $ffmpeg) + ";" + $env:Path
$Transcript = (Resolve-Path $Transcript).Path
$Face = (Resolve-Path $Face).Path
if (-not $Output) { $Output = Join-Path "$Root\output" ([IO.Path]::GetFileNameWithoutExtension($Transcript) + ".mp4") }
$Output = [IO.Path]::GetFullPath($Output)
New-Item -ItemType Directory -Force (Split-Path $Output) | Out-Null
$job = Join-Path "$Root\work" ((Get-Date -Format 'yyyyMMdd_HHmmss') + "_" + [guid]::NewGuid().ToString('N').Substring(0,6))
New-Item -ItemType Directory -Force $job | Out-Null
$sw = [Diagnostics.Stopwatch]::StartNew()
function Run($exe, $argList) {
  & $exe @argList 2>&1 | ForEach-Object { "$_" } | Where-Object { $_ -notmatch '%\||━' } | Out-File -Append -Encoding utf8 "$job\log.txt"
  if ($LASTEXITCODE -ne 0) { throw "$exe failed (exit $LASTEXITCODE). See $job\log.txt" }
}
$ErrorActionPreference = 'Continue'
try {
  Write-Host "[1/3] TTS (Kokoro, voice $Voice)..."
  $wav = "$job\speech.wav"
  Run "$Root\tts-venv\Scripts\python.exe" @("$Root\tts.py", $Transcript, $wav, "--voice", $Voice, "--speed", "$Speed")
  if ($Motion -eq "still") {
    Write-Host "[2/3] Talking head (SadTalker, still)..."
    $st = @("inference.py","--driven_audio",$wav,"--source_image",$Face,"--result_dir","$job\st","--still","--preprocess","full","--size","$Size","--expression_scale","$ExpressionScale")
    if (-not $NoEnhance) { $st += @("--enhancer","gfpgan") }
    Push-Location "$Root\SadTalker"; try { Run "$Root\sadtalker-venv\Scripts\python.exe" $st } finally { Pop-Location }
    $vid = Get-ChildItem "$job\st" -Filter *.mp4 -File | Sort-Object LastWriteTime | Select -Last 1
  } else {
    Write-Host "[2/3] Talking head (SadTalker motion, pose $PoseStyle -> LivePortrait)..."
    $st = @("inference.py","--driven_audio",$wav,"--source_image",$Face,"--result_dir","$job\st","--preprocess","crop","--size","$Size","--pose_style","$PoseStyle","--expression_scale","$ExpressionScale")
    Push-Location "$Root\SadTalker"; try { Run "$Root\sadtalker-venv\Scripts\python.exe" $st } finally { Pop-Location }
    $drv = Get-ChildItem "$job\st" -Filter *.mp4 -File | Sort-Object LastWriteTime | Select -Last 1
    if (-not $drv) { throw "SadTalker produced no driving video. See $job\log.txt" }
    Push-Location "$Root\LivePortrait"
    try { Run "$Root\lp-venv\Scripts\python.exe" @("inference.py","-s",$Face,"-d",$drv.FullName,"-o","$job\lp","--driving_option","expression-friendly","--driving_multiplier","$Liveliness") } finally { Pop-Location }
    $vid = Get-ChildItem "$job\lp" -Filter *.mp4 -File | Where-Object { $_.Name -notmatch '_concat' } | Select -First 1
    if ($Motion -eq "musetalk") {
      if (-not $vid) { throw "LivePortrait produced no video. See $job\log.txt" }
      Write-Host "[2b] Lip sync (MuseTalk 1.5, jaw margin $MouthMargin)..."
      $lpS = "$job\lp_scaled.mp4"
      Run $ffmpeg @("-y","-loglevel","error","-i",$vid.FullName,"-vf","fps=25","-an","-c:v","libx264","-crf","14","-pix_fmt","yuv420p",$lpS)
      $yaml = "task_0:`n video_path: `"$($lpS.Replace('\','/'))`"`n audio_path: `"$($wav.Replace('\','/'))`"`n"
      Set-Content -Encoding ascii "$job\mt.yaml" $yaml
      Push-Location "$Root\MuseTalk"
      try { Run "$Root\musetalk-venv\Scripts\python.exe" @("-m","scripts.inference","--inference_config","$job\mt.yaml","--result_dir","$job\mt","--unet_model_path","models\musetalkV15\unet.pth","--unet_config","models\musetalkV15\musetalk.json","--version","v15","--use_float16","--ffmpeg_path",(Split-Path $ffmpeg),"--output_vid_name","mt.mp4","--extra_margin","$MouthMargin") } finally { Pop-Location }
      $vid = Get-ChildItem "$job\mt" -Recurse -Filter mt.mp4 -File | Select -First 1
      if (-not $vid) { throw "MuseTalk produced no video. See $job\log.txt" }
    }
  }
  if (-not $vid) { throw "No video produced. See $job\log.txt" }
  Write-Host "[3/3] Encoding H.264/AAC..."
  if ($Background -eq "transparent") { $Alpha = "both" }
  $needMatte = ($Background -ne "none") -or ($Alpha -ne "none")
  $enc = if ($needMatte) { "$job\scaled.mp4" } else { $Output }
  Run $ffmpeg @("-y","-loglevel","error","-i",$vid.FullName,"-i",$wav,"-map","0:v:0","-map","1:a:0","-vf","scale=-2:$($OutputSize):flags=lanczos","-c:v","libx264","-preset","medium","-crf","18","-pix_fmt","yuv420p","-c:a","aac","-b:a","192k","-shortest","-movflags","+faststart",$enc)
  if ($needMatte) {
    Write-Host "[3b] Background matting (RobustVideoMatting $MatteModel)..."
    $m = @("$Root\matte.py",$enc,$wav,"--ffmpeg",$ffmpeg,"--model",$MatteModel)
    if ($Background -eq "green") { $m += @("--green",$Output) } else { Copy-Item $enc $Output -Force }
    $exts = switch ($Alpha) { "mov" {@(".mov")} "webm" {@(".webm")} "both" {@(".mov",".webm")} default {@()} }
    $alphaOuts = @($exts | ForEach-Object { [IO.Path]::ChangeExtension($Output, $_) })
    foreach ($ao in $alphaOuts) { $m += @("--alpha",$ao) }
    $msw = [Diagnostics.Stopwatch]::StartNew()
    Run "$Root\lp-venv\Scripts\python.exe" $m
    Write-Host ("Matting took {0:N0}s" -f $msw.Elapsed.TotalSeconds)
    foreach ($ao in $alphaOuts) { Write-Output "ALPHA=$ao" }
  }
  Write-Host ("Done in {0:N0}s" -f $sw.Elapsed.TotalSeconds)
  if (-not $KeepTemp) { Remove-Item -Recurse -Force $job }
  Write-Output "OUTPUT=$Output"
  exit 0
} catch {
  Write-Error $_; Write-Host "Job folder kept: $job"; exit 1
}







