<#
  make_video.ps1 - headless transcript -> talking-head mp4 (Kokoro TTS + SadTalker)
  Usage:
    .\make_video.ps1 -Transcript C:\path\script.txt [-Output C:\path\out.mp4] [-Face persona\face.png]
                     [-Voice am_michael] [-Speed 1.0] [-NoEnhance] [-Size 256|512] [-KeepTemp]
  Exit code 0 on success; prints "OUTPUT=<path>" as last line.
#>
param(
  [Parameter(Mandatory=$true)][string]$Transcript,
  [string]$Output,
  [string]$Face,
  [string]$Voice = "am_michael",
  [double]$Speed = 1.0,
  [switch]$NoEnhance,
  [ValidateSet(256,512)][int]$Size = 256,
  [switch]$KeepTemp
)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not $Face) { $Face = "$Root\persona\face.png" }
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = '1'
$env:PYTHONWARNINGS = 'ignore'
$ffmpeg = (Get-Command ffmpeg -ErrorAction SilentlyContinue).Source
if (-not $ffmpeg) { $ffmpeg = (Get-ChildItem "$env:LOCALAPPDATA\Microsoft\WinGet\Packages\Gyan.FFmpeg*\*\bin\ffmpeg.exe" | Select -First 1).FullName }
if (-not $ffmpeg) { throw "ffmpeg not found" }
$Transcript = (Resolve-Path $Transcript).Path
$Face = (Resolve-Path $Face).Path
if (-not $Output) { $Output = Join-Path "$Root\output" ([IO.Path]::GetFileNameWithoutExtension($Transcript) + ".mp4") }
$Output = [IO.Path]::GetFullPath($Output)
New-Item -ItemType Directory -Force (Split-Path $Output) | Out-Null
$job = Join-Path "$Root\work" ((Get-Date -Format 'yyyyMMdd_HHmmss') + "_" + [guid]::NewGuid().ToString('N').Substring(0,6))
New-Item -ItemType Directory -Force $job | Out-Null
$sw = [Diagnostics.Stopwatch]::StartNew()
function Run($exe, $argList) {
  & $exe @argList 2>&1 | ForEach-Object { "$_" } | Where-Object { $_ -notmatch '%\|' } | Out-File -Append -Encoding utf8 "$job\log.txt"
  if ($LASTEXITCODE -ne 0) { throw "$exe failed (exit $LASTEXITCODE). See $job\log.txt" }
}
$ErrorActionPreference = 'Continue'
try {
  Write-Host "[1/3] TTS (Kokoro, voice $Voice)..."
  $wav = "$job\speech.wav"
  Run "$Root\tts-venv\Scripts\python.exe" @("$Root\tts.py", $Transcript, $wav, "--voice", $Voice, "--speed", "$Speed")
  Write-Host "[2/3] Talking head (SadTalker)..."
  $st = @("inference.py","--driven_audio",$wav,"--source_image",$Face,"--result_dir","$job\st","--still","--preprocess","full","--size","$Size")
  if (-not $NoEnhance) { $st += @("--enhancer","gfpgan") }
  Push-Location "$Root\SadTalker"
  try { Run "$Root\sadtalker-venv\Scripts\python.exe" $st } finally { Pop-Location }
  $vid = Get-ChildItem "$job\st" -Filter *.mp4 -File | Sort-Object LastWriteTime | Select -Last 1
  if (-not $vid) { throw "SadTalker produced no video. See $job\log.txt" }
  Write-Host "[3/3] Encoding H.264/AAC..."
  Run $ffmpeg @("-y","-loglevel","error","-i",$vid.FullName,"-i",$wav,"-map","0:v:0","-map","1:a:0","-c:v","libx264","-preset","medium","-crf","18","-pix_fmt","yuv420p","-c:a","aac","-b:a","192k","-shortest","-movflags","+faststart",$Output)
  Write-Host ("Done in {0:N0}s" -f $sw.Elapsed.TotalSeconds)
  if (-not $KeepTemp) { Remove-Item -Recurse -Force $job }
  Write-Output "OUTPUT=$Output"
  exit 0
} catch {
  Write-Error $_; Write-Host "Job folder kept: $job"; exit 1
}

