Set-Location C:\Users\pborg\avatar-studio\SadTalker
New-Item -ItemType Directory -Force checkpoints, gfpgan\weights | Out-Null
$r='https://github.com/OpenTalker/SadTalker/releases/download/v0.0.2-rc'
foreach($f in 'mapping_00109-model.pth.tar','mapping_00229-model.pth.tar','SadTalker_V0.0.2_256.safetensors','SadTalker_V0.0.2_512.safetensors'){ curl.exe -L -sS -C - -o "checkpoints\$f" "$r/$f" }
curl.exe -L -sS -o checkpoints\BFM_Fitting.zip https://github.com/Winfredy/SadTalker/releases/download/v0.0.2/BFM_Fitting.zip
curl.exe -L -sS -o checkpoints\hub.zip https://github.com/Winfredy/SadTalker/releases/download/v0.0.2/hub.zip
Expand-Archive -Force checkpoints\BFM_Fitting.zip checkpoints
Expand-Archive -Force checkpoints\hub.zip checkpoints
curl.exe -L -sS -o gfpgan\weights\alignment_WFLW_4HG.pth https://github.com/xinntao/facexlib/releases/download/v0.1.0/alignment_WFLW_4HG.pth
curl.exe -L -sS -o gfpgan\weights\detection_Resnet50_Final.pth https://github.com/xinntao/facexlib/releases/download/v0.1.0/detection_Resnet50_Final.pth
curl.exe -L -sS -o gfpgan\weights\GFPGANv1.4.pth https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth
curl.exe -L -sS -o gfpgan\weights\parsing_parsenet.pth https://github.com/xinntao/facexlib/releases/download/v0.2.2/parsing_parsenet.pth
Get-ChildItem -Recurse checkpoints, gfpgan\weights -File | Select FullName, Length | Format-Table -AutoSize | Out-String -Width 300
"WEIGHTS DONE"
