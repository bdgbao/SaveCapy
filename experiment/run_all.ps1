param([ValidateSet('YOLOv8','RT-DETR','both')][string]$Model='both')
$ErrorActionPreference='Stop'
$env:PYTHONUTF8='1'
$python=Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
$models=if($Model -eq 'both'){@('YOLOv8','RT-DETR')}else{@($Model)}
foreach($percent in @(25,50,100)){
 foreach($name in $models){
  $folder=Join-Path $PSScriptRoot $name
  & $python -u (Join-Path $folder 'run.py') --percent $percent *> (Join-Path $folder "run_$percent.log")
  if($LASTEXITCODE -ne 0){throw "$name $percent failed. See $folder/run_$percent.log"}
 }
}
if($Model -eq 'both'){
 & $python (Join-Path $PSScriptRoot 'pipeline/summarize.py')
 if($LASTEXITCODE -ne 0){throw 'Summary failed'}
}
if($Model -eq 'both'){
 & $python (Join-Path $PSScriptRoot 'pipeline/examples.py')
 if($LASTEXITCODE -ne 0){throw 'Example generation failed'}
}
