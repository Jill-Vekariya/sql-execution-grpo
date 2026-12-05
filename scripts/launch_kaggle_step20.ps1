param(
    [string]$KaggleExe = "$PSScriptRoot\..\.kaggle-cli\Scripts\kaggle.exe"
)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path "$PSScriptRoot\..").Path
$notebook = 'jillvekariya/sqlrl-phase-3-t4-resume'
$dataset = 'jillvekariya/sqlrl-phase-3-step-20-recovery'
if (!(Test-Path $KaggleExe)) { throw 'Kaggle CLI is not installed at the expected path.' }
$status = (& $KaggleExe kernels status $notebook 2>&1 | Out-String)
if ($LASTEXITCODE -ne 0) { throw 'Kaggle authentication or notebook access is unavailable. Complete kaggle auth login first.' }
if ($status -match '(?i)\b(running|queued|pending)\b') { throw 'Existing notebook run may be active; no duplicate launch.' }
$backup = Join-Path $env:TEMP ('sqlrl-private-kaggle-' + [DateTime]::UtcNow.ToString('yyyyMMddHHmmss'))
New-Item -ItemType Directory -Path $backup | Out-Null
& $KaggleExe kernels pull $notebook -m -p $backup
if ($LASTEXITCODE -ne 0) { throw 'Unable to preserve existing private notebook and metadata.' }
$old = Get-Content (Join-Path $backup 'kernel-metadata.json') -Raw | ConvertFrom-Json
if ($old.id -ne $notebook -or "$($old.is_private)".ToLowerInvariant() -ne 'true') {
    throw 'Unexpected notebook identity or visibility; refusing update.'
}
$launch = Join-Path $backup 'launch'
New-Item -ItemType Directory -Path $launch | Out-Null
Copy-Item (Join-Path $repo 'notebooks\Phase03_Kaggle_SFT_Step20.ipynb') (Join-Path $launch 'phase3.ipynb')
$meta = @{
    id = $notebook
    title = $old.title
    code_file = 'phase3.ipynb'
    language = 'python'
    kernel_type = 'notebook'
    is_private = 'true'
    enable_gpu = 'true'
    enable_internet = 'true'
    machine_shape = 'NvidiaTeslaT4'
    dataset_sources = @($dataset)
    competition_sources = @()
    kernel_sources = @()
    model_sources = @()
}
if ($old.id_no) { $meta.id_no = $old.id_no }
[IO.File]::WriteAllText((Join-Path $launch 'kernel-metadata.json'), ($meta | ConvertTo-Json -Depth 8), [Text.UTF8Encoding]::new($false))
Write-Host "Preserved previous notebook locally: $backup"
& $KaggleExe kernels push -p $launch --accelerator NvidiaTeslaT4 --timeout 39600
if ($LASTEXITCODE -ne 0) { throw 'Kaggle did not confirm private notebook launch.' }
& $KaggleExe kernels status $notebook
