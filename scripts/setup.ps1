$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$segPython = Join-Path (Get-Location) '.tools\python-package\tools\python.exe'
if (-not (Test-Path -LiteralPath $segPython)) {
    New-Item -ItemType Directory -Force -Path .tools | Out-Null
    Invoke-WebRequest -Uri 'https://www.nuget.org/api/v2/package/python/3.13.9' -OutFile '.tools\python.nupkg'
    $segHash = (Get-FileHash -LiteralPath '.tools\python.nupkg' -Algorithm SHA256).Hash
    if ($segHash -ne 'EA7541C98F77B6F344460B88DB6E677573069979BCBF0BA18747CC2C125ABA25') {
        throw 'Python NuGet archive checksum mismatch'
    }
    Expand-Archive -LiteralPath '.tools\python.nupkg' -DestinationPath '.tools\python-package' -Force
}
if (-not (Test-Path -LiteralPath '.venv\Scripts\python.exe')) {
    & $segPython -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw 'Virtual environment creation failed' }
}
$segVenvPython = Join-Path (Get-Location) '.venv\Scripts\python.exe'
& $segVenvPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw 'pip upgrade failed' }
& $segVenvPython -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
if ($LASTEXITCODE -ne 0) { throw 'CUDA PyTorch installation failed' }
if (Test-Path -LiteralPath 'requirements-lock.txt') {
    & $segVenvPython -m pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cu130
} else {
    & $segVenvPython -m pip install -r requirements.txt
}
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed' }
if (Test-Path -LiteralPath 'experiments/environment.json') {
    $segSetupEvidence = 'experiments/environment-setup-' + (Get-Date -Format 'yyyyMMddTHHmmss')
    & $segVenvPython scripts/verify_environment.py --output-dir $segSetupEvidence
} else {
    & $segVenvPython scripts/verify_environment.py
}
if ($LASTEXITCODE -ne 0) { throw 'Environment verification failed; do not train' }
