$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$segCompiler = Join-Path (Get-Location) '.tools\tectonic\bin\tectonic.exe'
if (-not (Test-Path -LiteralPath $segCompiler)) {
    New-Item -ItemType Directory -Force -Path '.tools\tectonic' | Out-Null
    Invoke-WebRequest -Uri 'https://github.com/tectonic-typesetting/tectonic/releases/download/tectonic%400.17.0/tectonic-0.17.0-x86_64-pc-windows-msvc.zip' -OutFile '.tools\tectonic\release.zip'
    $segArchiveHash = (Get-FileHash -LiteralPath '.tools\tectonic\release.zip' -Algorithm SHA256).Hash
    if ($segArchiveHash -ne 'F61CE51F0B0ADE1015B7DE7EF368541C5424E9756ECBD0D7AF97D6D48030845F') { throw 'Tectonic checksum mismatch' }
    Expand-Archive -LiteralPath '.tools\tectonic\release.zip' -DestinationPath '.tools\tectonic\bin'
}
& $segCompiler --version
if ($LASTEXITCODE -ne 0) { throw 'Portable compiler verification failed' }
