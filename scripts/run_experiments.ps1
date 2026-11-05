param(
    [ValidateSet(5, 10, 20)] [int[]] $Budgets = @(10),
    [int[]] $Seeds = @(42),
    [string] $Template = 'configs/supervised_10.yaml',
    [ValidateSet('', 'supervised', 'naive', 'threshold', 'confidence')] [string] $Method = '',
    [switch] $Resume
)
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$segPython = Join-Path (Get-Location) '.venv\Scripts\python.exe'
foreach ($segBudget in $Budgets) {
    foreach ($segSeed in $Seeds) {
        $segConfigArgs = @('scripts/make_config.py', '--budget', $segBudget, '--seed', $segSeed, '--template', $Template)
        if ($Method) { $segConfigArgs += @('--method', $Method) }
        $segConfig = & $segPython @segConfigArgs
        if ($LASTEXITCODE -ne 0) { throw 'Configuration generation failed' }
        $segArgs = @('-m', 'src.training.train', '--config', $segConfig)
        if ($Resume) {
            $segCheckpoint = & $segPython -c 'import sys,yaml; from pathlib import Path; print(Path(yaml.safe_load(Path(sys.argv[1]).read_text())["checkpoint_dir"])/"last.pt")' $segConfig
            if ($LASTEXITCODE -ne 0) { throw 'Could not resolve checkpoint path' }
            $segArgs += @('--resume', $segCheckpoint)
        }
        & $segPython @segArgs
        if ($LASTEXITCODE -ne 0) { throw "Training failed: budget=$segBudget seed=$segSeed" }
    }
}
