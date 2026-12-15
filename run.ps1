[CmdletBinding()]
param(
    [ValidateSet('visdrone', 'visdrone_crop', 'tinyperson')]
    [string]$Dataset = 'visdrone',
    [ValidateSet('A0','Q','Q_first','H','HQ','HQD','P4P3','S3C')]
    [string]$Variant = 'HQD',
    [ValidateSet('TestCode','Check','Smoke','Train','Pause','Resume','Validate','Test')]
    [string]$Action = 'TestCode',
    [string]$Python = 'python'
)

$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    $config = "configs/$Dataset/$Variant.yml"
    if (-not (Test-Path -LiteralPath $config -PathType Leaf)) {
        throw "Unsupported variant for this dataset. Check $config."
    }
    if ($Action -eq 'Pause') {
        $status = "runs/$Dataset/$Variant/status.json"
        if (-not (Test-Path -LiteralPath $status)) { throw 'Run status not found.' }
        $state = Get-Content -LiteralPath $status -Raw -Encoding UTF8 | ConvertFrom-Json
        if ($state.stage -in @('complete', 'paused')) { throw "Run already $($state.stage)." }
        $request = Join-Path (Split-Path -Parent $status) 'pause.request'
        [IO.File]::WriteAllText((Join-Path $PSScriptRoot $request), '')
        Write-Host 'Pause requested. Wait for RUN_PAUSED before closing the training window.'
        return
    }
    $program = if ($Dataset -eq 'tinyperson') { 'train_tinyperson.py' } else { 'train_visdrone.py' }
    $params = @('-u', $program, '--config', $config)
    switch ($Action) {
        'TestCode' { $params = @('-m','unittest','discover','-s','tests','-v') }
        'Check'    { $params += '--check-only' }
        'Smoke'    { $params += '--smoke-check' }
        'Resume'   { $params += '--resume' }
        'Validate' { $params = @('-u','evaluate.py','--config',$config,'--split','val') }
        'Test'     {
            if ($Dataset -ne 'tinyperson') { throw 'Only TinyPerson has a test split here.' }
            $params = @('-u','evaluate.py','--config',$config,'--split','test')
        }
    }
    Write-Host "$Python $($params -join ' ')"
    & $Python @params
    if ($LASTEXITCODE -ne 0) { throw "Python exited with code $LASTEXITCODE" }
} finally {
    Pop-Location
}
