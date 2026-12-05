$ErrorActionPreference = 'Stop'

try {
    $localPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
    $pythonArgs = @()
    if (Test-Path -LiteralPath $localPython) {
        $python = $localPython
    } elseif (Get-Command python -ErrorAction SilentlyContinue) {
        $python = (Get-Command python).Source
    } elseif (Get-Command py -ErrorAction SilentlyContinue) {
        $python = (Get-Command py).Source
        $pythonArgs = @('-3')
    } else {
        throw 'Python 3.11 or newer is required. Install Python and try again.'
    }

    & $python @pythonArgs -B -c "import sys; assert sys.version_info >= (3, 11), 'Python 3.11 or newer is required'; import numpy, sklearn, prompt_toolkit, PIL"
    if ($LASTEXITCODE -ne 0) {
        throw "Check Python 3.11+ and install dependencies with: python -m pip install -r `"$PSScriptRoot\requirements.txt`""
    }

    & $python @pythonArgs -B (Join-Path $PSScriptRoot 'src\main.py')
    exit $LASTEXITCODE
} catch {
    Write-Host $_.Exception.Message -ForegroundColor Red
    exit 1
}
