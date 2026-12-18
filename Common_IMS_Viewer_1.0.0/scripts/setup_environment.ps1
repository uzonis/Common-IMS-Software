param([switch]$Repair, [switch]$Plan)
$ErrorActionPreference = 'Stop'
$root = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$python = Join-Path $root '.venv\Scripts\python.exe'
$uv = Join-Path $root '.tools\uv\uv.exe'
$lock = Join-Path $root '.environment-setup.lock'
$ownsLock = $false
$env:PYTHONHOME = ''
$env:PYTHONPATH = ''
$env:MPLCONFIGDIR = Join-Path $root '.cache\matplotlib'

function Invoke-Uv {
    & $uv --no-config @args
    if ($LASTEXITCODE -ne 0) { throw "Environment command failed (exit $LASTEXITCODE). Please retry Run_Viewer.bat." }
}

function Get-ArchiveHash([string]$path) {
    $stream = [IO.File]::OpenRead($path)
    $hasher = [Security.Cryptography.SHA256]::Create()
    try { return [BitConverter]::ToString($hasher.ComputeHash($stream)).Replace('-', '').ToLowerInvariant() }
    finally { $stream.Dispose(); $hasher.Dispose() }
}

try {
    if ($Plan) {
        Get-Content -LiteralPath (Join-Path $root 'ENVIRONMENT_PLAN.txt')
        exit 0
    }
    if (Test-Path -LiteralPath $lock) { throw 'Another setup may be running. If it was interrupted, remove only .environment-setup.lock and retry.' }
    if (!$Repair -and (Test-Path -LiteralPath $python)) {
        & $python -I -B (Join-Path $root 'scripts\local_environment.py')
        if ($LASTEXITCODE -eq 0) { exit 0 }
    }
    Write-Host ''
    Get-Content -LiteralPath (Join-Path $root 'ENVIRONMENT_PLAN.txt')
    Write-Host "`nInstall location: $root"
    Write-Host 'Virtual environment: .venv; complete base Python runtime: .python'
    if (Test-Path -LiteralPath (Join-Path $root '.venv')) {
        Write-Host 'The existing .venv will be renamed .venv.previous-<timestamp> before rebuilding.'
    }
    Write-Host 'Initial setup needs internet access. Later launches reuse the verified environment.'
    [string]$answer = Read-Host 'Download and create this local Python environment? [y/N]'
    if ($answer -notmatch '^(?i:y|yes)$') {
        Write-Host 'Setup declined. Nothing was downloaded or installed.'
        exit 2
    }
    if (![Environment]::Is64BitOperatingSystem -or $env:PROCESSOR_ARCHITECTURE -eq 'ARM64' -or $env:PROCESSOR_ARCHITEW6432 -eq 'ARM64') {
        throw 'This Windows setup supports x86-64 Windows only.'
    }
    New-Item -ItemType Directory -Path $lock -ErrorAction Stop | Out-Null
    $ownsLock = $true
    $env:UV_PYTHON_INSTALL_DIR = Join-Path $root '.python'
    $env:UV_PYTHON_BIN_DIR = Join-Path $root '.tools\python-bin'
    $env:UV_CACHE_DIR = Join-Path $root '.cache\uv'
    $env:UV_PYTHON_CACHE_DIR = Join-Path $root '.cache\python'
    $env:UV_PYTHON_INSTALL_REGISTRY = '0'
    $env:UV_PYTHON_INSTALL_BIN = '0'
    $env:UV_LINK_MODE = 'copy'
    $env:PYTHONNOUSERSITE = '1'
    $env:PYTHONDONTWRITEBYTECODE = '1'
    $env:PYTHONPATH = ''
    $env:PYTHONHOME = ''
    $env:VIRTUAL_ENV = ''
    $env:UV_INDEX = ''
    $env:UV_DEFAULT_INDEX = 'https://pypi.org/simple'
    $env:PIP_INDEX_URL = 'https://pypi.org/simple'
    $env:PIP_EXTRA_INDEX_URL = ''
    $env:MPLCONFIGDIR = Join-Path $root '.cache\matplotlib'
    $env:TEMP = Join-Path $root '.cache\tmp'
    $env:TMP = $env:TEMP
    New-Item -ItemType Directory -Path $env:TEMP -Force | Out-Null
    $toolDir = Join-Path $root '.tools\uv'
    New-Item -ItemType Directory -Path $toolDir -Force | Out-Null
    $archive = Join-Path $toolDir 'uv-0.13.7.zip'
    $expectedHash = '0cdc5b38fe5a8168ed6a25814f5ba43c21d313dd3187314fccb37b7cec46e021'
    if (!(Test-Path -LiteralPath $archive) -or (Get-ArchiveHash $archive) -ne $expectedHash) {
        Write-Host 'Downloading uv 0.13.7 ...'
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        Invoke-WebRequest -UseBasicParsing -Uri 'https://github.com/astral-sh/uv/releases/download/0.13.7/uv-x86_64-pc-windows-msvc.zip' -OutFile $archive
    }
    if ((Get-ArchiveHash $archive) -ne $expectedHash) { throw 'uv download SHA256 mismatch. Setup stopped.' }
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $zip = [IO.Compression.ZipFile]::OpenRead($archive)
    try {
        $entry = $zip.GetEntry('uv.exe')
        if ($null -eq $entry) { throw 'uv.exe was not found in its verified archive.' }
        [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $uv, $true)
    } finally { $zip.Dispose() }
    if ((& $uv --version) -notmatch '^uv 0\.13\.7(?: |$)') { throw 'Unexpected uv version.' }
    $pythonArgs = @('python', 'install', '3.14.10', '--no-bin', '--no-registry')
    if ($Repair) { $pythonArgs += '--reinstall' }
    Invoke-Uv @pythonArgs
    $venv = Join-Path $root '.venv'
    if (Test-Path -LiteralPath $venv) {
        if ([IO.Path]::GetFullPath($venv) -ne [IO.Path]::Combine($root, '.venv')) { throw 'Unexpected environment path.' }
        if ((Get-Item -LiteralPath $venv -Force).Attributes -band [IO.FileAttributes]::ReparsePoint) { throw 'Refusing to move a linked .venv directory.' }
        $backup = Join-Path $root ('.venv.previous-' + [DateTime]::Now.ToString('yyyyMMdd-HHmmss-fff'))
        Move-Item -LiteralPath $venv -Destination $backup
        Write-Host "Previous environment saved at $backup"
    }
    Invoke-Uv venv --managed-python --no-python-downloads --python 3.14.10 $venv
    Invoke-Uv pip install --python $python --require-hashes --no-deps --only-binary :all: -r (Join-Path $root 'requirements-bootstrap.lock')
    Invoke-Uv pip sync --python $python --require-hashes --no-build-isolation (Join-Path $root 'requirements-environment.lock')
    & $python -I -B (Join-Path $root 'scripts\local_environment.py') --record
    if ($LASTEXITCODE -ne 0) { throw 'Final environment verification failed. Setup will be offered again next launch.' }
    Write-Host 'Setup complete. Use Run_Viewer.bat to start the viewer.'
    exit 0
} catch {
    Write-Host "ERROR: $($_.Exception.Message)" -ForegroundColor Red
    exit 1
} finally {
    if ($ownsLock) { Remove-Item -LiteralPath $lock -ErrorAction SilentlyContinue }
}
