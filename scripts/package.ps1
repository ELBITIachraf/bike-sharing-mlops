param(
    [Parameter(Mandatory = $true)]
    [ValidatePattern('^[A-Za-z0-9_-]+$')]
    [string]$Team,
    [switch]$AllowUncommitted
)

$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$snapshotDir = $null
Push-Location $ProjectRoot

try {
    $requiredPaths = @(
        'dvc.lock',
        'data/raw/bike_sharing.csv',
        'data/processed/train.csv',
        'data/processed/test.csv',
        'models/production/model.joblib',
        'reports/metrics.json',
        'reports/drift_report.html',
        'mlflow.db',
        'mlruns'
    )
    foreach ($path in $requiredPaths) {
        if (-not (Test-Path $path)) {
            throw "Missing required deliverable: $path. Run the DVC pipeline first."
        }
    }

    $dvcStatus = & python -m dvc status 2>&1
    if ($LASTEXITCODE -ne 0 -or ($dvcStatus -join "`n") -notmatch 'up to date') {
        throw "DVC is not clean:`n$($dvcStatus -join "`n")"
    }

    $gitStatus = & git status --porcelain
    if ($LASTEXITCODE -ne 0) {
        throw 'Unable to check Git status.'
    }
    if ($gitStatus -and -not $AllowUncommitted) {
        throw 'Commit all project changes before creating the delivery ZIP.'
    }
    if ($gitStatus) {
        Write-Warning 'Packaging uncommitted changes. Commit them before the final delivery.'
    }

    $archivePath = Join-Path $ProjectRoot "201126_MLO_team_$Team.zip"
    if (Test-Path $archivePath) {
        throw "Archive already exists: $archivePath"
    }

    $include = @(
        '.git', '.dvc', '.dvcignore', '.gitignore', '.python-version', 'dvc.yaml', 'dvc.lock', 'params.yaml',
        'pyproject.toml', 'README.md', 'Dockerfile', 'docker-compose.yml',
        'src/bike_sharing', 'tests', 'scripts/package.ps1', 'scripts/portable_mlflow.py',
        'data', 'models', 'reports/metrics.json', 'reports/drift_report.html', 'mlruns', 'mlartifacts'
    ) | Where-Object { Test-Path $_ }
    $snapshotDir = Join-Path ([System.IO.Path]::GetTempPath()) ("bike-sharing-mlflow-" + [guid]::NewGuid())
    New-Item -ItemType Directory -Path $snapshotDir | Out-Null
    $snapshotPath = Join-Path $snapshotDir 'mlflow.db'
    & python -c "import sqlite3, sys; source = sqlite3.connect(sys.argv[1]); target = sqlite3.connect(sys.argv[2]); source.backup(target); target.close(); source.close()" 'mlflow.db' $snapshotPath
    if ($LASTEXITCODE -ne 0) {
        throw 'Failed to create a consistent MLflow database snapshot.'
    }
    & python (Join-Path $ProjectRoot 'scripts/portable_mlflow.py') --relativize $snapshotPath
    if ($LASTEXITCODE -ne 0) {
        throw 'Failed to make MLflow artifact locations relative.'
    }

    Add-Type -AssemblyName System.IO.Compression
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $rootPrefix = (Resolve-Path $ProjectRoot).Path.TrimEnd('\') + '\'
    $archive = [System.IO.Compression.ZipFile]::Open($archivePath, [System.IO.Compression.ZipArchiveMode]::Create)
    try {
        foreach ($path in $include) {
            $item = Get-Item -LiteralPath $path -Force
            $files = if ($item.PSIsContainer) {
                Get-ChildItem -LiteralPath $item.FullName -File -Recurse -Force |
                    Where-Object { $_.FullName -notmatch '\\__pycache__\\' }
            } else { @($item) }
            foreach ($file in $files) {
                $entryName = $file.FullName.Substring($rootPrefix.Length).Replace('\', '/')
                [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile(
                    $archive, $file.FullName, $entryName, [System.IO.Compression.CompressionLevel]::Optimal
                ) | Out-Null
            }
        }
        [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile(
            $archive, $snapshotPath, 'mlflow.db', [System.IO.Compression.CompressionLevel]::Optimal
        ) | Out-Null
    }
    catch {
        $archive.Dispose()
        $archive = $null
        Remove-Item -LiteralPath $archivePath -Force -ErrorAction SilentlyContinue
        throw
    }
    finally {
        if ($archive) { $archive.Dispose() }
    }
    Write-Output "Created $archivePath"
}
finally {
    if ($snapshotDir -and (Test-Path $snapshotDir)) {
        Remove-Item -LiteralPath $snapshotDir -Recurse -Force
    }
    Pop-Location
}