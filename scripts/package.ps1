param(
    [Parameter(Mandatory = $true)]
    [ValidatePattern('^[A-Za-z0-9_-]+$')]
    [string]$Team
)

$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Push-Location $ProjectRoot

try {
    $requiredPaths = @(
        'dvc.lock',
        'data/raw/bike_sharing.csv',
        'data/processed/train.csv',
        'data/processed/test.csv',
        'models/production/model.joblib',
        'reports/metrics.json',
        'reports/drift_report.html'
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
    if ($LASTEXITCODE -ne 0 -or $gitStatus) {
        throw 'Commit all project changes before creating the delivery ZIP.'
    }

    $archivePath = Join-Path $ProjectRoot "201126_MLO_team_$Team.zip"
    if (Test-Path $archivePath) {
        throw "Archive already exists: $archivePath"
    }

    $include = @(
        '.dvc', '.dvcignore', '.gitignore', 'dvc.yaml', 'dvc.lock', 'params.yaml',
        'pyproject.toml', 'README.md', 'Dockerfile', 'docker-compose.yml',
        'src', 'tests', 'scripts', 'data', 'models', 'reports'
    ) | Where-Object { Test-Path $_ }
    $optionalArtifacts = @('mlflow.db', 'mlartifacts') | Where-Object { Test-Path $_ }
    Compress-Archive -Path ($include + $optionalArtifacts) -DestinationPath $archivePath -CompressionLevel Optimal
    Write-Output "Created $archivePath"
}
finally {
    Pop-Location
}