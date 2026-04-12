<#
.SYNOPSIS
    Sincronizza il progetto Q-uper Mario con il cluster DMI UniCT.

.DESCRIPTION
    Upload del codice sorgente al cluster, download dei risultati (checkpoints,
    log, plot) dopo il training.

.PARAMETER Action
    upload              — Carica il progetto sul cluster
    download            — Scarica tutto (checkpoints + logs)
    download-checkpoints — Solo checkpoints (modelli .chkpt)
    download-logs       — Solo log SLURM e metriche
    push                — Carica un singolo file/cartella
    pull                — Scarica un singolo file/cartella

.PARAMETER Path
    Percorso relativo per push/pull (es. "src/agent.py" o "cluster/")

.EXAMPLE
    .\sync_cluster.ps1 -Action upload
    .\sync_cluster.ps1 -Action download
    .\sync_cluster.ps1 -Action download-checkpoints
    .\sync_cluster.ps1 -Action push -Path "cluster/train.sh"
    .\sync_cluster.ps1 -Action pull -Path "checkpoints"
#>
param(
    [Parameter(Mandatory = $true)]
    [ValidateSet("upload", "download", "download-checkpoints", "download-logs", "push", "pull")]
    [string]$Action,

    [Parameter(Mandatory = $false)]
    [string]$Path
)

$CLUSTER_USER = "bllgpp02h24c351g"
$CLUSTER_HOST = "gcluster.dmi.unict.it"
$REMOTE  = "${CLUSTER_USER}@${CLUSTER_HOST}:~/Q-uper_Mario"
$SSH_TARGET = "${CLUSTER_USER}@${CLUSTER_HOST}"
$LOCAL   = $PSScriptRoot

# Dirs to exclude from download (evita duplicazioni da symlink)
$TAR_EXCLUDES = @("--exclude=__pycache__")

function Download-RemoteDir($remoteSubpath, $localDest) {
    New-Item -ItemType Directory -Force -Path $localDest | Out-Null
    $excludeArgs = $TAR_EXCLUDES -join " "
    ssh $SSH_TARGET "cd ~/Q-uper_Mario && tar cf - $excludeArgs $remoteSubpath" | tar xvf - -C "$LOCAL"
}

function Upload {
    Write-Host "Uploading project to cluster..." -ForegroundColor Cyan

    # Clean __pycache__ before upload
    Write-Progress -Activity "Upload" -Status "Cleaning __pycache__..." -PercentComplete 0
    Get-ChildItem -Path $LOCAL -Directory -Recurse -Filter "__pycache__" |
        Remove-Item -Recurse -Force -ErrorAction SilentlyContinue

    # Ensure remote directory structure exists
    Write-Progress -Activity "Upload" -Status "Creating remote directories..." -PercentComplete 2
    ssh $SSH_TARGET "mkdir -p ~/Q-uper_Mario/{logs,checkpoints,cluster}"

    # Collect all items to upload
    # NOTE: "checkpoints" and "eval_results" are excluded (generated on cluster)
    $items = @(
        "src",
        "cluster",
        "train.py",
        "train_fast.py",
        "train_live.py",
        "evaluate.py",
        "record_video.py",
        "plot_metrics.py",
        "watch.py",
        "pyproject.toml",
        "README.md"
    )

    # Build flat list of (localPath, remotePath) pairs
    $files = [System.Collections.Generic.List[object]]::new()
    $dirsToClean = [System.Collections.Generic.List[string]]::new()

    foreach ($item in $items) {
        $localPath = Join-Path $LOCAL $item
        if (-not (Test-Path $localPath)) {
            Write-Host "  [SKIP] $item (not found)" -ForegroundColor Yellow
            continue
        }
        if (Test-Path $localPath -PathType Container) {
            # Track top-level dirs for remote cleanup
            $parent = Split-Path $item
            if (-not $parent) {
                $dirsToClean.Add($item)
            }
            # Enumerate all files in directory recursively
            Get-ChildItem -Path $localPath -File -Recurse | ForEach-Object {
                $relPath = $_.FullName.Substring($LOCAL.Length + 1) -replace '\\', '/'
                $files.Add(@{ Local = $_.FullName; Remote = $relPath })
            }
        } else {
            $files.Add(@{ Local = $localPath; Remote = $item })
        }
    }

    # Clean remote top-level dirs before uploading (fresh copy)
    if ($dirsToClean.Count -gt 0) {
        $rmCmd = ($dirsToClean | ForEach-Object { "rm -rf ~/Q-uper_Mario/$_" }) -join "; "
        ssh $SSH_TARGET $rmCmd
        $mkCmd = ($dirsToClean | ForEach-Object { "mkdir -p ~/Q-uper_Mario/$_" }) -join "; "
        ssh $SSH_TARGET $mkCmd
    }

    # Ensure all remote subdirectories exist (batch)
    $remoteDirs = $files | ForEach-Object {
        $d = (Split-Path $_.Remote) -replace '\\', '/'
        if ($d) { "~/Q-uper_Mario/$d" }
    } | Sort-Object -Unique
    if ($remoteDirs.Count -gt 0) {
        $mkdirCmd = "mkdir -p " + ($remoteDirs -join " ")
        ssh $SSH_TARGET $mkdirCmd
    }

    # Upload files one by one with granular progress
    $total = $files.Count
    for ($i = 0; $i -lt $total; $i++) {
        $f = $files[$i]
        $pct = [int](($i / $total) * 100)
        $name = $f.Remote
        Write-Progress -Activity "Upload" `
            -Status "[$($i + 1)/$total] $name" `
            -PercentComplete $pct

        scp -q $f.Local "${REMOTE}/$($f.Remote)"
    }

    Write-Progress -Activity "Upload" -Completed
    Write-Host "Upload complete ($total files)." -ForegroundColor Green
}

function DownloadAll {
    Write-Host "Downloading all outputs from cluster..." -ForegroundColor Cyan

    Write-Progress -Activity "Download" -Status "[1/2] checkpoints..." -PercentComplete 0
    DownloadCheckpoints

    Write-Progress -Activity "Download" -Status "[2/2] logs..." -PercentComplete 50
    DownloadLogs

    Write-Progress -Activity "Download" -Completed
    Write-Host "Download complete." -ForegroundColor Green
}

function DownloadCheckpoints {
    Write-Progress -Activity "Download" -Status "Downloading checkpoints..." -PercentComplete 0
    $dest = Join-Path $LOCAL "checkpoints"
    Download-RemoteDir "checkpoints" $dest
    Write-Progress -Activity "Download" -Completed
    Write-Host "  -> saved to checkpoints\" -ForegroundColor Gray
}

function DownloadLogs {
    Write-Progress -Activity "Download" -Status "Downloading logs..." -PercentComplete 0
    $dest = Join-Path $LOCAL "logs"
    Download-RemoteDir "logs" $dest
    Write-Progress -Activity "Download" -Completed
    Write-Host "  -> saved to logs\" -ForegroundColor Gray
}

function Push {
    if (-not $Path) {
        Write-Host "Usage: .\sync_cluster.ps1 -Action push -Path <file-or-folder>" -ForegroundColor Red
        return
    }
    $localPath = Join-Path $LOCAL $Path
    if (-not (Test-Path $localPath)) {
        Write-Host "Not found: $Path" -ForegroundColor Red
        return
    }
    $remotePath = $Path -replace '\\', '/'
    # Ensure remote parent directory exists
    $remoteDir = ($remotePath | Split-Path) -replace '\\', '/'
    if ($remoteDir) {
        ssh $SSH_TARGET "mkdir -p ~/Q-uper_Mario/$remoteDir"
    }
    if (Test-Path $localPath -PathType Container) {
        ssh $SSH_TARGET "mkdir -p ~/Q-uper_Mario/$remotePath"
        scp -rq "$localPath/." "${REMOTE}/$remotePath/"
    } else {
        scp -q $localPath "${REMOTE}/$remotePath"
    }
    Write-Host "Pushed $Path -> cluster" -ForegroundColor Green
}

function Pull {
    if (-not $Path) {
        Write-Host "Usage: .\sync_cluster.ps1 -Action pull -Path <file-or-folder>" -ForegroundColor Red
        return
    }
    $remotePath = $Path -replace '\\', '/'
    $localPath = Join-Path $LOCAL $Path
    # Ensure local parent directory exists
    $localDir = Split-Path $localPath
    if ($localDir) {
        New-Item -ItemType Directory -Force -Path $localDir | Out-Null
    }
    scp -rq "${REMOTE}/$remotePath" $localPath
    Write-Host "Pulled $Path <- cluster" -ForegroundColor Green
}

switch ($Action) {
    "upload"                { Upload }
    "download"              { DownloadAll }
    "download-checkpoints"  { DownloadCheckpoints }
    "download-logs"         { DownloadLogs }
    "push"                  { Push }
    "pull"                  { Pull }
}
