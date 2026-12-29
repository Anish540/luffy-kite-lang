# Release download URL. Point LUFFY_RELEASE_URL at another release or mirror.
$ReleaseUrl = if ($env:LUFFY_RELEASE_URL) { $env:LUFFY_RELEASE_URL.TrimEnd("/") } else { "https://github.com/Anish540/luffy-kite-lang/releases/latest/download" }
$AssetName = "luffy-x86_64-pc-windows-msvc.zip"
$InstallDir = if ($env:LUFFY_INSTALL_DIR) { $env:LUFFY_INSTALL_DIR } else { Join-Path $env:LOCALAPPDATA "Luffy\bin" }

$ErrorActionPreference = "Stop"
$TempRoot = Join-Path ([System.IO.Path]::GetTempPath()) ("luffy-install-" + [guid]::NewGuid().ToString("N"))
$Unpacked = Join-Path $TempRoot "unpacked"

try {
    New-Item -ItemType Directory -Force -Path $TempRoot | Out-Null
    $Archive = Join-Path $TempRoot $AssetName
    $Url = "$ReleaseUrl/$AssetName"

    Write-Host "Downloading $Url"
    Invoke-WebRequest -Uri $Url -OutFile $Archive -UseBasicParsing

    Expand-Archive -LiteralPath $Archive -DestinationPath $Unpacked -Force
    $Binary = Get-ChildItem -LiteralPath $Unpacked -Recurse -File -Filter "luffy.exe" |
        Select-Object -First 1
    if (-not $Binary) {
        throw "the release archive does not contain a luffy.exe binary"
    }

    New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
    $Destination = Join-Path $InstallDir "luffy.exe"
    Copy-Item -LiteralPath $Binary.FullName -Destination $Destination -Force
    Write-Host "Installed Luffy to $Destination"

    $UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
    $OnPath = $UserPath -and (($UserPath -split ";") -contains $InstallDir)
    if (-not $OnPath) {
        Write-Host "Add $InstallDir to your PATH, then open a new terminal:"
        Write-Host "  `$env:Path = `"$InstallDir;`$env:Path`""
    }
} finally {
    Remove-Item -LiteralPath $TempRoot -Recurse -Force -ErrorAction SilentlyContinue
}
