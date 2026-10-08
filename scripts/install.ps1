<#
.SYNOPSIS
  One-line installer: downloads the latest LocalDocFinder-win-Setup.exe from GitHub Releases and runs it.

  irm https://raw.githubusercontent.com/HarshaReddyVardhan/LocalDocFinder/main/scripts/install.ps1 | iex

  To pin a version:  & ([scriptblock]::Create((irm <url>))) -Version 0.2.0
#>
param(
    [string]$Repo = "HarshaReddyVardhan/LocalDocFinder",
    [string]$Version = ""   # default: latest release
)

$ErrorActionPreference = "Stop"
# Windows PowerShell 5.1 redraws a progress bar per chunk, which makes a large download look hung.
$ProgressPreference = "SilentlyContinue"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$api = if ($Version) { "https://api.github.com/repos/$Repo/releases/tags/v$Version" }
       else { "https://api.github.com/repos/$Repo/releases/latest" }
$release = Invoke-RestMethod -UseBasicParsing -Uri $api -Headers @{ "User-Agent" = "LocalDocFinder-installer" }
$asset = $release.assets | Where-Object { $_.name -eq "LocalDocFinder-win-Setup.exe" } | Select-Object -First 1
if (-not $asset) { throw "Release $($release.tag_name) has no LocalDocFinder-win-Setup.exe." }

$target = Join-Path $env:TEMP "LocalDocFinder-win-Setup.exe"
Write-Host "Downloading LocalDoc Finder $($release.tag_name)..."
Invoke-WebRequest -UseBasicParsing -Uri $asset.browser_download_url -OutFile $target

# GitHub reports "sha256:<hex>" for each asset; check it when present (older releases lack it).
$digest = $asset.PSObject.Properties["digest"]
if ($digest -and $digest.Value -match "^sha256:(?<hash>[0-9a-fA-F]{64})$") {
    $actual = (Get-FileHash -Algorithm SHA256 -Path $target).Hash
    if ($actual -ne $Matches["hash"]) {
        Remove-Item $target -ErrorAction SilentlyContinue
        throw "The downloaded installer does not match GitHub's SHA-256 for it. Nothing was run."
    }
    Write-Host "SHA-256 verified."
}
Write-Host "Running the installer (the build is unsigned, so SmartScreen may ask)..."
Start-Process -FilePath $target -Wait
Remove-Item $target -ErrorAction SilentlyContinue
