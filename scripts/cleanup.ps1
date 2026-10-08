<#
.SYNOPSIS
  Removes a broken or half-installed LocalDoc Finder (for example after a killed install or an
  uninstall that left files behind). Safe to run more than once.

  Stops the running programs, deletes the startup tasks (current and pre-rename names) and removes
  the app folder under %LOCALAPPDATA%\LocalDocFinder. Your index and settings in
  %LOCALAPPDATA%\LocalDocFinderData are kept unless you pass -RemoveData.

  powershell -ExecutionPolicy Bypass -File scripts\cleanup.ps1
  powershell -ExecutionPolicy Bypass -File scripts\cleanup.ps1 -RemoveData
#>
param(
    [switch]$RemoveData   # also delete the index, settings and chat history
)

$ErrorActionPreference = "Continue"
$appRoot = Join-Path $env:LOCALAPPDATA "LocalDocFinder"
$dataRoot = Join-Path $env:LOCALAPPDATA "LocalDocFinderData"
$taskNames = @("LocalDocFinder Watcher", "LocalDocFinder Search", "VectorEmbed Watcher", "VectorEmbed Search")

foreach ($name in @("LocalDocFinder", "ldf", "Update")) {
    foreach ($process in Get-Process $name -ErrorAction SilentlyContinue) {
        # Only our own copies: an unrelated "Update" program must not be touched.
        if ($name -ne "Update" -or ($process.Path -like "$appRoot\*")) {
            Write-Host "Stopping $($process.Name) (pid $($process.Id))"
            Stop-Process -Id $process.Id -Force -ErrorAction SilentlyContinue
        }
    }
}

foreach ($task in $taskNames) {
    if (Get-ScheduledTask -TaskName $task -ErrorAction SilentlyContinue) {
        Write-Host "Removing startup task '$task'"
        Unregister-ScheduledTask -TaskName $task -Confirm:$false -ErrorAction SilentlyContinue
    }
}

if (Test-Path $appRoot) {
    Write-Host "Removing $appRoot"
    Remove-Item $appRoot -Recurse -Force -ErrorAction SilentlyContinue
    if (Test-Path $appRoot) { Write-Warning "Some files in $appRoot are still locked. Restart Windows and run this again." }
}

if ($RemoveData -and (Test-Path $dataRoot)) {
    Write-Host "Removing your data in $dataRoot"
    Remove-Item $dataRoot -Recurse -Force -ErrorAction SilentlyContinue
} elseif (Test-Path $dataRoot) {
    Write-Host "Kept your data in $dataRoot (add -RemoveData to delete it)."
}
Write-Host "Done. Ollama and its models are not touched."
