# Start masterCompare automatically when you log in to Windows (hidden window, no browser).
#   .\autostart.ps1 -Install                 # this PC only
#   .\autostart.ps1 -Install -Share          # also reachable from other PCs (--host 0.0.0.0, no login!)
#   .\autostart.ps1 -Remove                  # undo
param([switch]$Install, [switch]$Remove, [switch]$Share)
$name = "masterCompare"
if ($Remove) { Unregister-ScheduledTask -TaskName $name -Confirm:$false; "removed"; return }
if (-not $Install) { "use -Install or -Remove"; return }
$py = (Get-Command python).Source
$dir = $PSScriptRoot
$args = "server.py --no-browser" + $(if ($Share) { " --host 0.0.0.0" } else { "" })
$action = New-ScheduledTaskAction -Execute $py -Argument $args -WorkingDirectory $dir
$trigger = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1)
Register-ScheduledTask -TaskName $name -Action $action -Trigger $trigger -Settings $settings -Force | Out-Null
"installed: starts at logon ($args) - http://localhost:8800"
