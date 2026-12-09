param(
    [Parameter(Mandatory)] [ValidateSet('myc/shengxiang-112','myc/shengxiang-180')] [string] $Workspace,
    [Parameter(Mandatory)] [string] $OutputPath,
    [Parameter(Mandatory)] [ValidateSet('transfer', 'trace', 'observer-off', 'observer-r2')] [string] $Evidence
)

$ErrorActionPreference = 'Stop'
$coderCli = Join-Path $env:APPDATA 'Code/User/globalStorage/coder.coder-remote/coder.sage.org.ai/bin/coder-windows-amd64.exe'
$remoteRoot = '/var/tmp/exp2-state-turnover-20261208/runtime/exp2-a1-config/evidence'
$node = if ($Workspace.EndsWith('112')) { '112' } else { '180' }
$paths = if ($Evidence -eq 'transfer') {
    'rdma-validation-lbhnc-isolated'
} elseif ($Evidence -eq 'observer-off') {
    if ($node -eq '112') {
        'pilot-off-r1/P0/serve.log pilot-off-r1/P0/launch_commands.txt pilot-off-r1/pair0/proxy.log'
    } else {
        'pilot-off-r1/D0/serve.log pilot-off-r2/D0/serve.log pilot-off-r2/D0/launch_commands.txt instrumented/D0/serve.log'
    }
} elseif ($Evidence -eq 'observer-r2') {
    if ($node -eq '112') {
        'instrumentation-r2 calibration-on-r2/P0/trace calibration-on-r2/P0/serve.log calibration-on-r2/P1/trace calibration-on-r2/P1/serve.log calibration-on-r2/pair0/trace calibration-on-r2/pair1/trace calibration-on-r2/pair0/proxy.patch calibration-on-r2/pair1/proxy.patch'
    } else {
        'instrumentation-r2 calibration-on-r2/D0/trace calibration-on-r2/D0/serve.log calibration-on-r2/D1/trace calibration-on-r2/D1/serve.log'
    }
} elseif ($node -eq '112') {
    'instrumentation instrumented/P0/trace instrumented/P1/trace instrumented/pair0/trace instrumented/pair1/trace'
} else {
    'instrumentation instrumented/D0/trace instrumented/D1/trace'
}
$remoteCommand = "tar -czf - -C $remoteRoot $paths"
$destination = [IO.Path]::GetFullPath($OutputPath)
$partial = "$destination.partial"
if ((Test-Path -LiteralPath $destination) -or (Test-Path -LiteralPath $partial)) {
    throw "File already exists at $destination or $partial"
}

$start = [Diagnostics.ProcessStartInfo]::new($coderCli)
$start.UseShellExecute = $false
$start.CreateNoWindow = $true
$start.RedirectStandardOutput = $true
$start.RedirectStandardError = $true
foreach ($arg in @('--url','https://coder-9443.sage.org.ai','ssh','--disable-autostart',$Workspace,'--','bash','-c',"'$remoteCommand'")) {
    $start.ArgumentList.Add($arg)
}
$process = [Diagnostics.Process]::Start($start)
$errors = $process.StandardError.ReadToEndAsync()
$target = [IO.File]::Open($partial, [IO.FileMode]::CreateNew)
try {
    $process.StandardOutput.BaseStream.CopyTo($target)
    $target.Dispose()
    $process.WaitForExit()
    $stderrText = $errors.GetAwaiter().GetResult()
    if ($stderrText) { Write-Output $stderrText.TrimEnd() }
    if ($process.ExitCode -ne 0) { throw "Coder exited with status $($process.ExitCode)" }
    & tar.exe -tzf $partial | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "Invalid evidence archive from $Workspace" }
    Move-Item -LiteralPath $partial -Destination $destination
    Get-FileHash -LiteralPath $destination -Algorithm SHA256
} finally {
    $target.Dispose()
    $process.Dispose()
}
