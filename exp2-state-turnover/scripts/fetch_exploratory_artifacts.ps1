param(
    [Parameter(Mandatory)] [string] $Destination,
    [Parameter(Mandatory)] [ValidatePattern('^[a-fA-F0-9]{64}$')] [string] $ExpectedSha256
)

$ErrorActionPreference = 'Stop'
$file = [IO.Path]::GetFullPath($Destination)
$pending = "$file.partial"
if ((Test-Path -LiteralPath $file) -or (Test-Path -LiteralPath $pending)) {
    throw "Output already exists at $file or $pending"
}
$coderCli = Join-Path $env:APPDATA 'Code/User/globalStorage/coder.coder-remote/coder.sage.org.ai/bin/coder-windows-amd64.exe'
$start = [Diagnostics.ProcessStartInfo]::new($coderCli)
$start.UseShellExecute = $false
$start.CreateNoWindow = $true
$start.RedirectStandardOutput = $true
$start.RedirectStandardError = $true
foreach ($arg in @('--url','https://coder-9443.sage.org.ai','ssh','--disable-autostart','myc/shengxiang-cpu','--','cat','/root/pd-kv-transfer/runs/exp2-a1-exploratory-20261208-r1/report-artifacts.tar.gz')) {
    $start.ArgumentList.Add($arg)
}
$process = [Diagnostics.Process]::Start($start)
$errors = $process.StandardError.ReadToEndAsync()
$output = [IO.File]::Open($pending, [IO.FileMode]::CreateNew)
try {
    $process.StandardOutput.BaseStream.CopyTo($output)
    $output.Dispose()
    $process.WaitForExit()
    $message = $errors.GetAwaiter().GetResult()
    if ($process.ExitCode -ne 0) { throw "Coder exited $($process.ExitCode) $message" }
    if ((Get-FileHash -LiteralPath $pending -Algorithm SHA256).Hash -ne $ExpectedSha256) {
        throw "SHA-256 mismatch for $pending"
    }
    Move-Item -LiteralPath $pending -Destination $file
    Write-Output $file
} finally {
    $output.Dispose()
    $process.Dispose()
}
