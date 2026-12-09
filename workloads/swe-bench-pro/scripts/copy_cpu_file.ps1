param(
    [Parameter(Mandatory)] [ValidateSet('Upload','Download')] [string] $Direction,
    [Parameter(Mandatory)] [string] $LocalPath,
    [Parameter(Mandatory)] [ValidatePattern('^[a-zA-Z0-9_.-]+(?:/[a-zA-Z0-9_.-]+)*$')] [string] $RemotePath,
    [ValidatePattern('^[a-fA-F0-9]{64}$')] [string] $ExpectedHash
)

$ErrorActionPreference = 'Stop'
if ($RemotePath.Split('/') -contains '..') { throw 'Remote path must stay in the EXP1 run directory' }
$root = '/root/pd-kv-transfer/runs/exp1-swe-taskflow-20261208-r1'
$path = "$root/$RemotePath"
$local = [IO.Path]::GetFullPath($LocalPath)
$coder = Join-Path $env:APPDATA 'Code/User/globalStorage/coder.coder-remote/coder.sage.org.ai/bin/coder-windows-amd64.exe'
$start = [Diagnostics.ProcessStartInfo]::new($coder)
$start.UseShellExecute = $false
$start.CreateNoWindow = $true
$start.RedirectStandardError = $true
$start.RedirectStandardOutput = $true
if ($Direction -eq 'Upload') {
    $ExpectedHash = (Get-FileHash -LiteralPath $local -Algorithm SHA256).Hash.ToLowerInvariant()
    $command = 'set -eu; umask 077; cat > "{0}.partial"; echo "{1}  {0}.partial" | sha256sum -c -; mv -f -- "{0}.partial" "{0}"' -f $path, $ExpectedHash
    $start.RedirectStandardInput = $true
} else {
    if (!$ExpectedHash) { throw 'An expected SHA-256 is required for downloads' }
    if (Test-Path -LiteralPath $local) { throw "Output already exists $local" }
    $command = 'exec cat -- "{0}"' -f $path
}
foreach ($arg in @('--url','https://coder-9443.sage.org.ai','ssh','--disable-autostart','myc/shengxiang-cpu','--','bash','-c',"'$command'")) {
    $start.ArgumentList.Add($arg)
}
$process = [Diagnostics.Process]::Start($start)
try {
    $errors = $process.StandardError.ReadToEndAsync()
    if ($Direction -eq 'Upload') {
        $stdout = $process.StandardOutput.ReadToEndAsync()
        $file = [IO.File]::OpenRead($local)
        try { $file.CopyTo($process.StandardInput.BaseStream) } finally { $file.Dispose(); $process.StandardInput.Dispose() }
    } else {
        $file = [IO.File]::Open("$local.partial", [IO.FileMode]::Create)
        try { $process.StandardOutput.BaseStream.CopyTo($file) } finally { $file.Dispose() }
    }
    $process.WaitForExit()
    if ($process.ExitCode -ne 0) { throw $errors.GetAwaiter().GetResult() }
    if ($Direction -eq 'Download') {
        if ((Get-FileHash -LiteralPath "$local.partial" -Algorithm SHA256).Hash -ne $ExpectedHash) { throw 'SHA-256 mismatch' }
        Move-Item -LiteralPath "$local.partial" -Destination $local
        Write-Output $local
    } else {
        Write-Output $stdout.GetAwaiter().GetResult().TrimEnd()
    }
} finally {
    $process.Dispose()
}
