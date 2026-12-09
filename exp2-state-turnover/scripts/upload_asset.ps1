param(
    [Parameter(Mandatory)] [ValidateSet('myc/shengxiang-112','myc/shengxiang-180','myc/shengxiang-cpu')] [string] $Workspace,
    [Parameter(Mandatory)] [string] $Path,
    [Parameter(Mandatory)] [ValidatePattern('^[a-zA-Z0-9_.-]+$')] [string] $AssetName
)

$ErrorActionPreference = 'Stop'
$coderCli = Join-Path $env:APPDATA 'Code/User/globalStorage/coder.coder-remote/coder.sage.org.ai/bin/coder-windows-amd64.exe'
$assetPath = (Resolve-Path -LiteralPath $Path).Path
$checksum = (Get-FileHash -LiteralPath $assetPath -Algorithm SHA256).Hash.ToLowerInvariant()
$target = if ($Workspace -eq 'myc/shengxiang-cpu') {
    '/root/pd-kv-transfer/runs/exp2-a1-preflight-20261208/assets'
} else {
    '/var/tmp/exp2-state-turnover-20261208/runtime/inbox'
}

$remoteScript = 'set -eu; mkdir -p -- "{0}"; cd "{0}"; cat > "{1}.partial"; echo "{2}  {1}.partial" | sha256sum -c -; if [ ! -e "{1}" ]; then mv -- "{1}.partial" "{1}"; else echo "{2}  {1}" | sha256sum -c -; fi; stat -c "%s %n" "{1}"' -f $target, $AssetName, $checksum
for ($attempt = 1; $attempt -le 3; $attempt++) {
    $start = [System.Diagnostics.ProcessStartInfo]::new($coderCli)
    $start.UseShellExecute = $false
    $start.CreateNoWindow = $true
    $start.RedirectStandardInput = $true
    $start.RedirectStandardOutput = $true
    $start.RedirectStandardError = $true
    foreach ($arg in @('--url', 'https://coder-9443.sage.org.ai', 'ssh', '--disable-autostart', $Workspace, '--', 'bash', '-c', "'$remoteScript'")) {
        $start.ArgumentList.Add($arg)
    }
    $process = [System.Diagnostics.Process]::Start($start)
    $output = $process.StandardOutput.ReadToEndAsync()
    $errors = $process.StandardError.ReadToEndAsync()
    $asset = [System.IO.File]::OpenRead($assetPath)
    try {
        $asset.CopyTo($process.StandardInput.BaseStream)
    } catch {
        Write-Output $_.Exception.Message
    } finally {
        $asset.Dispose()
        $process.StandardInput.Dispose()
    }
    $process.WaitForExit()
    $stdoutText = $output.GetAwaiter().GetResult()
    $stderrText = $errors.GetAwaiter().GetResult()
    if ($stdoutText) { Write-Output $stdoutText.TrimEnd() }
    if ($stderrText) { Write-Output $stderrText.TrimEnd() }
    $code = $process.ExitCode
    $process.Dispose()
    if ($code -eq 0 -or $stderrText -notmatch ': EOF|TLS handshake timeout|connection reset') { exit $code }
}
exit $code
