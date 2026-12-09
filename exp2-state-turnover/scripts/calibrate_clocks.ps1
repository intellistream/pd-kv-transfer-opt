param(
    [Parameter(Mandatory)] [ValidateSet('myc/shengxiang-112','myc/shengxiang-180','myc/shengxiang-cpu')] [string] $Workspace,
    [Parameter(Mandatory)] [string] $OutputPath
)

$ErrorActionPreference = 'Stop'
$coderCli = Join-Path $env:APPDATA 'Code/User/globalStorage/coder.coder-remote/coder.sage.org.ai/bin/coder-windows-amd64.exe'
$python = 'import socket, sys, time; [(print(time.time_ns(), time.monotonic_ns(), socket.gethostname(), flush=True)) for _ in sys.stdin]'
$start = [Diagnostics.ProcessStartInfo]::new($coderCli)
$start.UseShellExecute = $false
$start.CreateNoWindow = $true
$start.RedirectStandardInput = $true
$start.RedirectStandardOutput = $true
$start.RedirectStandardError = $true
foreach ($arg in @('--url','https://coder-9443.sage.org.ai','ssh','--disable-autostart',$Workspace,'--','python3','-u','-c',"'$python'")) {
    $start.ArgumentList.Add($arg)
}
$process = [Diagnostics.Process]::Start($start)
$errors = $process.StandardError.ReadToEndAsync()
$samples = [Collections.Generic.List[object]]::new()
$epochTicks = [DateTimeOffset]::UnixEpoch.UtcTicks
try {
    for ($sample = 0; $sample -lt 13; $sample++) {
        $wallStart = ([DateTimeOffset]::UtcNow.UtcTicks - $epochTicks) * 100L
        $monoStart = [Diagnostics.Stopwatch]::GetTimestamp()
        $process.StandardInput.WriteLine('sample')
        $process.StandardInput.Flush()
        $reply = $process.StandardOutput.ReadLineAsync()
        if (!$reply.Wait(25000)) { throw "Clock sample timed out for $Workspace" }
        $monoEnd = [Diagnostics.Stopwatch]::GetTimestamp()
        $wallEnd = ([DateTimeOffset]::UtcNow.UtcTicks - $epochTicks) * 100L
        if ($reply.Result -notmatch '^(\d+) (\d+) (\S+)$') { throw "Invalid clock response from $Workspace" }
        if ($sample -eq 0) { continue }
        $remote = [long] $Matches[1]
        $roundtrip = [long] (($monoEnd - $monoStart) * 1e9 / [Diagnostics.Stopwatch]::Frequency)
        $samples.Add([ordered]@{
            workspace = $Workspace
            remote_host = $Matches[3]
            remote_wall_ns = $remote
            remote_monotonic_ns = [long] $Matches[2]
            reference_begin_wall_ns = $wallStart
            reference_end_wall_ns = $wallEnd
            roundtrip_ns = $roundtrip
            offset_lower_ns = $remote - $wallEnd
            offset_upper_ns = $remote - $wallStart
            reference_wall_elapsed_minus_monotonic_ns = $wallEnd - $wallStart - $roundtrip
        })
    }
    $process.StandardInput.Close()
    if (!$process.WaitForExit(5000)) { throw "Clock sample process did not exit for $Workspace" }
    if ($process.ExitCode -ne 0) { throw $errors.GetAwaiter().GetResult() }
    $samples | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $OutputPath -Encoding utf8
    $fastest = $samples | Sort-Object -Property roundtrip_ns | Select-Object -First 1
    $fastest | ConvertTo-Json -Compress
} finally {
    if (!$process.HasExited) { $process.Kill(); $process.WaitForExit() }
    $process.Dispose()
}
