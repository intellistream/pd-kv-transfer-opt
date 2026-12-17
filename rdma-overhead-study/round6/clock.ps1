param([string]$arm,[string]$node,[Parameter(Mandatory)][string]$ip)
$cli="$env:APPDATA\Code\User\globalStorage\coder.coder-remote\coder.sage.org.ai\bin\coder-windows-amd64.exe"
$url="https://coder-9443.sage.org.ai"

$challenge=[guid]::NewGuid().ToString("N")
$b=[Convert]::ToBase64String([IO.File]::ReadAllBytes("$PSScriptRoot/../round2/measure_clock.py"))
$r="rdma-overhead-r6-20261217-r1"
$port=& $cli --url $url ssh --disable-autostart myc/shengxiang-$node -- "cd /var/tmp/$r && echo $b|base64 -d >code/clock.py; nohup setsid python3 code/clock.py $ip $challenge </dev/null >$arm/clock.log 2>&1 & sleep 1; head -1 $arm/clock.log"
if ($port -notmatch '^\d+$') {throw 'clock unavailable'}
& $cli --url $url ssh --disable-autostart myc/shengxiang-cpu -- "cd /root/pd-kv-transfer/runs/$r && echo $b|base64 -d >code/clock$node.py; python3 code/clock$node.py $ip $challenge --port $port >$arm/clock-$node-after.jsonl && wc -l $arm/clock-$node-after.jsonl"
