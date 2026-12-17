set -eu
cd /root/pd-kv-transfer/runs/rdma-overhead-r6-20261217-r1
base=../rdma-overhead-r2-20261211-r1/code
mkdir -p analysis-code
sed 's/1800 \*/600 */g' "$base/analyze_rdma.py" >analysis-code/analyze_rdma.py
base=analysis-code
sed "s/if e\['kind'\]=='get'\]/if e['kind']=='get' and e['engine_id'].startswith('P')]/" code/analyze.py >analysis-code/analyze.py
sed -e 's/==16 and sum(registered.values())==2\*\*40/==8 and sum(registered.values())==2**39/' -e 's/range(8)/range(4)/g' -e "/side=cid\[0\]\[0\]; kind=/a\    if side=='D' and kind=='get':continue" code/analyze_store.py >analysis-code/analyze_store.py
python3 analysis-code/analyze.py "$1" --base-code "$base"
python3 analysis-code/analyze_store.py "$1" analysis "$base"
python3 code/extract.py "$1"
