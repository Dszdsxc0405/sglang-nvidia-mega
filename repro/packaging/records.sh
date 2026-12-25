#!/usr/bin/env bash
# Archive a closed campaign. Check the staged copy, then compare to the original.
set -euo pipefail
umask 077
export PYTHONDONTWRITEBYTECODE=1
cd "$(dirname "$0")/../.."
id=${1:?provide run name or NO_RUN}
state=${2:-COMPLETE}
machine=${3:-b300}
[[ $# -le 3 && ($machine == h100 || $machine == b300) ]]
[[ $id =~ ^[0-9]{8}T[0-9]{6}-${machine}-quick$ || $id == NO_RUN ]]
[[ $state == COMPLETE || $state == INCOMPLETE ]]
[[ $id != NO_RUN || $state == INCOMPLETE ]]
R=$(
    cd repro
    MACHINE="$machine"
    source env/paths.sh
    realpath -e -- "$RESULTS"
)
if [[ ! -s "$R/RUNS.md" ]]; then
    echo "Fill $R/RUNS.md with the campaign summary first" >&2
    exit 1
fi
if [[ "$id" != NO_RUN ]]; then
    test -d "$R/$machine/$id"
fi
dest=$(mktemp -d "$PWD/../${machine}-artifacts.XXXXXXXX")
dest=$(realpath "$dest")
p="$dest/payload"
mkdir -p "$p/results"
cp "$R/RUNS.md" "$p/"
printf '%s %s\n' "$state" "$id" > "$p/STATUS"
for item in "$machine" logs plan assets.json verified.json model-preparation.json; do
    if [[ -e "$R/$item" ]]; then
        cp -a "$R/$item" "$p/results/"
    fi
done
cp -a --parents repro/configs/{quick,workloads}.json repro/env/{"$machine".lock,upstream.sha256} \
    repro/manifests/{"$machine",inputs.sha256,sources.json,model.json} "$p/"
cp -a --parents repro/analysis/{offline.py,offline_power.py,README.md} "$p/"
cp -a --parents repro/packaging/records.sh "$p/"
cp -a --parents repro/docs/delivery.md "$p/"
if [[ $machine == h100 ]]; then
    cp -a --parents repro/manifests/h100.json "$p/"
fi
cd "$p"
unexpected=$(find . ! -type d ! -type f -print -quit)
if [[ -n $unexpected ]]; then
    echo "Unexpected link or special file $unexpected" >&2
    exit 1
fi
if [[ $state == COMPLETE ]]; then
    python3 - "$id" "$machine" <<'PY'
import hashlib, json, sys
from pathlib import Path

def need(path):
    if not path.is_file() or not path.stat().st_size:
        sys.exit(f"缺文件或空文件 {path}")
    return path

def read(path):
    return json.loads(need(path).read_text())

def check(ok, path):
    if not ok:
        sys.exit(f"结果检查失败 {path}")

r = Path("results")
run = r / sys.argv[2] / sys.argv[1]
for name in ["system.json", "run.json", "metrics.json", "rounds.csv", "report.md"]:
    need(run / name)
check((run / "COMPLETE").is_file(), run)
metrics = read(run / "metrics.json")
rows = {(w["round"], w["workload"]): w for w in metrics["windows"]}
check(metrics["machine"] == sys.argv[2] and metrics["errors"] == 0, run)
if sys.argv[2] == 'h100':
    check(metrics['mode']=='h100-quick' and len(rows)==14 and len(metrics['pairs'])==7, run)
    for key, workload in rows:
        point = run / key / workload
        for name in ["requests.jsonl","power.csv","ownership.jsonl","window.json"]:
            need(point/name)
        for name in ["command.json","info.json","server.log","stop.json"]:
            need(point.parent/name)
    sys.exit()
need(run / "quality.json")
check(read(r / "assets.json")["status"] == "verified", r / "assets.json")
need(r / "verified.json")
need(r / "plan/switch.diff")
servers = read(r / "plan/b300-quick.json")["servers"]
check(metrics["machine"] == "b300" and metrics["mode"] == "b300-quick" and metrics["errors"] == 0, run)
check(len(servers) == 4 and len(rows) == 26 and len(metrics["pairs"]) == 13, run)
for server in servers:
    folder = run / server["name"]
    check((folder / "PASS").is_file(), folder)
    for name in ["command.json", "info.json", "activation.json", "server.log", "stop.json"]:
        need(folder / name)
    for workload in server["sets"]:
        point = folder / workload
        row = rows[server["name"], workload]
        raw = need(point / "requests.jsonl")
        check(row["failed"] == 0 and row["success"] > 0, point)
        check(hashlib.sha256(raw.read_bytes()).hexdigest() == row["output_sha256"], raw)
        window = read(point / "window.json")
        check(len(set(window["gpus"])) == 4 and 0 <= window["log_begin"] < window["log_end"]
              <= (folder / "server.log").stat().st_size, point)
        check(read(point / "evidence.json")["valid"], point)
        need(point / "power.csv")
        need(point / "ownership.jsonl")
        if workload == "gsm8k_200":
            need(point / "grade.json")
            need(point / "scores.json")
PY
    python3 -B repro/analysis/offline.py "results/$machine/$id" --out "metrics/$id"
    test -s "metrics/$id/fields.csv"
    test -s "metrics/$id/quality.json"
    test -s "metrics/$id/report.md"
    python3 - "$id" <<'PY'
import json, sys
from pathlib import Path

quality = json.loads((Path('metrics') / sys.argv[1] / 'quality.json').read_text())
counts = quality['counts']
if counts['counter_ok'] != counts['windows'] or not counts['pairs']:
    sys.exit('Missing energy evidence or pairs. Preserve as INCOMPLETE and investigate.')
print('QUALITY', quality['status'])
PY
elif [[ $id != NO_RUN && -s "results/$machine/$id/run.json" ]]; then
    rc=0
    python3 -B repro/analysis/offline.py "results/$machine/$id" --out "metrics/$id" --diagnostic || rc=$?
    echo "INCOMPLETE diagnostic exit=$rc" >> STATUS
fi
find . -type f -print0 | sort -z | xargs -0 sha256sum > "$dest/SHA256SUMS"
mv "$dest/SHA256SUMS" .
cd "$dest"
file="${machine^^}-$id-$state.tar.gz"
tar -czf "$file" payload
sha256sum "$file" > "$file.sha256"
sha256sum -c "$file.sha256"
mkdir verify
tar -xzf "$file" -C verify
(cd verify/payload && sha256sum --quiet -c SHA256SUMS)
diff -qr payload verify/payload
if [[ -d "$R/$machine" ]]; then
    diff -qr "$R/$machine" "verify/payload/results/$machine"
fi
stat --format="%s bytes  %n" "$dest/$file" "$dest/$file.sha256"
cat "$file.sha256"
if [[ -f "verify/payload/metrics/$id/quality.json" ]]; then
    echo "Metrics: $dest/verify/payload/metrics/$id/"
fi
