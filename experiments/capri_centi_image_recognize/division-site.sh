#!/usr/bin/env bash
# Usage: division-site.sh data   write runs/division97-typed-search/site/data.json once
#        division-site.sh serve [PORT]   serve the site on 127.0.0.1:PORT (default 8097),
#                                        refreshing data.json every minute
# The site plots every division run under runs/division97-typed-search from its train.log:
# progress, the sampled monitors (heldout, trainsample) and the answer loss of each logged
# training batch. data.json is generated; division-site/index.html is the page.
set -euo pipefail
cd -- "$(dirname -- "$0")"
root=runs/division97-typed-search
site=$root/site

data() {
    mkdir -p "$site"
    local tmp=$site/data.json.tmp
    {
        printf '{"generated":"%s","runs":[' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
        local first=1
        for log in "$root"/*/train.log; do
            [[ -f $log ]] || continue
            local dir name running updated
            dir=$(dirname -- "$log")
            name=$(basename -- "$dir")
            running=false
            pgrep -f -- "$dir/model.pt" >/dev/null && running=true
            updated=$(date -u -d "@$(stat -c %Y "$log")" +%Y-%m-%dT%H:%M:%SZ)
            ((first)) || printf ','
            first=0
            awk -v name="$name" -v running="$running" -v updated="$updated" '
                function field(key,   i, kv) {
                    for (i = 1; i <= NF; i++) { split($i, kv, "="); if (kv[1] == key) return kv[2] }
                    return ""
                }
                function num(v) { return v == "" ? "null" : v + 0 }
                /^operation=/ {
                    epochs = field("epochs"); batch = field("batch"); equations = field("train_equations")
                    reply = field("reply"); if (reply == "") reply = "image_first"
                }
                /^AdamW / { lr = field("peak_lr"); wd = field("wd"); micro = field("micro") }
                /^step=/ {
                    e = field("epoch") + 0
                    # The last batch of an epoch holds what is left of the training equations.
                    size = batch
                    if (e == int(e) && equations % batch) size = equations % batch
                    key = field("step")
                    if (key in seenStep) next
                    seenStep[key] = 1
                    s = sprintf("{\"step\":%d,\"epoch\":%.4f,\"answer_loss\":%.5f,\"examples_per_s\":%s", key, e, field("text_loss") / size, num(field("examples_per_s")))
                    if (field("operand_loss") != "") s = s sprintf(",\"operand_loss\":%.5f", field("operand_loss") / size)
                    steps[++nsteps] = s "}"
                    last_epoch = e; rate = field("examples_per_s")
                }
                /^(heldout|trainsample) / {
                    split_ = $1 == "heldout" ? "held-out" : "train"
                    key = field("epoch") "," split_
                    if (key in seenMonitor) next
                    seenMonitor[key] = 1
                    n = field("examples")
                    s = sprintf("{\"split\":\"%s\",\"epoch\":%d,\"correct\":%d,\"examples\":%d,\"answer_loss\":%.5f", split_, field("epoch"), field("text_correct"), n, field("text_loss") / n)
                    if (field("operands_read") != "") s = s sprintf(",\"operands_read\":%d,\"operand_loss\":%.5f", field("operands_read"), field("operand_loss") / n)
                    monitors[++nmonitors] = s "}"
                }
                /^split=hsf_4 / { final = sprintf("{\"examples\":%d,\"correct\":%d}", field("examples"), field("text_correct")) }
                END {
                    printf "{\"name\":\"%s\",\"reply\":\"%s\",\"lr\":%s,\"wd\":%s,\"micro\":%s,\"epochs\":%s,\"batch\":%s,", name, reply, num(lr), num(wd), num(micro), num(epochs), num(batch)
                    printf "\"equations\":%s,\"epoch\":%s,\"examples_per_s\":%s,\"running\":%s,\"updated\":\"%s\",", num(equations), num(last_epoch), num(rate), running, updated
                    printf "\"final\":%s,\"monitors\":[", (final == "" ? "null" : final)
                    for (i = 1; i <= nmonitors; i++) printf "%s%s", (i > 1 ? "," : ""), monitors[i]
                    printf "],\"steps\":["
                    for (i = 1; i <= nsteps; i++) printf "%s%s", (i > 1 ? "," : ""), steps[i]
                    printf "]}"
                }' "$log" $([[ -f $dir/eval.log ]] && echo "$dir/eval.log")
        done
        printf ']}\n'
    } >"$tmp"
    mv "$tmp" "$site/data.json"
}

case "${1:-}" in
data)
    data
    ;;
serve)
    port=${2:-8097}
    data
    cp division-site/index.html "$site/index.html"
    (while sleep 60; do data || true; done) &
    refresher=$!
    trap 'kill $refresher 2>/dev/null' EXIT
    echo "Serving http://127.0.0.1:$port/ from $site"
    busybox httpd -f -p "127.0.0.1:$port" -h "$site"
    ;;
*)
    echo 'Usage: division-site.sh data | serve [PORT]' >&2
    exit 2
    ;;
esac
