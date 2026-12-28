"""Funnel text refreshed every 15 min -> RUN/funnel.txt (stdlib only). Also logs a one-line summary."""
import csv, glob, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from big_common import *
def rd(p): return list(csv.DictReader(open(p), delimiter="\t")) if os.path.exists(p) and os.path.getsize(p) else []
def cnt(rows, k, v="1"): return sum(1 for r in rows if r.get(k) == v)
def write():
    h = elapsed_h(); g = glob.glob(RUN + "/gen/shard*/GEN_DONE"); gf = glob.glob(RUN + "/gen/shard*/FAILED")
    nbb = sum(len(glob.glob(os.path.dirname(x) + "/complexes/*.pdb")) for x in g)
    ft = rd(RUN + "/filter_table.tsv"); mt = rd(RUN + "/master_table.tsv"); nf = len(glob.glob(RUN + "/filter/shard*/DONE"))
    ff = glob.glob(RUN + "/filter/shard*/FAILED"); nb = len(glob.glob(RUN + "/down/batch*/DONE")); nbf = glob.glob(RUN + "/down/batch*/FAILED")
    L = [f"N624 big run funnel, {utc()}  (T+{h:.2f} h of 50 h; gen stops T+26 h, all done T+46 h)",
         f"workers: gen W={read_int('gen_workers',4)}, planned shards {read_int('gen_nshards',168)-8} ({(read_int('gen_nshards',168)-8)*25} backbones); free disk {free_gb():.0f} GB",
         f"A generated: {len(g)} shards done, {nbb} backbones with complexes (+200 earlier in armB_rfd4, not included); failed shards {len(gf)}",
         f"B filter (raw, no relax): {nf} shards filtered, {len(ft)} backbones scored, failed shards {len(ff)}"]
    if ft:
        n = len(ft); L += [f"   fold_pass {cnt(ft,'fold_pass')} | bind_pass(filter1) {cnt(ft,'bind_pass')} | filter1 both {cnt(ft,'both_pass')} | alone-fold {cnt(ft,'alone_fold_pass1b')} | "
                           f"SASA N624>=0.75 {cnt(ft,'sasa_pass1b')} | PASS (survivors) {cnt(ft,'both_pass_1b')} = {100*cnt(ft,'both_pass_1b')/n:.1f} % (first 200: 9.5 %)",
                           f"   unscored (NaN E_raw): {sum(1 for r in ft if r.get('E_raw_per_res') in ('nan',''))}"]
    L.append(f"C-F downstream: {nb} batches done, failed batches {len(nbf)}, sequences in master table {len(mt)}")
    if mt:
        ok = [r for r in mt if r.get("status") == "ok"]; st = {}
        for r in mt: st[r["status"]] = st.get(r["status"], 0) + 1
        L += [f"   status: {st}  (empty/invalid rate {100*(len(mt)-len(ok))/len(mt):.1f} %)",
              f"   complete {len(ok)} | C/P ok {cnt(ok,'cp_ok')} | gate0.8 {cnt(ok,'gate_0.8')} | gate0.7 {cnt(ok,'gate_0.7')} | contact {cnt(ok,'contact_ok')} | E_N624<0 {cnt(ok,'E_n624_ok')} | "
              f"N624 buried>=0.75 {cnt(ok,'n624_buried_ok')} | fold proxies {cnt(ok,'fold_proxies_ok')} | bind {cnt(ok,'bind_pass')}",
              f"   FINAL both_pass@0.7 {cnt(ok,'both_pass_0.7')} | both_pass@0.8 {cnt(ok,'both_pass_0.8')}  (survivor backbones with >=1 passing sequence @0.7: "
              f"{len({r['source_design'] for r in ok if r.get('both_pass_0.7')=='1'})})"]
        by = {}
        for r in ok: by.setdefault(r.get("mpnn_model", "") + " T" + r.get("mpnn_T", "") + " " + r.get("mpnn_bias", ""), []).append(r)
        for k, v in by.items(): L.append(f"   settings [{k}]: {len(v)} seqs, both_pass@0.7 {cnt(v,'both_pass_0.7')}")
    # ETA
    rate = nbb / max(h, 1e-6)
    L.append(f"rates: generation {rate:.0f} backbones/h overall; ETA generation end {max(0,(read_int('gen_nshards',168)-8)*25-nbb)/max(rate,1):.1f} h (capped T+26 h)")
    for st in ("gen", "filter", "down"): L.append(f"stage {st}: {'FINISHED' if os.path.exists(f'{STATE}/{st}.finished') else 'running'}")
    open(RUN + "/funnel.txt.tmp", "w").write("\n".join(L) + "\n"); os.replace(RUN + "/funnel.txt.tmp", RUN + "/funnel.txt")
    log("report", f"funnel refreshed: backbones {nbb}, survivors {cnt(ft,'both_pass_1b')}, sequences {len(mt)}, both_pass@0.7 {cnt([r for r in mt if r.get('status')=='ok'],'both_pass_0.7')}")
def main():
    t0()
    while True:
        try: write()
        except Exception as e: log("report", f"error {e!r}")
        if all(os.path.exists(f"{STATE}/{s}.finished") for s in ("gen", "filter", "down")): break
        time.sleep(900)
    open(STATE + "/report.finished", "w").write(utc())
if __name__ == "__main__": main()
