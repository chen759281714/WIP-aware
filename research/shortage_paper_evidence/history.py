"""Read historical screening diagnostics and replay their lexicographic choices."""
from collections import Counter, defaultdict
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data.generate_wip_hfsp_benchmark import hierarchical_rank_key
from .freeze import CANDIDATES, FORMAL, HERE, dump, read

OUT = HERE / "results"
LOW_WIP_LEVELS = ("L25", "L33", "L50")


def by_id(rows):
    return {r["candidate_id"]: r for r in rows}


def original_diagnostics(phase):
    return by_id(read(path) for path in sorted((CANDIDATES / "diagnostics" / phase).glob("*.json")))


def manifest(root, name):
    return read(root / "manifests" / (name + ".json"))


def describe(rows):
    return {key: dict(n=len(values), mean=statistics.fmean(values),
                      median=statistics.median(values), quartiles=np.quantile(values,[.25,.75]).tolist())
            for key in rows[0] if (values := [r[key] for r in rows if r[key] is not None])}


def first_decision(a, b, fields):
    return next((field for x,y,field in zip(a,b,fields) if x != y), "stable_input_order")


def main():
    coarse, fine = (original_diagnostics(phase) for phase in ("coarse", "fine"))
    selection = manifest(CANDIDATES, "selection_manifest")
    top2 = manifest(FORMAL, "top2_manifest")
    final = manifest(FORMAL, "final_selection_manifest")
    low = by_id(manifest(FORMAL, "low_wip_sensitivity"))
    buffer = by_id(manifest(FORMAL, "buffer_relevance"))
    hard = by_id(read(path) for path in (FORMAL / "diagnostics/hardness").glob("*.json"))
    assert len(coarse) == 9600 and len(fine) == 1920 and len(low) == len(buffer) == 480
    assert len(hard) == 192
    comparison = {}
    cells = defaultdict(list)
    for cid, item in coarse.items():
        cells[item["cell_id"]].append(cid)
    top2_cells = {r["cell_id"]: r for r in top2}
    final_cells = {r["cell_id"]: r for r in final}
    final_ids = {r["selected_candidate_id"] for r in final}
    two_ids = {cid for r in top2 for cid in r["top2_candidate_ids"]}
    decisives = defaultdict(Counter)
    stage_rows = {}
    prior_fields = ("valid", "WIP activity count", "objective sensitivity count",
                    "min(D_C,D_S)", "D_B", "buffer-state dispersion")

    def reduced(diag):
        x = diag["metrics"]
        return (diag["valid"], x["P_block"] > 0, x["D_C"] > 0, x["D_C"], x["D_B"],
                x["buffer_full_ratio"]["std"] + x["buffer_empty_ratio"]["std"])

    def lower_key(cid, last=False):
        d, b = low[cid], buffer[cid]
        valid = d["valid"] and b["valid"]
        relevance = (b["mean_relative_buffer_penalty"], b["rank_inversion_ratio"])
        factors = (valid, d["candidate_low_wip_robustness"],
                   min(d[f"D_S_{level}"] for level in ("L25","L33","L50")), *relevance)
        if last:
            h = hard[cid]
            factors = (valid and h["valid"], *factors[1:], h["HV_gap"] > 0 and h["IGD_gap"] > 0,h["HV_gap"])
        return factors

    recorded_five = set()
    selected_from_coarse = set()
    for row in selection:
        cell = row["cell_id"]
        all_pass = [cid for cid in cells[cell] if coarse[cid]["coarse_pass"]]
        shortlist = sorted(all_pass, key=lambda cid: hierarchical_rank_key(coarse[cid]), reverse=True)
        incoming = shortlist[:20]
        assert set(incoming) == set(cells[cell]) & set(fine)
        selected_from_coarse.update(incoming)
        five = sorted(incoming, key=lambda cid: hierarchical_rank_key(fine[cid]), reverse=True)[:5]
        assert five == row["top_candidate_ids"]
        recorded_five.update(five)
        for level in LOW_WIP_LEVELS:
            def ranking_key(cid):
                d = low[cid]
                dc, ds = d[f"D_C_{level}"], d[f"D_S_{level}"]
                return (d["valid"], int(dc > 0) + int(ds > 0), min(dc, ds), ds)
            replayed = {cid: i for i, cid in enumerate(sorted(five, key=ranking_key, reverse=True), 1)}
            assert replayed == {cid: top2_cells[cell]["candidate_rank_details"][cid][f"rank_{level}"]
                                for cid in five}
        pair = sorted(five, key=lower_key, reverse=True)[:2]
        assert pair == top2_cells[cell]["top2_candidate_ids"]
        order = sorted(pair, key=lambda cid: lower_key(cid,True), reverse=True)
        assert order[0] == final_cells[cell]["selected_candidate_id"]

        def key_no_shortage(cid, last):
            key = lower_key(cid,last)
            return (key[0], *key[3:])
        alternate_final = max(pair,key=lambda cid:key_no_shortage(cid,True))
        comparison[cell] = dict(
            coarse20_replaced=len(set(incoming) - set(sorted(all_pass,key=lambda c:reduced(coarse[c]),reverse=True)[:20])),
            top5_replaced=len(set(five) - set(sorted(incoming,key=lambda c:reduced(fine[c]),reverse=True)[:5])),
            top2_replaced=len(set(pair) - set(sorted(five,key=lambda c:key_no_shortage(c,False),reverse=True)[:2])),
            final_original=order[0], final_no_shortage=alternate_final,
        )
        for stage, diag, order_in, idx in (("coarse20",coarse,shortlist,19),
            ("top5",fine,sorted(incoming,key=lambda c:hierarchical_rank_key(fine[c]),reverse=True),4)):
            left,right = (hierarchical_rank_key(diag[cid]) for cid in order_in[idx:idx+2])
            decisives[stage][first_decision(left,right,prior_fields)] += 1
        fields = ("valid","rank robustness","min three D_S","buffer penalty","buffer inversion",
                  "hardness informative","hardness HV gap")
        ranked = sorted(five,key=lower_key,reverse=True)
        decisives["top2"][first_decision(lower_key(ranked[1]),lower_key(ranked[2]),fields)] += 1
        decisives["final"][first_decision(*(lower_key(c,True) for c in order),fields)] += 1

    phases = {
        "coarse_9600": (coarse,coarse),
        "coarse_selected_1920": (coarse,selected_from_coarse),
        "fine_1920": (fine,fine),
        "fine_top5_480": (fine,recorded_five),
    }
    fields = ("P_short","D_S","D_C","P_block","D_B","pairwise_conflict_ratio")
    for phase, (source, identities) in phases.items():
        stage_rows[phase] = describe([{k:source[c]["metrics"].get(k) for k in fields}
                                      for c in sorted(identities)])
    for stage, identities in (("finalization_top5_480",low),("top2_192",two_ids),("formal_96",final_ids)):
        stage_rows[stage] = describe([{
            **{f"{key}_{level}": low[cid][f"{key}_{level}"] for level in ("L25","L33","L50")
               for key in ("P_short","D_S","D_C","pairwise_conflict_ratio")},
            "minimum_D_S":min(low[cid][f"D_S_{level}"] for level in ("L25","L33","L50")),
            **{key:buffer[cid][key] for key in ("P_block","mean_blocking","mean_relative_buffer_penalty",
                                               "rank_inversion_ratio")},
        } for cid in sorted(identities)])
    dump(OUT / "screening.json",dict(distributions=stage_rows, comparison=comparison,
        decisive_fields=decisives, coarse_pass=sum(d["coarse_pass"] for d in coarse.values())))
    figs = OUT / "figures"
    figs.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1,2,figsize=(12,4.5))
    for ax, (title, source, identities, labels, key) in zip(axes,[
        ("Common coarse diagnostics",coarse,(sorted(coarse),sorted(selected_from_coarse)),
         ("9,600 candidates","1,920 selected"),lambda r:r["metrics"]["D_S"]),
        ("Common finalization diagnostics",low,(sorted(low),sorted(two_ids),sorted(final_ids)),
         ("Top 5","Top 2","Formal 96"),lambda r:min(r["D_S_"+k] for k in ("L25","L33","L50"))),
    ]):
        ax.boxplot([[key(source[cid]) for cid in ids] for ids in identities],showfliers=False)
        ax.set_xticks(range(1,len(labels)+1),labels)
        ax.set_ylabel("Shortage relative dispersion")
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(figs/"screening_dispersion.png",dpi=170)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(12,2.2))
    ax.axis("off")
    labels = ("Raw pool\n9,600","Coarse validity\n9,600 passed",
              "Coarse Top 20 / cell\n1,920","Fine Top 5 / cell\n480",
              "Top 2 / cell\n192","Formal\n96")
    for i,label in enumerate(labels):
        x = .085+i*.165
        ax.text(x,.52,label,ha="center",va="center",fontsize=9,
                bbox=dict(boxstyle="round,pad=.37",facecolor="#d9eaf3" if i>1 else "#eceff1",edgecolor="#8297a6"))
        if i:
            ax.annotate("",xy=(x-.065,.52),xytext=(x-.100,.52),arrowprops=dict(arrowstyle="->"))
    ax.text(.65,.14,"Shortage enters ranking from the coarse shortlist onward",ha="center",fontsize=10)
    fig.tight_layout()
    fig.savefig(figs/"screening_flow.png",dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
