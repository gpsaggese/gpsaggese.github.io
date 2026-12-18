"""Multi-annotator human evaluation of critic-guided correction (CPU only).

prepare   samples images per method, stratified by GenEval outcome, and writes two offline pages:
            absolute.html   one image at a time (originals and edited outputs, method hidden, deduplicated):
                            "satisfies the whole prompt?" and "free of editing artifacts?"
            pairs.html      original + two edited outputs (method A vs B, sides randomized):
                            left / right / both good / both bad
          Every annotator opens the same pages, types a name (it seeds their own order) and exports a CSV.
analyze   Cohen's kappa for every annotator pair, Fleiss' kappa, GenEval-vs-human kappa; per method:
          repair precision, confirmed regressions, GenEval false negatives, and a human-estimated
          accuracy before/after correction (strata weighted by size, bootstrap CI); forced-choice win rates.

Strata per method (GenEval verdict before -> after, and whether the critic edited):
  repair      fail -> pass            precision of GenEval repairs
  regression  pass -> fail            are regressions real?
  unrepaired  edited, fail -> fail    real fixes GenEval misses
  edited_pass edited, pass -> pass    damage GenEval does not see
  kept_pass / kept_fail   not edited  abstention quality / missed errors

  python human_eval.py prepare --before-results $R/results/sd15_baseline_retry1.jsonl \
      --before-run $R/runs/baseline/sd15 \
      --method qwen $R/runs/edit/sd15_qwen_fixed_v1 $R/results/sd15_qwen_fixed_after_v1.jsonl \
      --method ours $R/runs/edit/sd15_critic_lora400_v1 $R/results/sd15_critic_lora400_after_v1.jsonl \
      --pair ours qwen --out $R/human_eval_v3
  python human_eval.py analyze --key $R/human_eval_v3/key.json \
      --absolute A1.csv A2.csv A3.csv --pairs P1.csv P2.csv P3.csv --out $R/human_eval_v3/results.json
"""
import argparse
import csv
import hashlib
import html
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

from oracle_instructions import image_key

STRATA = ("repair", "regression", "unrepaired", "edited_pass", "kept_pass", "kept_fail")


# ----------------------------------------------------------------------------- helpers
def load_results(path):
    out = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            out[image_key(r["filename"])] = r
    return out


def sha1(path):
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()


def wilson(k, n, z=1.96):
    if not n:
        return [None, None]
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]


def binom_two_sided(k, n):
    if n == 0:
        return 1.0
    pk = math.comb(n, k) / 2 ** n
    return min(1.0, sum(math.comb(n, i) / 2 ** n for i in range(n + 1) if math.comb(n, i) / 2 ** n <= pk * (1 + 1e-9)))


def cohen(a, b):
    """Cohen's kappa for two equal-length label lists (any categories)."""
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[c] * cb[c] for c in set(ca) | set(cb)) / (n * n)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def fleiss(rows):
    """Fleiss' kappa; rows = list of label lists, each with the same number of raters."""
    if not rows:
        return None
    k = len(rows[0])
    cats = sorted({c for r in rows for c in r})
    n = len(rows)
    p_i = [(sum(r.count(c) ** 2 for c in cats) - k) / (k * (k - 1)) for r in rows]
    p_j = [sum(r.count(c) for r in rows) / (n * k) for c in cats]
    pbar, pe = sum(p_i) / n, sum(p * p for p in p_j)
    return 1.0 if pe == 1 else (pbar - pe) / (1 - pe)


# ----------------------------------------------------------------------------- prepare
PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>__TITLE__</title><style>
:root{--bg:#fafaf8;--card:#fff;--ink:#111;--mute:#666;--line:#ddd;--acc:#2a78d6}
body{margin:0;font:15px/1.45 system-ui,sans-serif;background:var(--bg);color:var(--ink)}
header{position:sticky;top:0;background:var(--card);border-bottom:1px solid var(--line);padding:10px 16px;z-index:2;
display:flex;gap:12px;flex-wrap:wrap;align-items:center}
main{max-width:1100px;margin:0 auto;padding:16px}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px;margin:12px 0}
.card.done{border-color:#9cd3b0}.prompt{font-size:17px;font-weight:600;margin-bottom:8px}
.imgs{display:flex;gap:10px;flex-wrap:wrap}.imgs figure{margin:0;flex:1 1 300px;max-width:512px}
.imgs img{width:100%;border-radius:4px;border:1px solid var(--line)}figcaption{color:var(--mute);font-size:13px}
.q{margin:8px 0}.q label{margin-right:14px;white-space:nowrap}button{padding:6px 12px}
.help{color:var(--mute);font-size:13px;max-width:1100px}
</style></head><body>
<header><b>__TITLE__</b><label>Your name: <input id="who" size="12"></label>
<button id="start">Start / resume</button><span id="prog"></span><button id="exp">Export CSV</button></header>
<main><p class="help">__HELP__</p><div id="list"></div></main>
<script>
const ITEMS=__ITEMS__, KIND="__KIND__", QS=__QS__;
let who="", ans={};
function rng(seed){let h=1779033703^seed.length;for(const c of seed){h=Math.imul(h^c.charCodeAt(0),3432918353);h=h<<13|h>>>19}
 return()=>{h=Math.imul(h^h>>>16,2246822507);h=Math.imul(h^h>>>13,3266489909);return((h^=h>>>16)>>>0)/4294967296}}
function key(){return "he_"+KIND+"_"+who}
function save(){try{localStorage.setItem(key(),JSON.stringify(ans))}catch(e){}prog()}
function prog(){const n=ITEMS.filter(it=>QS.every(q=>ans[it.id]&&ans[it.id][q.name])).length;
 document.getElementById("prog").textContent=n+" / "+ITEMS.length+" done"}
function esc(s){const d=document.createElement("div");d.textContent=s;return d.innerHTML}
function render(){const r=rng(who),order=ITEMS.slice();for(let i=order.length-1;i>0;i--){const j=Math.floor(r()*(i+1));[order[i],order[j]]=[order[j],order[i]]}
 const L=document.getElementById("list");L.innerHTML="";
 order.forEach((it,i)=>{const a=ans[it.id]||{};const c=document.createElement("div");c.className="card";
  let imgs=it.images.map(x=>'<figure><img loading="lazy" src="'+x.src+'"><figcaption>'+esc(x.cap)+'</figcaption></figure>').join("");
  let qs=QS.map(q=>'<div class="q"><b>'+esc(q.text)+'</b><br>'+q.opts.map(o=>'<label><input type="radio" name="'+it.id+'_'+q.name+'" value="'+o[0]+'"'+(a[q.name]===o[0]?" checked":"")+'> '+esc(o[1])+'</label>').join("")+'</div>').join("");
  c.innerHTML='<div class="help">#'+(i+1)+'</div><div class="prompt">'+esc(it.prompt)+'</div><div class="imgs">'+imgs+'</div>'+qs+
   '<div class="q"><input placeholder="note (optional)" size="50" value="'+esc(a.note||"")+'" data-note="1"></div>';
  c.addEventListener("change",e=>{ans[it.id]=ans[it.id]||{};if(e.target.dataset.note)ans[it.id].note=e.target.value;else ans[it.id][e.target.name.slice(it.id.length+1)]=e.target.value;
   c.classList.toggle("done",QS.every(q=>ans[it.id][q.name]));save()});
  if(QS.every(q=>a[q.name]))c.classList.add("done");L.appendChild(c)});prog()}
document.getElementById("start").onclick=()=>{who=document.getElementById("who").value.trim();if(!who){alert("Type your name first");return}
 try{ans=JSON.parse(localStorage.getItem(key())||"{}")}catch(e){ans={}}render()};
document.getElementById("exp").onclick=()=>{if(!who)return;const cols=["annotator","item"].concat(QS.map(q=>q.name),["note"]);
 const q=s=>'"'+String(s??"").replace(/"/g,'""')+'"';
 const rows=[cols.join(",")].concat(ITEMS.map(it=>{const a=ans[it.id]||{};return [who,it.id].concat(QS.map(x=>a[x.name]||""),[a.note||""]).map(q).join(",")}));
 const b=new Blob([rows.join("\\n")],{type:"text/csv"});const u=URL.createObjectURL(b);const l=document.createElement("a");
 l.href=u;l.download=KIND+"_"+who.replace(/\\W+/g,"_")+".csv";l.click()};
</script></body></html>"""

ABS_QS = [dict(name="satisfies", text="Does the image satisfy EVERYTHING the prompt asks (objects, counts, colors, positions)?",
               opts=[["yes", "Yes"], ["no", "No"], ["unsure", "Unsure"]]),
          dict(name="acceptable", text="Is it free of obvious editing artifacts or a destroyed scene?",
               opts=[["yes", "Yes"], ["no", "No"]])]
PAIR_QS = [dict(name="choice", text="Which edited image better satisfies the prompt while keeping the rest of the original?",
                opts=[["left", "Left"], ["right", "Right"], ["both_good", "Both equally good"], ["both_bad", "Both fail"]])]


def prepare(a):
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"Refusing to reuse {out}")
    (out / "img").mkdir(parents=True)
    from PIL import Image
    before = load_results(a.before_results)
    keys = sorted(before)
    rng = random.Random(a.seed)
    methods = {}
    for name, run, res in a.method:
        after = load_results(res)
        if set(after) != set(before):
            raise SystemExit(f"{name}: results cover {len(after)} images, original {len(before)}")
        edited = {}
        for k in keys:
            rec = json.loads((Path(run) / f"{k[0]:05d}_{k[1]:04d}.json").read_text())
            edited[k] = rec.get("action") == "edited"
        methods[name] = dict(run=Path(run), after=after, edited=edited)

    def stratum(m, k):
        b, f, e = before[k]["correct"], methods[m]["after"][k]["correct"], methods[m]["edited"][k]
        if not b and f:
            return "repair"
        if b and not f:
            return "regression"
        if e:
            return "unrepaired" if not b else "edited_pass"
        return "kept_pass" if b else "kept_fail"

    quota = dict(repair=a.n_repair, regression=a.n_regression, unrepaired=a.n_unrepaired,
                 edited_pass=a.n_edited_pass, kept_pass=a.n_kept, kept_fail=a.n_kept)
    samples, sizes = {}, {}
    for m in methods:
        pools = defaultdict(list)
        for k in keys:
            pools[stratum(m, k)].append(k)
        sizes[m] = {s: len(pools[s]) for s in STRATA}
        samples[m] = []
        for s in STRATA:
            pick = sorted(rng.sample(pools[s], min(quota[s], len(pools[s]))))
            samples[m] += [dict(key=list(k), stratum=s, tag=before[k]["tag"]) for k in pick]
        print(f"{m}: " + ", ".join(f"{s} {min(quota[s], sizes[m][s])}/{sizes[m][s]}" for s in STRATA)
              + f" -> {len(samples[m])} images")

    # absolute items: every sampled original, and every edited output; identical files labeled once
    def orig_path(k):
        return Path(a.before_run) / f"{k[0]:05d}" / "samples" / f"{k[1]:04d}.png"

    def after_path(m, k):
        return methods[m]["run"] / "after" / f"{k[0]:05d}" / "samples" / f"{k[1]:04d}.png"

    by_hash, items, refs = {}, [], []          # refs: (method, key, role) -> item id
    def add(path, prompt, ref):
        h = sha1(path)
        if h not in by_hash:
            iid = f"a{len(by_hash):04d}{rng.randrange(16 ** 4):04x}"
            with Image.open(path) as im:
                im = im.convert("RGB")
                im.thumbnail((512, 512))
                im.save(out / "img" / f"{iid}.jpg", quality=92)
            by_hash[h] = iid
            items.append(dict(id=iid, prompt=prompt, images=[dict(src=f"img/{iid}.jpg", cap="")]))
        refs.append(dict(method=ref[0], key=list(ref[1]), role=ref[2], item=by_hash[h]))

    for m, smp in samples.items():
        for s in smp:
            k = tuple(s["key"])
            prompt = before[k]["prompt"]
            add(orig_path(k), prompt, (m, k, "before"))
            add(after_path(m, k) if methods[m]["edited"][k] else orig_path(k), prompt, (m, k, "after"))

    # forced choice: images where both critics produced different outputs
    pairs = []
    if a.pair:
        x, y = a.pair
        pool = defaultdict(list)
        for k in keys:
            if not (methods[x]["edited"][k] or methods[y]["edited"][k]):
                continue
            px = after_path(x, k) if methods[x]["edited"][k] else orig_path(k)
            py = after_path(y, k) if methods[y]["edited"][k] else orig_path(k)
            if sha1(px) == sha1(py):
                continue
            fx, fy = methods[x]["after"][k]["correct"], methods[y]["after"][k]["correct"]
            pool[f"{x}_pass_{y}_fail" if fx and not fy else f"{y}_pass_{x}_fail" if fy and not fx
                 else "both_pass" if fx else "both_fail"].append((k, px, py))
        per = a.n_pairs // 4
        pair_sizes = {s: len(v) for s, v in pool.items()}
        for s, v in sorted(pool.items()):
            for k, px, py in sorted(rng.sample(v, min(per, len(v)))):
                pid = f"p{len(pairs):04d}{rng.randrange(16 ** 4):04x}"
                x_left = rng.random() < 0.5
                srcs = {}
                for tag, p in (("o", orig_path(k)), ("x", px), ("y", py)):
                    with Image.open(p) as im:
                        im = im.convert("RGB")
                        im.thumbnail((512, 512))
                        im.save(out / "img" / f"{pid}_{tag}.jpg", quality=92)
                    srcs[tag] = f"img/{pid}_{tag}.jpg"
                left, right = ("x", "y") if x_left else ("y", "x")
                pairs.append(dict(id=pid, key=list(k), stratum=s, left=x if x_left else y, right=y if x_left else x,
                                  prompt=before[k]["prompt"],
                                  images=[dict(src=srcs["o"], cap="Original"), dict(src=srcs[left], cap="Left"),
                                          dict(src=srcs[right], cap="Right")]))
        print(f"pairs {x} vs {y}: " + ", ".join(f"{s} {min(per, n)}/{n}" for s, n in sorted(pair_sizes.items()))
              + f" -> {len(pairs)} pairs")
    else:
        pair_sizes = {}

    def page(title, kind, help_, its, qs):
        public = [dict(id=i["id"], prompt=i["prompt"], images=i["images"]) for i in its]
        return (PAGE.replace("__TITLE__", html.escape(title)).replace("__KIND__", kind)
                .replace("__HELP__", help_).replace("__ITEMS__", json.dumps(public))
                .replace("__QS__", json.dumps(qs)))

    (out / "absolute.html").write_text(page(
        "Image check", "absolute",
        "Judge each image only against its prompt. Some images are originals, some are edited; you are not told "
        "which method produced them. Answer both questions for every image. Work in any order; answers are saved "
        "in this browser under your name. Export the CSV when done.", items, ABS_QS))
    if pairs:
        (out / "pairs.html").write_text(page(
            "Pairwise check", "pairs",
            "Each card shows the original and two edited versions. Choose the edited image that better satisfies the "
            "prompt while keeping the rest of the original scene. Left/right are random.", pairs, PAIR_QS))
    key = dict(methods=list(methods), strata_sizes=sizes, samples=samples, refs=refs,
               items={i["id"]: i["prompt"] for i in items}, pairs=pairs, pair_sizes=pair_sizes,
               pair_methods=a.pair or [], seed=a.seed,
               geneval={f"{k[0]}/{k[1]}": before[k]["correct"] for k in keys},
               geneval_after={m: {f"{k[0]}/{k[1]}": methods[m]["after"][k]["correct"] for k in keys} for m in methods})
    (out / "key.json").write_text(json.dumps(key))
    print(f"{len(items)} unique images in absolute.html, {len(pairs)} pairs in pairs.html -> {out}")


# ----------------------------------------------------------------------------- analyze
def read_csvs(paths, field):
    per = {}
    for p in paths:
        rows = list(csv.DictReader(Path(p).open()))
        if not rows:
            continue
        who = rows[0]["annotator"]
        if who in per:
            raise SystemExit(f"Annotator {who} appears twice ({p})")
        per[who] = rows
    return per


def analyze(a):
    key = json.loads(Path(a.key).read_text())
    rng = random.Random(0)
    report = {}

    # ---- absolute labels: correct = satisfies yes AND acceptable yes; unsure = missing
    per = read_csvs(a.absolute, "satisfies")
    lab = defaultdict(dict)                     # item -> annotator -> bool
    for who, rows in per.items():
        for r in rows:
            if r["satisfies"] in ("yes", "no") and r["acceptable"] in ("yes", "no"):
                lab[r["item"]][who] = r["satisfies"] == "yes" and r["acceptable"] == "yes"
    names = sorted(per)
    done = {w: sum(w in lab[i] for i in key["items"]) for w in names}
    print(f"Absolute: {len(names)} annotators, items labeled: {done} of {len(key['items'])}")
    kappas = {}
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            both = [it for it in lab if x in lab[it] and y in lab[it]]
            kappas[f"{x}|{y}"] = dict(images=len(both), kappa=round(cohen([lab[t][x] for t in both], [lab[t][y] for t in both]), 3),
                                      raw_pct=round(100 * sum(lab[t][x] == lab[t][y] for t in both) / max(1, len(both)), 1))
    full = [[lab[t][w] for w in names] for t in lab if all(w in lab[t] for w in names)]
    report["absolute_agreement"] = dict(pairwise=kappas, fleiss=round(fleiss(full), 3) if len(names) > 2 and full else None,
                                        items_with_all=len(full))
    for p, v in kappas.items():
        print(f"  Cohen kappa {p}: {v['kappa']} ({v['raw_pct']}% raw, {v['images']} images)")
    if report["absolute_agreement"]["fleiss"] is not None:
        print(f"  Fleiss kappa ({len(names)} annotators, {len(full)} images): {report['absolute_agreement']['fleiss']}")

    def majority(item):
        v = list(lab.get(item, {}).values())
        if not v:
            return None
        return sum(v) * 2 > len(v)              # ties count as not correct (conservative)

    # per (method, key): human before/after
    hb, ha = {}, {}
    for r in key["refs"]:
        k = (r["method"], tuple(r["key"]))
        (hb if r["role"] == "before" else ha)[k] = majority(r["item"])

    # GenEval vs human (majority) on every labeled image
    gv, hv = [], []
    for r in key["refs"]:
        k = f"{r['key'][0]}/{r['key'][1]}"
        g = key["geneval"][k] if r["role"] == "before" else key["geneval_after"][r["method"]][k]
        h = majority(r["item"])
        if h is not None:
            gv.append(g); hv.append(h)
    report["geneval_vs_human"] = dict(images=len(gv), kappa=round(cohen(gv, hv), 3),
                                      raw_pct=round(100 * sum(x == y for x, y in zip(gv, hv)) / max(1, len(gv)), 1))
    print(f"GenEval vs human majority: kappa {report['geneval_vs_human']['kappa']} "
          f"({report['geneval_vs_human']['raw_pct']}% agree, {len(gv)} image labels)")

    # ---- per method
    total = sum(next(iter(key["strata_sizes"].values())).values())
    est = {}
    for m in key["methods"]:
        rows, by_tag = defaultdict(list), defaultdict(list)
        for s in key["samples"][m]:
            k = (m, tuple(s["key"]))
            if hb.get(k) is None or ha.get(k) is None:
                continue
            rows[s["stratum"]].append((hb[k], ha[k]))
            if s["stratum"] == "repair":
                by_tag[s.get("tag", "?")].append(not hb[k] and ha[k])
        sizes = key["strata_sizes"][m]
        st = {}
        for s in STRATA:
            v = rows[s]
            n = len(v)
            rep = sum(not b and f for b, f in v)
            reg = sum(b and not f for b, f in v)
            st[s] = dict(sampled=n, population=sizes[s], after_ok_pct=round(100 * sum(f for _, f in v) / n, 1) if n else None,
                         human_repair=rep, human_regression=reg)
        r = rows["repair"]
        prec_k = sum(not b and f for b, f in r)
        g = rows["regression"]
        reg_k = sum(b and not f for b, f in g)
        u = rows["unrepaired"]
        fn_k = sum(not b and f for b, f in u)

        def point(sample_rows):
            acc_b = sum(sizes[s] * (sum(b for b, _ in sample_rows[s]) / len(sample_rows[s])) for s in STRATA if sample_rows[s])
            acc_a = sum(sizes[s] * (sum(f for _, f in sample_rows[s]) / len(sample_rows[s])) for s in STRATA if sample_rows[s])
            cover = sum(sizes[s] for s in STRATA if sample_rows[s])
            return 100 * acc_b / cover, 100 * acc_a / cover

        b0, a0 = point(rows)
        boots = []
        for _ in range(a.bootstrap):
            res = {s: [rng.choice(rows[s]) for _ in rows[s]] for s in STRATA}
            boots.append(point(res))
        est[m] = (a0, [x[1] for x in boots], b0, [x[0] for x in boots])
        ci = lambda xs: [round(sorted(xs)[int(0.025 * len(xs))], 1), round(sorted(xs)[int(0.975 * len(xs)) - 1], 1)]
        report[m] = dict(
            strata=st,
            repair_precision=dict(confirmed=prec_k, of=len(r), pct=round(100 * prec_k / len(r), 1) if r else None, ci95=wilson(prec_k, len(r))),
            regressions_confirmed=dict(confirmed=reg_k, of=len(g), pct=round(100 * reg_k / len(g), 1) if g else None, ci95=wilson(reg_k, len(g))),
            geneval_missed_repairs=dict(human_repaired=fn_k, of=len(u), pct=round(100 * fn_k / len(u), 1) if u else None, ci95=wilson(fn_k, len(u))),
            repair_precision_by_task={t: dict(confirmed=sum(v), of=len(v), pct=round(100 * sum(v) / len(v), 1))
                                      for t, v in sorted(by_tag.items())},
            human_est_original_pct=round(b0, 1), human_est_after_pct=round(a0, 1),
            human_est_gain_pts=round(a0 - b0, 1), human_est_gain_ci95=ci([x[1] - x[0] for x in boots]),
            covered_images=sum(key["strata_sizes"][m][s] for s in STRATA if rows[s]), of_images=total)
        R = report[m]
        print(f"\n{m}: repair precision {R['repair_precision']['pct']}% {R['repair_precision']['ci95']} "
              f"({prec_k}/{len(r)}); regressions confirmed {reg_k}/{len(g)}; GenEval-missed repairs {fn_k}/{len(u)}")
        print("   precision by task: " + ", ".join(f"{t} {v['confirmed']}/{v['of']}" for t, v in R["repair_precision_by_task"].items()))
        print(f"   human-estimated accuracy {R['human_est_original_pct']} -> {R['human_est_after_pct']} "
              f"(gain {R['human_est_gain_pts']} pts, 95% CI {R['human_est_gain_ci95']})")
    if len(key["methods"]) >= 2:
        x, y = (key["pair_methods"] or key["methods"])[:2]
        diff = [p - q for p, q in zip(est[x][1], est[y][1])]
        ds = sorted(diff)
        report[f"after_diff_{x}_minus_{y}"] = dict(pts=round(est[x][0] - est[y][0], 1),
                                                   ci95=[round(ds[int(0.025 * len(ds))], 1), round(ds[int(0.975 * len(ds)) - 1], 1)],
                                                   p_le_0=round(sum(d <= 0 for d in diff) / len(diff), 4))
        print(f"\nHuman-estimated accuracy after correction, {x} - {y}: {report[f'after_diff_{x}_minus_{y}']}")
        if report.get(x, {}).get("repair_precision") and report.get(y, {}).get("repair_precision"):
            px, py = report[x]["repair_precision"], report[y]["repair_precision"]
            kx, nx, ky, ny = px["confirmed"], px["of"], py["confirmed"], py["of"]
            # two-sided Fisher exact
            n1, n2, kk, n = nx, ny, kx + ky, nx + ny
            pr = lambda t: math.comb(n1, t) * math.comb(n2, kk - t) / math.comb(n, kk)
            p0 = pr(kx)
            pf = min(1.0, sum(pr(t) for t in range(max(0, kk - n2), min(kk, n1) + 1) if pr(t) <= p0 * (1 + 1e-9)))
            report[f"precision_fisher_{x}_vs_{y}"] = round(pf, 4)
            print(f"Repair precision {x} {px['pct']}% vs {y} {py['pct']}%: Fisher p = {pf:.3g}")

    # ---- forced choice
    if a.pairs:
        perp = read_csvs(a.pairs, "choice")
        ch = defaultdict(dict)
        for who, rows in perp.items():
            for r in rows:
                if r["choice"]:
                    ch[r["item"]][who] = r["choice"]
        pnames = sorted(perp)
        meta = {p["id"]: p for p in key["pairs"]}
        x, y = key["pair_methods"]

        def to_method(pid, c):
            if c in ("left", "right"):
                return meta[pid][c]
            return c                                   # both_good / both_bad

        pk = {}
        for i, u in enumerate(pnames):
            for v in pnames[i + 1:]:
                both = [t for t in ch if u in ch[t] and v in ch[t]]
                pk[f"{u}|{v}"] = dict(pairs=len(both), kappa=round(cohen([to_method(t, ch[t][u]) for t in both],
                                                                       [to_method(t, ch[t][v]) for t in both]), 3))
        fullp = [[to_method(t, ch[t][w]) for w in pnames] for t in ch if all(w in ch[t] for w in pnames)]
        wins = defaultdict(Counter)
        for t, votes in ch.items():
            c = Counter(to_method(t, v) for v in votes.values()).most_common()
            top = c[0][0] if len(c) == 1 or c[0][1] > c[1][1] else "tie"
            wins[meta[t]["stratum"]][top] += 1
        overall = sum(wins.values(), Counter())
        wx, wy = overall[x], overall[y]
        # population-weighted win share (strata weighted by their size among differing pairs)
        psz = key["pair_sizes"]
        wsum = sum(psz[s] * (wins[s][x] / max(1, wins[s][x] + wins[s][y])) for s in wins if wins[s][x] + wins[s][y])
        wtot = sum(psz[s] for s in wins if wins[s][x] + wins[s][y])
        report["forced_choice"] = dict(
            agreement=dict(pairwise=pk, fleiss=round(fleiss(fullp), 3) if len(pnames) > 2 and fullp else None),
            by_stratum={s: dict(c) for s, c in wins.items()}, overall=dict(overall),
            win_pct_excluding_ties=round(100 * wx / max(1, wx + wy), 1), binomial_p=binom_two_sided(wx, wx + wy),
            population_weighted_win_pct=round(100 * wsum / wtot, 1) if wtot else None)
        F = report["forced_choice"]
        print(f"\nForced choice {x} vs {y} (majority of {len(pnames)}): {x} {wx}, {y} {wy}, "
              f"both good {overall['both_good']}, both bad {overall['both_bad']}, no majority {overall['tie']}")
        print(f"   {x} preferred in {F['win_pct_excluding_ties']}% of decided pairs (p = {F['binomial_p']:.3g}); "
              f"weighted to all differing images: {F['population_weighted_win_pct']}%")
        for p, v in pk.items():
            print(f"   Cohen kappa {p}: {v['kappa']} ({v['pairs']} pairs)")
        if F["agreement"]["fleiss"] is not None:
            print(f"   Fleiss kappa: {F['agreement']['fleiss']}")
    if a.out:
        if Path(a.out).exists():
            raise SystemExit(f"Refusing to overwrite {a.out}")
        Path(a.out).write_text(json.dumps(report, indent=1) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("prepare")
    s.add_argument("--before-results", required=True)
    s.add_argument("--before-run", required=True)
    s.add_argument("--method", nargs=3, action="append", required=True, metavar=("NAME", "RUN_DIR", "AFTER_RESULTS"))
    s.add_argument("--pair", nargs=2, metavar=("A", "B"), help="Two methods for the forced-choice page")
    s.add_argument("--n-repair", type=int, default=130)
    s.add_argument("--n-regression", type=int, default=60, help="Cap; all regressions are taken if fewer")
    s.add_argument("--n-unrepaired", type=int, default=60)
    s.add_argument("--n-edited-pass", type=int, default=30)
    s.add_argument("--n-kept", type=int, default=40, help="Per kept stratum (pass and fail)")
    s.add_argument("--n-pairs", type=int, default=200, help="Split evenly over the four GenEval outcome strata")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", required=True)
    s = sub.add_parser("analyze")
    s.add_argument("--key", required=True)
    s.add_argument("--absolute", nargs="+", required=True, help="One CSV per annotator from absolute.html")
    s.add_argument("--pairs", nargs="*", default=[], help="One CSV per annotator from pairs.html")
    s.add_argument("--bootstrap", type=int, default=2000)
    s.add_argument("--out")
    a = p.parse_args()
    {"prepare": prepare, "analyze": analyze}[a.cmd](a)


if __name__ == "__main__":
    main()