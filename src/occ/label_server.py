"""Small local web page for hand-labeling, saving straight into labels/*.csv.

    PYTHONPATH=src .venv/bin/python -m occ.label_server      # then open http://localhost:8765

Two tasks:
  /types   pick the true semantic type of each sampled column (labels/types_to_label.csv)
  /joins   decide whether each candidate column pair is a real join (labels/join_pairs_to_label.csv)
The automatic annotators' answers are never shown, so they cannot bias the labels.
A second pass over the first 50 type labels (for self-agreement) is at /types?pass=2.
"""
from __future__ import annotations

import csv
import html
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from occ.common import ROOT
from occ.detectors import VOCAB

TYPES = ROOT / "labels" / "types_to_label.csv"
JOINS = ROOT / "labels" / "join_pairs_to_label.csv"
SECOND_PASS_N = 50

HINTS = {
    "latitude": "decimal degrees, ~40.x in NYC", "longitude": "decimal degrees, ~-73.x in NYC",
    "point": "both coordinates in one value", "zip_code": "5-digit ZIP", "address": "house number + street",
    "street": "street name only", "borough": "NYC borough name or code", "bbl": "10-digit borough-block-lot",
    "bin": "7-digit building id", "identifier": "other id or code", "category": "small set of labels",
    "count": "non-negative integer count", "measure": "other number", "free_text": "sentences / long text",
}

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Labeling</title><style>
body{font:15px/1.45 -apple-system,system-ui,sans-serif;max-width:980px;margin:24px auto;padding:0 16px;color:#1b1f24}
h1{font-size:20px;margin:0 0 4px} .muted{color:#667085} .card{border:1px solid #d0d7de;border-radius:10px;padding:16px;margin:14px 0}
code{background:#f3f4f6;padding:1px 5px;border-radius:4px} .vals{display:flex;flex-wrap:wrap;gap:6px;margin-top:8px}
.vals span{background:#f3f4f6;border-radius:6px;padding:2px 8px;font-family:ui-monospace,monospace;font-size:13px}
.grid{display:grid;grid-template-columns:repeat(5,1fr);gap:6px;margin-top:10px}
button{font:inherit;padding:7px 8px;border:1px solid #d0d7de;border-radius:8px;background:#fff;cursor:pointer;text-align:left}
button:hover{background:#f0f6ff;border-color:#1f6feb} button.sel{background:#1f6feb;color:#fff;border-color:#1f6feb}
.big button{font-size:18px;padding:12px 26px;margin-right:10px} .bar{height:8px;background:#eaeef2;border-radius:4px;overflow:hidden}
.bar div{height:100%;background:#1f6feb} .two{display:grid;grid-template-columns:1fr 1fr;gap:12px} small{font-size:12px}
input{font:inherit;padding:7px;border:1px solid #d0d7de;border-radius:8px;width:260px}
</style></head><body>%BODY%</body></html>"""


def read(p: Path) -> list[dict]:
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def write(p: Path, rows: list[dict]):
    tmp = p.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(p)


def vals(js: str) -> str:
    try:
        xs = json.loads(js)
    except Exception:
        xs = [js]
    return "".join(f"<span>{html.escape(str(x))}</span>" for x in xs) or "<span class=muted>(none)</span>"


def progress(done: int, total: int) -> str:
    pct = 100 * done / max(1, total)
    return f'<p class=muted>{done} of {total} labeled</p><div class=bar><div style="width:{pct:.1f}%"></div></div>'


def types_page(q: dict) -> str:
    second = q.get("pass", ["1"])[0] == "2"
    field = "true_type_second_pass" if second else "true_type"
    rows = read(TYPES)
    pool = rows[:SECOND_PASS_N] if second else rows
    done = sum(1 for r in pool if r[field].strip())
    i = int(q["i"][0]) if "i" in q else next((k for k, r in enumerate(pool) if not r[field].strip()), len(pool))
    head = f"<h1>Column types{' — second pass' if second else ''}</h1>{progress(done, len(pool))}"
    if i >= len(pool):
        return head + "<div class=card><b>All done.</b> Run <code>./run.sh --from 7</code> to score.</div>"
    r = pool[i]
    btns = "".join(
        f'<button class="{"sel" if r[field] == t else ""}" onclick="go(\'{t}\')" title="{HINTS.get(t, "")}">'
        f"{t}</button>" for t in VOCAB)
    return head + f"""
<div class=card><div class=muted>#{i + 1} · dataset</div><b>{html.escape(r['dataset_name'])}</b>
<div class=muted style="margin-top:8px">column</div><code style="font-size:17px">{html.escape(r['column_name'])}</code>
<div class=muted style="margin-top:8px">sample values</div><div class=vals>{vals(r['examples'])}</div></div>
<input id=f placeholder="type to filter, Enter picks first" autofocus>
<span class=muted> &nbsp; ← → to move · hover a type for a hint</span>
<div class=grid id=g>{btns}</div>
<script>
function go(t){{location='/save?task=types&pass={"2" if second else "1"}&i={i}&v='+t}}
const f=document.getElementById('f'),bs=[...document.querySelectorAll('#g button')];
f.oninput=()=>bs.forEach(b=>b.style.display=b.textContent.includes(f.value.toLowerCase())?'':'none');
f.onkeydown=e=>{{if(e.key==='Enter'){{const v=bs.filter(b=>b.style.display!=='none');
  // Pick only an exact name or a single remaining match, never the first of several.
  const ex=bs.find(b=>b.textContent===f.value.trim().toLowerCase());
  if(ex)ex.click();else if(f.value&&v.length===1)v[0].click()}}
 if(e.key==='ArrowRight'&&!f.value)location='/types?pass={"2" if second else "1"}&i={i + 1}';
 if(e.key==='ArrowLeft'&&!f.value)location='/types?pass={"2" if second else "1"}&i={max(0, i - 1)}'}};
</script>"""


def review_page() -> str:
    """All first-pass type labels on one page; changing a dropdown saves it."""
    rows = read(TYPES)
    opts = "".join(f"<option>{t}</option>" for t in VOCAB)
    cards = []
    for i, r in enumerate(rows):
        sel = opts.replace(f"<option>{r['true_type']}</option>", f"<option selected>{r['true_type']}</option>")
        cards.append(
            f"<div class=card id=r{i + 1} style='padding:10px 14px;margin:8px 0'>"
            f"<div style='display:flex;gap:12px;align-items:center;flex-wrap:wrap'>"
            f"<b style='min-width:34px'>#{i + 1}</b>"
            f"<select style='font-size:15px;padding:4px' onchange=\"fetch('/save?task=types&pass=1&i={i}&v='+this.value)"
            f".then(r=>{{this.style.background=r.ok?'#dcfce7':'#fee2e2'}})\">"
            f"{'' if r['true_type'] else '<option selected></option>'}{sel}</select>"
            f"<code>{html.escape(r['column_name'])}</code>"
            f"<span class=muted style='font-size:13px'>{html.escape(r['dataset_name'])}</span></div>"
            f"<div class=vals style='margin-top:6px'>{vals(r['examples'])}</div></div>")
    return ("<h1>Review column types</h1><p class=muted>The dropdown next to each number is the saved type. "
            "Change it to fix a label; it turns green when saved. Jump to a row with #number in the address, "
            "e.g. <a href='#r4'>#r4</a>.</p>" + "".join(cards))


def joins_page(q: dict) -> str:
    rows = read(JOINS)
    done = sum(1 for r in rows if r["is_join"].strip())
    i = int(q["i"][0]) if "i" in q else next((k for k, r in enumerate(rows) if not r["is_join"].strip()), len(rows))
    head = f"<h1>Join pairs</h1>{progress(done, len(rows))}"
    if i >= len(rows):
        return head + "<div class=card><b>All done.</b> Run <code>./run.sh --from 7</code> to score.</div>"
    r = rows[i]

    def side(u, name, ex):
        ds, col = u.split(":", 1)
        return (f"<div class=card><div class=muted>dataset <small>{html.escape(ds)}</small></div>"
                f"<b>{html.escape(name or '')}</b><div class=muted style='margin-top:8px'>column</div>"
                f"<code>{html.escape(col)}</code><div class=vals>{vals(ex)}</div></div>")
    cur = r["is_join"].strip().lower()
    return head + f"""<p class=muted>#{i + 1}. Is this a meaningful join: do the two columns refer to the same kind of
real-world thing, so that matching values link related records? Press <b>y</b> / <b>n</b>, ← → to move.</p>
<div class=two>{side(r['uid_a'], r['dataset_a_name'], r['examples_a'])}{side(r['uid_b'], r['dataset_b_name'], r['examples_b'])}</div>
<div class=big><button class="{'sel' if cur == 'y' else ''}" onclick="go('y')">y — join</button>
<button class="{'sel' if cur == 'n' else ''}" onclick="go('n')">n — not a join</button></div>
<script>function go(v){{location='/save?task=joins&i={i}&v='+v}}
document.onkeydown=e=>{{if(e.key==='y'||e.key==='n')go(e.key);if(e.key==='ArrowRight')location='/joins?i={i + 1}';
if(e.key==='ArrowLeft')location='/joins?i={max(0, i - 1)}'}};</script>"""


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, body: str, code=200):
        b = PAGE.replace("%BODY%", body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        if u.path == "/types":
            return self.send(types_page(q))
        if u.path == "/joins":
            return self.send(joins_page(q))
        if u.path == "/review":
            return self.send(review_page())
        if u.path == "/save":
            task, i, v = q["task"][0], int(q["i"][0]), q["v"][0]
            if task == "types" and v in VOCAB:
                rows = read(TYPES)
                second = q.get("pass", ["1"])[0] == "2"
                rows[i]["true_type_second_pass" if second else "true_type"] = v
                write(TYPES, rows)
                nxt = f"/types?pass={'2' if second else '1'}"
            elif task == "joins" and v in ("y", "n"):
                rows = read(JOINS)
                rows[i]["is_join"] = v
                write(JOINS, rows)
                nxt = "/joins"
            else:
                return self.send("bad request", 400)
            self.send_response(303)
            self.send_header("Location", nxt)
            self.end_headers()
            return
        t = read(TYPES) if TYPES.exists() else []
        j = read(JOINS) if JOINS.exists() else []
        td = sum(1 for r in t if r["true_type"].strip())
        t2 = sum(1 for r in t[:SECOND_PASS_N] if r.get("true_type_second_pass", "").strip())
        jd = sum(1 for r in j if r["is_join"].strip())
        self.send(f"""<h1>Hand labels</h1><div class=card>
<p><a href="/types">Column types</a> — {td} of {len(t)} done</p>
<p><a href="/joins">Join pairs</a> — {jd} of {len(j)} done</p>
<p><a href="/review">Review all column types</a> — check and fix first-pass labels</p>
<p><a href="/types?pass=2">Column types, second pass</a> (do this last, without looking back) — {t2} of {min(SECOND_PASS_N, len(t))} done</p>
</div><p class=muted>Every answer is saved to labels/*.csv immediately.</p>""")


def main():
    srv = ThreadingHTTPServer(("127.0.0.1", 8765), H)
    print("Labeling page: http://localhost:8765")
    srv.serve_forever()


if __name__ == "__main__":
    main()
