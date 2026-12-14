CSS = """
/* plain research-notes page: one reading column, light only
   layout: status and blockers first, then plan, method, timeline, results */
:root{color-scheme:light;--bg:#f8f8f8;--ink:#444;--head:#3b3b3b;--mute:#7a7a7a;--rule:#dedede;--link:#0181eb;
--ok:#1f8a4c;--bad:#c0392b;--run:#b7791f;--todo:#8a8f98;--panel:#fff;
--body:"IBM Plex Sans",-apple-system,"Segoe UI",Helvetica,Arial,sans-serif;--disp:Inter,"IBM Plex Sans",Helvetica,Arial,sans-serif}
*{box-sizing:border-box;min-width:0}
html,body{margin:0}
body{background:var(--bg);color:var(--ink);font:17px/1.6 var(--body);overflow-x:clip}
main{max-width:46rem;margin:0 auto;padding:40px max(18px,4vw) 80px}
h1,h2,h3{font-family:var(--disp);color:var(--head);font-weight:600;text-wrap:balance;line-height:1.2}
h1{font-size:34px;margin:0 0 8px;letter-spacing:-.02em}
h2{font-size:24px;margin:52px 0 10px;letter-spacing:-.01em}
h3{font-size:18px;margin:30px 0 6px}
p{margin:0 0 14px}
a{color:var(--link)}
.sub{color:var(--mute);margin:0 0 26px}
.box{background:var(--panel);border:1px solid var(--rule);border-radius:6px;padding:16px 18px;margin:0 0 16px}
.box h3{margin-top:0}
.box ul,.box ol{margin:0;padding-left:20px}
li{margin:0 0 8px}
.chip{display:inline-block;font:600 12.5px/1 var(--disp);padding:4px 8px;border-radius:999px;color:#fff;white-space:nowrap;vertical-align:2px}
.chip.ok{background:var(--ok)}.chip.bad{background:var(--bad)}.chip.run{background:var(--run)}.chip.todo{background:var(--todo)}
.stages{display:grid;gap:10px;margin:0 0 16px;padding:0;list-style:none}
.stages li{background:var(--panel);border:1px solid var(--rule);border-left:5px solid var(--todo);border-radius:6px;padding:12px 16px;margin:0}
.stages li.ok{border-left-color:var(--ok)}.stages li.run{border-left-color:var(--run)}.stages li.bad{border-left-color:var(--bad)}
.stages b{font-family:var(--disp);color:var(--head)}
.tl{list-style:none;margin:0;padding:0;border-left:2px solid var(--rule)}
.tl li{position:relative;padding:0 0 18px 20px;margin:0}
.tl li::before{content:"";position:absolute;left:-6px;top:9px;width:10px;height:10px;border-radius:50%;background:var(--todo)}
.tl li.ok::before{background:var(--ok)}.tl li.bad::before{background:var(--bad)}.tl li.run::before{background:var(--run)}
.tl time{display:block;font:600 13px/1.4 var(--disp);color:var(--mute);font-variant-numeric:tabular-nums}
.wide{width:min(96vw,74rem);margin-left:50%;transform:translateX(-50%);padding:0 8px}
.scroll{overflow-x:auto;background:var(--panel);border:1px solid var(--rule);border-radius:6px}
table{border-collapse:collapse;width:100%;font-size:14.5px}
th{font:600 12.5px/1.3 var(--disp);color:var(--mute);text-align:left;padding:9px 10px;border-bottom:1px solid var(--rule);vertical-align:bottom}
td{padding:7px 10px;border-bottom:1px solid #eee;vertical-align:top}
td.n,th.n{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
tr.bad td:first-child{box-shadow:inset 3px 0 0 var(--bad)}
figure{margin:18px 0 22px}
figure img,figure video{display:block;width:100%;height:auto;border:1px solid var(--rule);border-radius:6px;background:#fff}
figcaption{font-size:14.5px;color:var(--mute);margin-top:8px}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:14px;margin:18px 0 22px}
.grid2 figure{margin:0}
figure.wide{padding:0 8px}
code{font:14.5px ui-monospace,Menlo,monospace;background:#efefef;padding:1px 5px;border-radius:4px}
.small{font-size:14.5px;color:var(--mute)}
@media(max-width:600px){body{font-size:16px}h1{font-size:28px}table{font-size:13px}th,td{padding:6px 6px}}
"""
