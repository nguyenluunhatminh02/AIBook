#!/usr/bin/env python3
"""Reusable HTML builder for Notion-ready lesson pages.
Usage:
    from tools.notion_html_builder import NotionHTMLBuilder
    builder = NotionHTMLBuilder(title="Lesson X.Y — Topic", ...)
    builder.section("1. Learning Objectives", content_html)
    builder.callout("note", "Title", "<p>Body</p>")
    builder.math(r"\\mu = ...", display=True)
    builder.code("print('hello')", lang="python")
    builder.table(["Col1", "Col2"], [["a", "b"], ["c", "d"]])
    builder.img_fig("key", "alt text", "caption", data_uri)
    html = builder.render()
"""
import base64
import io
import pathlib
from PIL import Image

class NotionHTMLBuilder:
    KATEX_CSS = '<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.9/dist/katex.min.css">'
    KATEX_JS = '<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.9/dist/katex.min.js" integrity="sha384-XjKyOOlGwcjNTAIQHIpgOno0Hl1YQqzUOEleOLALmuqehneUG+vnGctmUb0ZY0l8" crossorigin="anonymous"></script>'
    AUTORENDER_JS = '<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.9/dist/contrib/auto-render.min.js" integrity="sha384-+VBxd3r6XgURycqtZ117nYw44OOcIax56Z4dCRWbxyPt0Koah1uHoK0o4+/RRE05" crossorigin="anonymous" onload="renderMathInElement(document.body,{delimiters:[{left:\'$$\',right:\'$$\',display:true},{left:\'$\',right:\'$\',display:false}],throwOnError:false});"></script>'
    FONTS = '<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&family=JetBrains+Mono:wght@400;600&display=swap">'
    
    CSS = r'''
:root {
  color-scheme: light;
  --bg: #f3f5f7;
  --paper: #ffffff;
  --paper-2: #f7f9fb;
  --ink: #18222f;
  --muted: #5a6879;
  --line: #dde3ea;
  --accent: #0e6f66;
  --accent-2: #0b5a53;
  --accent-soft: #e4f2f0;
  --amber: #a45806;
  --amber-soft: #fdf3e3;
  --red: #a4262c;
  --red-soft: #fbeceb;
  --green: #1f6a43;
  --green-soft: #e7f4ec;
  --code-bg: #111a26;
  --code-fg: #e6edf5;
  --radius: 12px;
  --shadow: 0 1px 2px rgba(16, 24, 40, .06), 0 10px 24px rgba(16, 24, 40, .06);
  --mono: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace;
}
@media (prefers-color-scheme: dark) {
  :root {
    color-scheme: dark;
    --bg: #0d1218;
    --paper: #151c25;
    --paper-2: #1b2430;
    --ink: #e8eef5;
    --muted: #9aa8b8;
    --line: #2a3645;
    --accent: #4fb8ad;
    --accent-2: #7cd4ca;
    --accent-soft: #17312e;
    --amber: #e6ab5c;
    --amber-soft: #33270f;
    --red: #f08a86;
    --red-soft: #3a1c1b;
    --green: #79cc9c;
    --green-soft: #183124;
    --shadow: 0 1px 2px rgba(0, 0, 0, .4), 0 10px 24px rgba(0, 0, 0, .35);
  }
}
* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--ink);
  font-family: "Be Vietnam Pro", "Segoe UI", system-ui, -apple-system, sans-serif;
  font-size: 16px;
  line-height: 1.72;
  -webkit-font-smoothing: antialiased;
}
.page {
  max-width: 960px;
  margin: 0 auto;
  padding: 28px 22px 80px;
}
.hero {
  background: linear-gradient(135deg, var(--accent-2), var(--accent) 55%, #2a8f84);
  color: #fff;
  border-radius: 18px;
  padding: 34px 34px 28px;
  box-shadow: var(--shadow);
  margin-bottom: 24px;
}
.hero .eyebrow {
  font-family: "Space Grotesk", sans-serif;
  text-transform: uppercase;
  letter-spacing: .12em;
  font-size: 12px;
  opacity: .85;
  margin-bottom: 8px;
}
.hero h1 {
  font-family: "Space Grotesk", "Be Vietnam Pro", sans-serif;
  font-size: 34px;
  line-height: 1.2;
  margin: 0 0 10px;
  letter-spacing: -0.01em;
}
.hero p.lead { margin: 0; font-size: 17px; opacity: .94; max-width: 760px; }
.chips { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 18px; }
.chip {
  background: rgba(255, 255, 255, .16);
  border: 1px solid rgba(255, 255, 255, .28);
  border-radius: 999px;
  padding: 4px 12px;
  font-size: 12.5px;
  font-weight: 600;
}
.card {
  background: var(--paper);
  border: 1px solid var(--line);
  border-radius: var(--radius);
  box-shadow: var(--shadow);
  padding: 26px 30px;
  margin: 18px 0;
}
h2 {
  font-family: "Space Grotesk", "Be Vietnam Pro", sans-serif;
  font-size: 25px;
  margin: 6px 0 14px;
  line-height: 1.3;
  display: flex;
  gap: 10px;
  align-items: baseline;
  flex-wrap: wrap;
}
h2 .num {
  font-family: var(--mono);
  font-size: 13px;
  background: var(--accent);
  color: #fff;
  border-radius: 8px;
  padding: 3px 9px;
  vertical-align: middle;
}
h3 {
  font-family: "Space Grotesk", "Be Vietnam Pro", sans-serif;
  font-size: 18px;
  margin: 24px 0 8px;
}
h4 { font-family: "Space Grotesk", sans-serif; font-size: 15px; margin: 18px 0 6px; }
p { margin: 10px 0; }
a { color: var(--accent); }
strong { font-weight: 700; }
ul, ol { margin: 8px 0 12px; padding-left: 24px; }
li { margin: 4px 0; }
hr { border: 0; border-top: 1px solid var(--line); margin: 18px 0; }
.small { font-size: 13.5px; color: var(--muted); }
.callout { border-radius: 10px; padding: 14px 16px; margin: 14px 0; border: 1px solid var(--line); border-left-width: 4px; background: var(--paper-2); }
.callout .ct { font-weight: 700; margin-bottom: 4px; font-size: 14.5px; }
.callout .cb p:first-child { margin-top: 0; }
.callout .cb p:last-child { margin-bottom: 0; }
.callout.note { border-left-color: var(--accent); background: var(--accent-soft); }
.callout.warn { border-left-color: var(--amber); background: var(--amber-soft); }
.callout.danger { border-left-color: var(--red); background: var(--red-soft); }
.callout.good { border-left-color: var(--green); background: var(--green-soft); }
table.data { width: 100%; border-collapse: collapse; margin: 14px 0; font-size: 14.2px; background: var(--paper); }
table.data th { text-align: left; background: var(--paper-2); border-bottom: 2px solid var(--line); padding: 8px 10px; font-size: 13px; letter-spacing: .01em; }
table.data td { border-bottom: 1px solid var(--line); padding: 7px 10px; vertical-align: top; }
table.data tr:last-child td { border-bottom: 0; }
table.data td:not(:first-child) { font-variant-numeric: tabular-nums; }
pre.code {
  background: var(--code-bg); color: var(--code-fg);
  border-radius: 10px; padding: 15px 18px; overflow-x: auto;
  font-family: var(--mono); font-size: 13.2px; line-height: 1.55;
  margin: 12px 0;
}
code { font-family: var(--mono); font-size: .92em; background: var(--paper-2); border: 1px solid var(--line); border-radius: 5px; padding: 1px 5px; }
pre.code code { background: none; border: 0; padding: 0; font-size: inherit; }
.badge { display: inline-block; font-size: 11.5px; font-weight: 700; padding: 2px 8px; border-radius: 999px; border: 1px solid var(--line); }
.badge.good { background: var(--green-soft); color: var(--green); }
.badge.warn { background: var(--amber-soft); color: var(--amber); }
.badge.bad { background: var(--red-soft); color: var(--red); }
.badge.soft { background: var(--accent-soft); color: var(--accent); }
.badge.muted { background: var(--paper-2); color: var(--muted); }
figure { margin: 18px 0; }
figure img { max-width: 100%; height: auto; border-radius: 10px; border: 1px solid var(--line); background: #fff; display: block; }
figcaption { font-size: 13px; color: var(--muted); margin-top: 6px; }
.math-wrap { margin: 14px 0; }
.math-block {
  background: var(--paper-2); border: 1px solid var(--line); border-radius: 10px;
  padding: 14px 16px; text-align: center; overflow-x: auto; font-size: 17px;
}
details.latex-src { margin-top: 4px; font-size: 12.5px; color: var(--muted); }
details.latex-src summary { cursor: pointer; }
details.latex-src code { white-space: pre-wrap; word-break: break-word; display: inline-block; margin-top: 4px; }
.two-col { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
@media (max-width: 700px) { .two-col { grid-template-columns: 1fr; } }
.kmap { white-space: pre; overflow-x: auto; font-family: var(--mono); font-size: 13px; line-height: 1.55; }
.checklist { list-style: none; padding-left: 0; }
.checklist li::before { content: "☐ "; color: var(--muted); }
footer.end { text-align: center; color: var(--muted); font-size: 13px; margin-top: 30px; }
'''
    
    def __init__(self, title, eyebrow="", lead="", chips=None):
        self.title = title
        self.eyebrow = eyebrow
        self.lead = lead
        self.chips = chips or []
        self.parts = []
        self.section_num = 0
    
    def _esc(self, text):
        return str(text).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
    
    def section(self, heading, content_html, num=None):
        if num is None:
            self.section_num += 1
            num = "%02d" % self.section_num
        self.parts.append('<section class="card" id="s%d">' % self.section_num)
        self.parts.append('<h2><span class="num">%s</span> %s</h2>' % (num, heading))
        self.parts.append(content_html)
        self.parts.append('</section>')
    
    def callout(self, kind, title, body_html):
        return '<div class="callout %s"><div class="ct">%s</div><div class="cb">%s</div></div>' % (kind, title, body_html)
    
    def math(self, latex, display=True):
        env = '$$' if display else '$'
        return ('<div class="math-wrap">'
                '<div class="math-block">%s%s%s</div>'
                '<details class="latex-src"><summary>LaTeX (dán vào Notion /math)</summary><code>%s</code></details>'
                '</div>' % (env, latex, env, self._esc(latex)))
    
    def code(self, text, lang='python'):
        return '<pre class="code"><code class="language-%s">%s</code></pre>' % (lang, self._esc(text))
    
    def table(self, headers, rows, cls=''):
        out = ['<table class="data %s">' % cls, '<thead><tr>']
        for hh in headers:
            out.append('<th>%s</th>' % hh)
        out.append('</tr></thead><tbody>')
        for r in rows:
            out.append('<tr>' + ''.join('<td>%s</td>' % c for c in r) + '</tr>')
        out.append('</tbody></table>')
        return ''.join(out)
    
    def img_fig(self, data_uri, alt, caption):
        return '<figure><img src="%s" alt="%s"><figcaption>%s</figcaption></figure>' % (data_uri, alt, caption)
    
    @staticmethod
    def png_to_data_uri(path, max_w=1000):
        im = Image.open(path)
        if im.width > max_w:
            r = max_w / im.width
            im = im.resize((max_w, int(im.height * r)), Image.LANCZOS)
        buf = io.BytesIO()
        im.convert('RGB').save(buf, format='PNG', optimize=True)
        b = base64.b64encode(buf.getvalue()).decode()
        return 'data:image/png;base64,' + b
    
    def render(self):
        html = ['<!DOCTYPE html>', '<html lang="vi">', '<head>', '<meta charset="utf-8">']
        html.append('<meta name="viewport" content="width=device-width, initial-scale=1">')
        html.append('<title>%s</title>' % self._esc(self.title))
        html.append(self.FONTS)
        html.append(self.KATEX_CSS)
        html.append(self.KATEX_JS)
        html.append(self.AUTORENDER_JS)
        html.append('<style>\n' + self.CSS + '\n</style>')
        html.extend(['</head>', '<body>', '<div class="page">'])
        # Hero
        html.append('<header class="hero">')
        if self.eyebrow:
            html.append('<div class="eyebrow">%s</div>' % self._esc(self.eyebrow))
        html.append('<h1>%s</h1>' % self._esc(self.title))
        if self.lead:
            html.append('<p class="lead">%s</p>' % self._esc(self.lead))
        if self.chips:
            html.append('<div class="chips">')
            for chip in self.chips:
                html.append('<span class="chip">%s</span>' % self._esc(chip))
            html.append('</div>')
        html.append('</header>')
        # Sections
        html.extend(self.parts)
        # Footer
        html.append('<footer class="end">%s · Notion-ready HTML</footer>' % self._esc(self.title))
        html.extend(['</div>', '</body>', '</html>'])
        return '\n'.join(html)
