#!/usr/bin/env python3
import re, sys, html.parser, os

FILE = "/home/kronosss2002/Desktop/AIBook/chapter5_lesson_5_6/interactive_lesson_5_6.html"
errors = []

with open(FILE, 'r', encoding='utf-8') as f:
    content = f.read()

# Strip script/style for HTMLParser
stripped = re.sub(r'<script\b[^>]*>.*?</script>', '', content, flags=re.S | re.I)
stripped = re.sub(r'<style\b[^>]*>.*?</style>', '', stripped, flags=re.S | re.I)


class CheckParser(html.parser.HTMLParser):
    VOID = {'area', 'base', 'br', 'col', 'embed', 'hr', 'img', 'input', 'link', 'meta', 'param', 'source', 'track', 'wbr'}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack = []
        self.unclosed = []

    def handle_starttag(self, tag, attrs):
        if tag not in self.VOID:
            self.stack.append((tag, self.getpos()))

    def handle_startendtag(self, tag, attrs):
        pass

    def handle_endtag(self, tag):
        if tag in self.VOID:
            return
        if not self.stack:
            self.unclosed.append(f"stray </{tag}> at {self.getpos()}")
            return
        if self.stack[-1][0] == tag:
            self.stack.pop()
        else:
            found = False
            for i in range(len(self.stack) - 1, -1, -1):
                if self.stack[i][0] == tag:
                    for t, pos in self.stack[i + 1:]:
                        self.unclosed.append(f"unclosed <{t}> opened at {pos}")
                    del self.stack[i:]
                    found = True
                    break
            if not found:
                self.unclosed.append(f"stray </{tag}> at {self.getpos()}")


p = CheckParser()
p.feed(stripped)
for t, pos in p.stack:
    p.unclosed.append(f"unclosed <{t}> opened at {pos}")
if p.unclosed:
    errors.append("HTML unclosed tags: " + "; ".join(p.unclosed[:10]))

# Count checks
frame_rows = content.count('class="frame-row"')
soc_items = content.count('<details class="soc">')
if frame_rows != 4:
    errors.append(f"frame-row count = {frame_rows}, expected 4")
if soc_items != 9:
    errors.append(f"details soc count = {soc_items}, expected 9")

# Tier order
tiers = re.findall(r'soc-tier">([^<]+)</span>', content)
expected = ["Why", "What", "How", "What if", "Trade-offs", "Failure", "Verification", "Connection", "Application"]
if tiers != expected:
    errors.append(f"tiers = {tiers}, expected {expected}")

# id counts
theory_count = content.count('id="theory"')
assessment_count = content.count('id="assessment"')
if theory_count != 1:
    errors.append(f'id="theory" count = {theory_count}')
if assessment_count != 1:
    errors.append(f'id="assessment" count = {assessment_count}')

# CJK check on injected blocks
frame_sec = re.search(r'<div class="frame".*?</div>\s*</div>', content, re.S)
soc_sec = re.search(r'<div class="socratic">.*?</div>\s*</div>', content, re.S)
injected_cjk = []
if frame_sec:
    injected_cjk += re.findall(r'[一-鿿぀-ヿ가-힯]', frame_sec.group(0))
if soc_sec:
    injected_cjk += re.findall(r'[一-鿿぀-ヿ가-힯]', soc_sec.group(0))
if injected_cjk:
    errors.append(f"CJK chars in injected content: {injected_cjk[:10]}")

# Size growth
size = os.path.getsize(FILE)
original_size = 51290
growth = size - original_size
growth_kb = growth / 1024
if not (3 <= growth_kb <= 15):
    errors.append(f"size growth = {growth_kb:.2f}KB, expected 3-15KB (was {original_size}, now {size})")

# Check CSS injected
if '.soc-tier' not in content:
    errors.append("CSS .soc-tier not found")
if '.frame {' not in content:
    errors.append("CSS .frame not found")

if errors:
    print("VALIDATION FAILED:")
    for e in errors:
        print(" -", e)
    sys.exit(1)
else:
    print("VALIDATION PASSED")
    print(f"frame_rows={frame_rows}, soc_items={soc_items}, tiers_ok=True")
    print(f"theory_id=1, assessment_id=1, size={size} (+{growth_kb:.2f}KB)")
