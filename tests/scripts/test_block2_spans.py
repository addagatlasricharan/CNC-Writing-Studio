import sys
import io
import fitz

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

doc = fitz.open(r"C:\Users\addag\.gemini\antigravity\brain\a7fc437a-953d-4699-890f-332fc355d634\.user_uploaded\media_1793545274547_68c75203.pdf")
b2 = doc[2].get_text("dict")["blocks"][2]

all_spans = []
for l in b2["lines"]:
    for s in l["spans"]:
        txt = s["text"].strip()
        if txt:
            all_spans.append(s)

# Notice x coordinates:
# Heading text: x=72..413
# 'A': x=415.7
# '=': x=425.5
# '[': x=435.1
# matrix elements: x=440..463
# ']': x=463..467
print("--- ALL SPANS SORTED BY X0 ---")
all_spans_by_x = sorted(all_spans, key=lambda s: s["bbox"][0])
for s in all_spans_by_x:
    print(f"x={s['bbox'][0]:5.1f}, y={s['bbox'][1]:5.1f}: {repr(s['text'])}")

