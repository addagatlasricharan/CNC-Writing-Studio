import sys
from pathlib import Path
root_dir = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(root_dir))
sys.path.insert(0, str(root_dir / "backend"))
sys.path.insert(0, str(root_dir / "tests" / "unit"))

import fitz
from fixtures.test_refined_cursive import (
    REFINED_CURSIVE_GLYPHS, render_refined_word
)

def test_stage1_texts():
    test_phrases = [
        "abcdefghijklmnopqrstuvwxyz",
        "hello world",
        "minimum",
        "beautiful",
        "programming",
        "quick brown fox",
        "the quick brown fox jumps over the lazy dog"
    ]
    
    print("Testing Stage 1 Cursive Engine on Mandatory Texts:")
    print("=" * 70)
    
    for phrase in test_phrases:
        words = phrase.split(" ")
        phrase_strokes = []
        x_cur = 20.0
        y_cur = 30.0
        scale = 0.225
        
        for w in words:
            w_strokes, x_cur, log = render_refined_word(w, scale=scale, x_start=x_cur, y_base=y_cur)
            phrase_strokes.extend(w_strokes)
            x_cur += 2.5  # Word space
            
        print(f"Phrase: '{phrase}'")
        print(f"  Total Strokes: {len(phrase_strokes)}")
        print(f"  Final Width: {x_cur - 20.0:.2f} mm")
        
test_stage1_texts()

