import sys
sys.path.insert(0, 'backend')
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
from pathlib import Path
from app.document_processor.ocr_helper import OcrService

def levenshtein(s1, s2):
    m, n = len(s1), len(s2)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1): dp[i][0] = i
    for j in range(n + 1): dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if s1[i - 1] == s2[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])
    return dp[m][n]

# 1. sample_text_only.png
gt_text_lines = [
    "CLEAN PRINTED DOCUMENT",
    "Line 1: Standard single stroke font.",
    "Line 2: High accuracy character extraction.",
    "Line 3: Zero diagram elements expected."
]
gt_full = "\n".join(gt_text_lines)

res = OcrService.extract_text(Path("backend/tests/fixtures/sample_text_only.png"))
pred_lines = [r["text"] for r in res]
pred_full = "\n".join(pred_lines)

print("--- DATASET 1: sample_text_only.png ---")
print("Ground Truth:\n", gt_full)
print("\nPredicted:\n", pred_full)

char_dist = levenshtein(gt_full, pred_full)
total_chars = len(gt_full)
cer = char_dist / total_chars
char_acc = max(0.0, 1.0 - cer)

gt_words = gt_full.split()
pred_words = pred_full.split()
word_dist = levenshtein(gt_words, pred_words)
total_words = len(gt_words)
wer = word_dist / total_words
word_acc = max(0.0, 1.0 - wer)

print(f"\nExact Character Levenshtein Distance: {char_dist} / {total_chars}")
print(f"Exact CER: {cer:.4f} -> Character Accuracy: {char_acc * 100:.2f}%")
print(f"Exact Word Levenshtein Distance: {word_dist} / {total_words}")
print(f"Exact WER: {wer:.4f} -> Word Accuracy: {word_acc * 100:.2f}%")

# If whitespace normalization is applied:
gt_no_space = gt_full.replace(" ", "")
pred_no_space = pred_full.replace(" ", "")
char_dist_nospace = levenshtein(gt_no_space, pred_no_space)
print(f"\nWhitespace-insensitive Character Distance: {char_dist_nospace} / {len(gt_no_space)}")
print(f"Whitespace-insensitive Character Accuracy: {max(0.0, 1.0 - char_dist_nospace / len(gt_no_space)) * 100:.2f}%")

# 2. sample_scanned.png
print("\n--- DATASET 2: sample_scanned.png ---")
gt_scanned = [
    "Gantry Schematic (Diagram)",
    "DOCUMENT SCAN SAMPLE",
    "High-resolution OCR input",
    "Preserve diagrams as graphics",
    "Extract text lines accurately"
]
gt_scanned_full = "\n".join(gt_scanned)
res_scanned = OcrService.extract_text(Path("backend/tests/fixtures/sample_scanned.png"))
pred_scanned_lines = [r["text"] for r in res_scanned]
pred_scanned_full = "\n".join(pred_scanned_lines)

print("Ground Truth:\n", gt_scanned_full)
print("\nPredicted:\n", pred_scanned_full)
char_dist_sc = levenshtein(gt_scanned_full, pred_scanned_full)
total_chars_sc = len(gt_scanned_full)
cer_sc = char_dist_sc / total_chars_sc
char_acc_sc = max(0.0, 1.0 - cer_sc)

gt_words_sc = gt_scanned_full.split()
pred_words_sc = pred_scanned_full.split()
word_dist_sc = levenshtein(gt_words_sc, pred_words_sc)
total_words_sc = len(gt_words_sc)
wer_sc = word_dist_sc / total_words_sc
word_acc_sc = max(0.0, 1.0 - wer_sc)

print(f"\nExact Character Levenshtein Distance: {char_dist_sc} / {total_chars_sc}")
print(f"Exact CER: {cer_sc:.4f} -> Character Accuracy: {char_acc_sc * 100:.2f}%")
print(f"Exact Word Levenshtein Distance: {word_dist_sc} / {total_words_sc}")
print(f"Exact WER: {wer_sc:.4f} -> Word Accuracy: {word_acc_sc * 100:.2f}%")

