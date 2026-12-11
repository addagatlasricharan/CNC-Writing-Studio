import sys
sys.path.insert(0, 'backend')
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
from pathlib import Path
from app.document_processor.ocr_helper import OcrService

def levenshtein_distance(s1: str, s2: str) -> int:
    m, n = len(s1), len(s2)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if s1[i - 1] == s2[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])
    return dp[m][n]

def compute_cer(gt: str, pred: str) -> float:
    # Character Error Rate = Levenshtein(gt, pred) / len(gt)
    if not gt:
        return 0.0 if not pred else 1.0
    dist = levenshtein_distance(gt, pred)
    return dist / len(gt)

def compute_wer(gt: str, pred: str) -> float:
    # Word Error Rate = Levenshtein(gt_words, pred_words) / len(gt_words)
    gt_words = gt.split()
    pred_words = pred.split()
    if not gt_words:
        return 0.0 if not pred_words else 1.0
    dist = levenshtein_distance(gt_words, pred_words)
    return dist / len(gt_words)

for img_name in ['sample_text_only.png', 'sample_scanned.png']:
    p = Path('backend/tests/fixtures') / img_name
    res = OcrService.extract_text(p)
    print(f"=== {img_name} ===")
    lines = [r['text'] for r in res]
    full_text = " ".join(lines)
    print("Extracted:")
    for l in lines:
        print(f"  {l}")
    print()

