from pathlib import Path
import re

js_code = Path("frontend/app/studio.js").read_text(encoding="utf-8")
html_code = Path("frontend/index.html").read_text(encoding="utf-8")

# Let's inspect all document.getElementById calls in studio.js
ids = re.findall(r"document\.getElementById\(['\"](.*?)['\"]\)", js_code)
html_id_set = set(re.findall(r'id=["\'](.*?)["\']', html_code))

for i in ids:
    if i not in html_id_set:
        print(f"MISSING ID: {i}")

# Check any querySelector or querySelectorAll
qs = re.findall(r"querySelector(?:All)?\(['\"](.*?)['\"]\)", js_code)
print(f"QuerySelectors: {qs}")

# Check imports
imports = re.findall(r"import\s+.*?\s+from\s+['\"](.*?)['\"]", js_code)
print(f"Imports: {imports}")
for imp in imports:
    imp_path = (Path("frontend/app") / imp).resolve()
    print(f"Import {imp} -> {imp_path} exists: {imp_path.exists()}")

