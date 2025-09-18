import pdfplumber
import re
from typing import List, Dict

def extract_text_from_pdf(path: str) -> str:
    text = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text() or ""
            text.append(page_text)
    return "\n".join(text)

def chunk_into_clauses(text: str, max_chars: int = 600) -> List[Dict]:
    parts = re.split(r'\n{1,}|\r\n{1,}', text)
    chunks = []
    buffer = ""
    idx = 0
    for p in parts:
        p = p.strip()
        if not p:
            continue
        if re.match(r'^\d+[\).\s]|^Clause\s+\d+', p, flags=re.I) and buffer:
            chunks.append({"id": f"clause_{idx}", "text": buffer.strip()})
            idx += 1
            buffer = p + " "
        else:
            if len(buffer) + len(p) > max_chars:
                if buffer:
                    chunks.append({"id": f"clause_{idx}", "text": buffer.strip()})
                    idx += 1
                buffer = p + " "
            else:
                buffer += p + " "
    if buffer.strip():
        chunks.append({"id": f"clause_{idx}", "text": buffer.strip()})
    return chunks
