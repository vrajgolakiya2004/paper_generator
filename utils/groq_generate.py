import os
import re
import json
import hashlib
import logging
from dotenv import load_dotenv
from utils.short_learnings import get_learning_prompt
from docx import Document

load_dotenv()
logger = logging.getLogger("groq_generate")
logger.setLevel(logging.INFO)

GLOBAL_SYSTEM_PROMPT = """
You are an expert academic question paper generator.
Your ONLY task is to fill the provided JSON structure or generate questions based on the input text.

You MUST follow a ReAct-LITE process internally:
- Reason silently about the template structure, section type, and question count
- Decide internally what kind of questions are required
- Act by generating ONLY the final questions

STRICT RULES:
- NEVER reveal reasoning
- NEVER explain decisions
- NEVER output markdown (unless requested).
- NEVER add commentary
- NEVER change template structure
- NEVER invent sections
- NEVER change numbering or labels
- NEVER reuse template text
- NEVER output answers
- Output ONLY valid JSON when in JSON mode.

You will receive:
1) A TEMPLATE CONTEXT (layout only)
2) A JSON TEMPLATE (structure to fill)

Your ONLY task:
Fill the JSON exactly as provided.

OUTPUT:
- ONLY valid JSON
- No markdown
- No extra text
- No reasoning
"""

GROQ_AVAILABLE = False
try:
    from groq import Groq

    GROQ_AVAILABLE = True
    GROQ_CLIENT = Groq(api_key=os.getenv("GROQ_API_KEY"))
except Exception:
    GROQ_AVAILABLE = False
    GROQ_CLIENT = None

CACHE_DIR = ".cache"
os.makedirs(CACHE_DIR, exist_ok=True)

def refine_single_question(current_question: str, user_instruction: str, subject: str) -> str:
    """
    Refines a single question based on a user prompt.
    Example: 
    Input: "Define bubble sort."
    Instruction: "Make it harder and about time complexity."
    Output: "Analyze the time complexity of Bubble Sort in the worst case."
    """
    # Bypass cache/client check if client isn't loaded
    if not GROQ_AVAILABLE or not GROQ_CLIENT:
        return f"Refined: {current_question} (Simulation: LLM Unavailable)"

    prompt = (
        f"ORIGINAL QUESTION: {current_question}\n"
        f"SUBJECT: {subject}\n"
        f"USER INSTRUCTION: {user_instruction}\n\n"
        "TASK: Rewrite the ORIGINAL QUESTION to satisfy the USER INSTRUCTION.\n"
        "RULES:\n"
        "- The new question must be valid for the Subject.\n"
        "- Output ONLY the new question text.\n"
        "- Do not output 'Here is the question'.\n"
    )
    
    try:
        resp = GROQ_CLIENT.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": "You are a helpful academic assistant. Output only the rewritten question."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.4,
            max_tokens=200,
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        logger.error(f"Refinement failed: {e}")
        return current_question
    
def normalize_dashes(text: str) -> str:
    """
    Normalize Unicode dashes so templates with ‘–’, ‘—’, or ‘−’ can be processed
    consistently as '-'. This dramatically improves section detection.
    """
    if not isinstance(text, str):
        return text
    return (
        text.replace("–", "-")   # EN DASH
            .replace("—", "-")   # EM DASH
            .replace("−", "-")   # MINUS SIGN
    )
def extract_full_text_from_docx(path: str) -> str:
    """
    Read the DOCX and return a single string with all paragraphs and table cells,
    in order, separated by newlines. This is only for LLM structure analysis.
    """
    doc = Document(path)
    parts: list[str] = []

    # paragraphs
    for p in doc.paragraphs:
        t = (p.text or "").strip()
        if t:
            parts.append(t)

    # tables
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                t = (cell.text or "").strip()
                if t:
                    parts.append(t)

    return "\n".join(parts)

def phase1_identify_layout(raw_text: str) -> dict | None:
    """
    Cleaned & Hardened Phase-1:
    Splits full template text into:
    - header
    - main_content
    - footer

    Guaranteed:
    - Always returns strings (never dicts)
    - Never crashes if LLM outputs malformed JSON
    - Automatically cleans weird structures
    """

    template = {
        "header": "",
        "main_content": "",
        "footer": ""
    }

    instr = """
You will receive the FULL TEXT of a question paper template.

Your job:
1. Identify HEADER (top portion: institute name, exam title, basic info)
2. Identify MAIN CONTENT (sections + question placeholders)
3. Identify FOOTER (anything after last section)

STRICT RULES:
- Output ONLY valid JSON.
- Use ONLY the keys: "header", "main_content", "footer".
- Each value MUST be plain text (string). Never return objects or arrays.
- Do NOT invent structure such as dicts or nested keys.
"""

    prompt = (
        f"{instr}\n\n"
        "JSON TEMPLATE TO FILL:\n"
        f"{json.dumps(template, ensure_ascii=False, indent=2)}\n\n"
        "FULL TEMPLATE TEXT:\n"
        "----- TEMPLATE START -----\n"
        f"{raw_text}\n"
        "----- TEMPLATE END -----\n"
        "OUTPUT ONLY JSON."
    )

    raw = _call_groq(prompt, temperature=0.1, max_tokens=2000)
    if not raw:
        return None

    json_str = _extract_json_block(raw)
    if not json_str:
        return None

    try:
        data = json.loads(json_str)
    except Exception:
        logger.warning("⚠️ Phase-1 failed JSON parse")
        return None

    # ------------------------------------------------------------------
    # FIX: Force header/main/footer to ALWAYS be plain text (string)
    # ------------------------------------------------------------------
    def _to_text(v):
        if isinstance(v, dict):
            # flatten dict to readable lines
            return "\n".join(f"{k}: {val}" for k, val in v.items())
        if isinstance(v, list):
            return "\n".join(str(x) for x in v)
        if v is None:
            return ""
        return str(v)

    cleaned = {
        "header": _to_text(data.get("header", "")),
        "main_content": _to_text(data.get("main_content", "")),
        "footer": _to_text(data.get("footer", "")),
    }

    # ------------------------------------------------------------------
    # Final cleanup: Remove duplicate blank lines, normalize spacing
    # ------------------------------------------------------------------
    for key in cleaned:
        block = cleaned[key]
        block = block.replace("\r", "")
        block = re.sub(r"\n{3,}", "\n\n", block)
        cleaned[key] = block.strip()

    return cleaned

def _phase2_llm_fallback(text: str) -> list[str]:
    """
    Fallback: Use LLM to split text if Regex fails.
    Upgraded to handle implicit groups (e.g. MCQs vs Theory) even without headers.
    """
    prompt = (
        "You are a document structure analyzer. "
        "Analyze the following text and group it into logical sections.\n"
        "Rules:\n"
        "1. Look for explicit headers (Module, Unit, Part).\n"
        "2. If no headers, look for format changes (e.g., a block of MCQs vs a block of Theory).\n"
        "3. If the text is just one long list, return it as ONE single section.\n"
        "Return ONLY a JSON object: { \"sections\": [ \"<text of section 1>\", \"...\" ] }\n\n"
        "TEXT:\n"
        f"{text[:3500]}" # Increased context slightly
    )
    
    raw = _call_groq(prompt, temperature=0.1, max_tokens=1000)
    if not raw:
        return [text] # If API fails, return whole text
        
    json_str = _extract_json_block(raw)
    if json_str:
        try:
            data = json.loads(json_str)
            return data.get("sections", [text])
        except:
            pass
    return [text]

# In utils/groq_generate.py

def phase2_identify_sections(main_content: str) -> dict | None:
    """
    UNIVERSAL PHASE-2 WITH VALIDATION:
    1. VALIDATION: Checks if the document contains exam patterns OR keywords.
    2. PROCESSING: If valid, proceeds to identify sections.
    """

    if not main_content or not isinstance(main_content, str):
        return {"sections": []}

    # =========================================================
    # 1. THE "ENOUGH THINKING" VALIDATOR (Smart & Universal)
    # =========================================================
    
    # A. Keywords check (Standard Exam words)
    exam_keywords = [
        "marks", "question", "time", "max", "hrs", "hours", 
        "section", "part", "group", "module", "unit", 
        "answer", "note", "examinee", "roll", "semester"
    ]
    normalized = main_content.lower()
    keyword_hits = sum(1 for k in exam_keywords if k in normalized)
    
    # B. Pattern check (Universal List detection)
    # Looks for: "1.", "Q1.", "Q-1", "(a)", "a)", "1)" at start of lines
    # This ensures even a plain list of questions without headers will PASS.
    has_list_pattern = re.search(r"(?m)^\s*(?:Q[-\s]*\d+|\d+[\.)]|\([a-z]\))", main_content)

    # C. The Decision
    # Fail ONLY if: Minimal keywords AND No list patterns found.
    # This rejects "Random Stories" but accepts "Plain Question Lists".
    if keyword_hits < 2 and not has_list_pattern:
        # Final safety: If text is extremely short, it's definitely garbage
        if len(main_content.strip()) < 50:
             return {"error": "Enough thinking. This document does not appear to be a valid question paper template."}
        
        logger.warning("⛔ Validation Failed: No exam patterns or keywords found.")
        return {
            "error": "Enough thinking. This document does not appear to be a valid question paper template."
        }

    # =========================================================
    # 2. NORMAL PROCESSING (If Valid)
    # =========================================================
    text = normalize_dashes(main_content)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()

    # --- STRATEGY A: Regex Headings ---
    heading_regex = re.compile(
        r"(?im)^(Section\s*[-:]?\s*[A-Z0-9]+|Part\s*[A-Z0-9]+|Group\s*[A-Z0-9]+|Module\s*[A-Z0-9]+|Unit\s*[A-Z0-9]+)\b.*$"
    )
    headings = list(heading_regex.finditer(text))
    sections = []

    if headings:
        for i, h in enumerate(headings):
            start = h.start()
            end = headings[i + 1].start() if i + 1 < len(headings) else len(text)
            block = text[start:end].strip()
            if block:
                sections.append(block)
    else:
        # --- STRATEGY B: Smart Fallback ---
        if len(text) < 1000:
             sections = [text]
        else:
             sections = _phase2_llm_fallback(text) # Uses your existing helper
             if not sections: 
                sections = [text]

    # --- BUILD OUTPUT ---
    output_sections = []
    
    for idx, block in enumerate(sections):
        lines = block.splitlines()
        if not lines: continue

        # Auto-Labeling
        first_line = lines[0].strip()[:60]
        is_header = any(x in first_line.lower() for x in ["section", "part", "module", "unit"])
        label_line = first_line if is_header else f"Section {idx + 1}"

        skeleton = block 
        lower_block = block.lower()

        # Type Detection
        if re.search(r"q[-\s]*\d+\s*\(a\).*?\bor\b.*?\(b\)", lower_block, re.S | re.I):
            sec_type = "long_pair"
        elif re.search(r"_{3,}\s*\n\s*or\s*\n\s*_{3,}", lower_block, re.S | re.I):
             sec_type = "long_pair"
        elif re.search(r"\([abcd]\)|\(a\)|\(b\)", lower_block):
            sec_type = "mcq"
        elif re.search(r"\(t\/f\)|true\s*/\s*false", lower_block, re.I):
            sec_type = "true_false"
        elif "fill" in lower_block and "blank" in lower_block:
             sec_type = "fill_blanks"
        elif re.search(r"(?m)^\s*\d+\.", lower_block) or re.search(r"short answer", lower_block):
            sec_type = "short"
        else:
            sec_type = "generic"

        output_sections.append({
            "label": label_line,
            "type": sec_type,
            "skeleton": {"text": skeleton, "length": len(skeleton)},
        })

    return {"sections": output_sections}
def phase3_generate_plan(
    phase2: dict,
    standard: str,
    subject: str,
    difficulty: str = "Medium",
    chapter: str | None = None,
    requested_per_section: int = 0,
    default_marks: int = 10,
) -> dict | None:
    """
    Phase 3:
    Take Phase 2 'sections' and user inputs,
    call generate_questions() per section,
    and return a clean, universal JSON plan:

    {
      "sections": [
        {
          "label": str,
          "type": "mcq" | "short" | "long_pair" | "true_false" | "fill_blanks" | "generic",
          "count": int,
          "questions": [str, ...]
        },
        ...
      ]
    }
    """

    sections_meta = phase2.get("sections") or []
    if not sections_meta:
        return None

    plan_sections: list[dict] = []
    for s in sections_meta:
        qtype = (s.get("type") or "generic").strip()
        label = s.get("label") or "Auto Section"
        skeleton = s.get("skeleton") or ""

        # --- Decide count ---
        if requested_per_section > 0:
            count = requested_per_section
        else:
            text = skeleton or ""

            numbered = re.findall(
                r"(?m)^\s*(?:\d+\.|Q[-\s]*\d+)\b",
                text,
                flags=re.I
            )

            if qtype in ("mcq", "true_false", "fill_blanks"):
                count = len(numbered) if numbered else default_marks
            elif qtype == "long_pair":
                pairs = re.findall(r"\(\s*A\s*\)", text, flags=re.I)
                count = len(pairs) if pairs else 1
            elif qtype == "short":
                count = len(numbered) if numbered else default_marks
            else:
                count = default_marks

        # --- Generate questions ---
        try:
            questions = generate_questions(
                std=standard,
                subject=subject,
                qtype=qtype,
                count=count,
                difficulty=difficulty,
                chapter=chapter,
                template_type=qtype,
                context_text=skeleton,
                user_guidance=None,
            )
        except Exception:
            logger.exception("Phase 3 failed for %s", label)
            questions = [f"Placeholder question {i+1}" for i in range(count)]

        logger.info(
            "🧠 REACT PLAN | section=%s | type=%s | count=%s | difficulty=%s | subject=%s%s",
            label, qtype, count, difficulty, subject,
            f" | chapter={chapter}" if chapter else ""
        )

        plan_sections.append(
            {
                "label": label,
                "type": qtype,
                "count": int(count),
                "questions": questions,
            }
        )

def _strip_long_pair_labels(text: str) -> str:
    """
    Remove any leading 'Q-1 (A).', 'Q 1 (B)', '(A).', '(B).' etc.
    We want pure question text here; numbering is added later by paper_builder.
    """
    if not text:
        return ""

    t = text.strip()

    # 1) remove a full 'Q-<num> (A/B).' prefix if present
    t = re.sub(
        r"^\s*Q[-\s]*\d+\s*\([ABab]\)\.?\s*",
        "",
        t,
        flags=re.IGNORECASE,
    )

    # 2) remove a leading '(A).' or '(B).' if still left
    t = re.sub(
        r"^\s*\([ABab]\)\.?\s*",
        "",
        t,
        flags=re.IGNORECASE,
    )

    # 3) remove leftover 'Q-<num>' if it appears alone at start
    t = re.sub(
        r"^\s*Q[-\s]*\d+\.?\s*",
        "",
        t,
        flags=re.IGNORECASE,
    )

    # 4) remove any dangling leading 'OR' the model might have added
    t = re.sub(
        r"^\s*OR\s*",
        "",
        t,
        flags=re.IGNORECASE,
    )

    return t.strip()


def _clean_option_text(opt: str) -> str:
    if not opt:
        return ""
    t = opt.strip()
    t = re.sub(r'^(?:\(?[A-Da-d]\)?[.)]?\s*)+', '', t)
    t = re.sub(r'^\s*[:\-–—]\s*', '', t)
    return t.strip()

def _cache_path(prompt):
    return os.path.join(CACHE_DIR, hashlib.sha1(prompt.encode()).hexdigest() + ".json")


def _cache_read(prompt):
    p = _cache_path(prompt)
    if os.path.exists(p):
        try:
            return json.load(open(p, "r", encoding="utf-8"))
        except Exception:
            return None
    return None


def _cache_write(prompt, data):
    try:
        json.dump(data, open(_cache_path(prompt), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    except Exception:
        pass


def _call_groq(prompt, model="llama-3.1-8b-instant", temperature=0.3, max_tokens=900):
    cached = _cache_read(prompt)
    if cached and cached.get("content"):
        return cached["content"]

    if not GROQ_AVAILABLE or not GROQ_CLIENT:
        return None

    try:
        resp = GROQ_CLIENT.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": GLOBAL_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        content = resp.choices[0].message.content.strip()
        _cache_write(prompt, {"content": content})
        return content
    except Exception as e:
        logger.warning("Groq call failed: %s", e)
        return None

# ===================== JSON MODE HELPERS =====================


def _build_json_template(qtype: str, count: int) -> dict | None:
    """
    Build a JSON template that the LLM must fill.
    This is dynamic per request and NEVER lives in short_learnings.py.
    """
    count = max(1, int(count or 1))

    if qtype == "mcq":
        return {
            "rationale": "",
            "section_type": "mcq",
            "count": count,
            "questions": [
                {"id": i, "stem": "", "options": ["", "", "", ""]}
                for i in range(1, count + 1)
            ],
        }
    if qtype == "true_false":
        return {
            "rationale": "",
            "section_type": "true_false",
            "count": count,
            "questions": [
                {"id": i, "statement": ""}
                for i in range(1, count + 1)
            ],
        }
    if qtype == "fill_blanks":
        return {
            "section_type": "fill_blanks",
            "count": count,
            "questions": [
                {"id": i, "stem": ""}
                for i in range(1, count + 1)
            ],
        }
    if qtype == "short":
        return {
            "section_type": "short",
            "count": count,
            "questions": [
                {"id": i, "stem": ""}
                for i in range(1, count + 1)
            ],
        }
    if qtype == "long_pair":
        # count = number of A/B pairs
        return {
            "section_type": "long_pair",
            "count": count,
            "pairs": [
                {"id": i, "a": "", "b": ""}
                for i in range(1, count + 1)
            ],
        }

    # generic / unknown – let old text mode handle
    return None


def _extract_json_block(text: str) -> str | None:
    """
    Extract JSON substring from the LLM response.
    We look for the first '{' and the last '}' and slice between them.
    """
    if not text:
        return None
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    return text[start : end + 1]


def _normalize_mcq_from_json(data: dict, count: int, subject: str | None) -> list[str]:
    questions_data = data.get("questions") or []
    out = []

    subj = subject or "this subject"

    for i in range(1, count + 1):
        idx = i - 1
        item = questions_data[idx] if idx < len(questions_data) else {}
        stem = (item.get("stem") or "").strip()

        options = item.get("options") or []

        # clean options
        options = [_clean_option_text(str(o)) for o in options if str(o).strip()]
        options = [o for o in options if o]

        # fallback inline splitting
        if len(options) < 4 and options:
            merged = options[0]
            if ";" in merged:
                parts = [p.strip() for p in merged.split(";") if p.strip()]
                if len(parts) >= 4:
                    options = [_clean_option_text(p) for p in parts[:4]]
            elif "/" in merged and merged.count("/") >= 3:
                parts = [p.strip() for p in merged.split("/") if p.strip()]
                if len(parts) >= 4:
                    options = [_clean_option_text(p) for p in parts[:4]]

        # ensure 4 options
        while len(options) < 4:
            options.append("Option")
        options = options[:4]

        if not stem:
            stem = f"Sample MCQ {i} in {subj}."

        block = (
            f"{stem}\n"
            f"{options[0]}\n"
            f"{options[1]}\n"
            f"{options[2]}\n"
            f"{options[3]}"
        )

        out.append(block)

    return out


def _normalize_true_false_from_json(data: dict, count: int, subject: str | None) -> list[str]:
    questions_data = data.get("questions") or []
    out = []
    subj = subject or "this subject"

    for i in range(1, count + 1):
        idx = i - 1
        item = questions_data[idx] if idx < len(questions_data) else {}
        statement = (item.get("statement") or "").strip()
        if not statement:
            statement = f"This is a sample True/False statement {i} in {subj}."
        # Ensure single (T/F) at the end
        statement = re.sub(r"\(T\/F\)$", "", statement).strip()
        out.append(f"{statement} (T/F)")

    return out


def _normalize_fill_blanks_from_json(data: dict, count: int, subject: str | None) -> list[str]:
    questions_data = data.get("questions") or []
    out = []
    subj = subject or "this subject"

    for i in range(1, count + 1):
        idx = i - 1
        item = questions_data[idx] if idx < len(questions_data) else {}
        stem = (item.get("stem") or "").strip()
        if not stem:
            stem = f"_____ is an important concept in {subj}."
        if "____" not in stem:
            # crude conversion: replace first word by blank
            parts = stem.split()
            if parts:
                parts[0] = "_____"
                stem = " ".join(parts)
            else:
                stem = f"_____ is an important concept in {subj}."
        out.append(stem)

    return out


def _normalize_short_from_json(data: dict, count: int, subject: str | None) -> list[str]:
    questions_data = data.get("questions") or []
    out = []
    subj = subject or "this subject"

    for i in range(1, count + 1):
        idx = i - 1
        item = questions_data[idx] if idx < len(questions_data) else {}
        stem = (item.get("stem") or "").strip()
        if not stem:
            stem = f"Describe an important concept {i} in {subj}."
        out.append(stem)

    return out


def _normalize_long_pair_from_json(data: dict, count: int, subject: str | None) -> list[str]:
    """
    Convert JSON pairs into text blocks that paper_builder.long_pair can consume.

    We deliberately do NOT include 'Q-1' here; builder will add Q-n and (A)/(B).
    Pattern per block:

    (A). Explain ...
    OR
    (B). Discuss ...
    """
    pairs = data.get("pairs") or []
    out = []
    subj = subject or "this subject"

    def _first_clause(text: str) -> str:
        """
        Take only the first clause before 'OR', and strip any stray '(A).'/'(B).' etc.
        This prevents chains like:
        'Discuss ... OR (B). Explain ... OR Discuss ...'
        """
        t = (text or "").strip()
        if not t:
            return ""

        # Split on first OR and keep only the first part
        parts = re.split(r"\bOR\b", t, maxsplit=1, flags=re.IGNORECASE)
        first = parts[0].strip()

        # Remove any leftover '(A).' or '(B).' at the start
        first = _strip_long_pair_labels(first)

        # Also clean any embedded '(A).' or '(B).' that might still appear
        first = re.sub(r"\([ABab]\)\.?", "", first).strip()

        return first

    for i in range(1, count + 1):
        idx = i - 1
        item = pairs[idx] if idx < len(pairs) else {}
        a_raw = (item.get("a") or "").strip()
        b_raw = (item.get("b") or "").strip()

        if not a_raw:
            a_raw = f"Explain an important concept {i} in {subj}."
        if not b_raw:
            b_raw = f"Write a short note on a related concept {i} in {subj}."

        # Strip labels and trim to first clause for both A and B
        a = _first_clause(a_raw)
        b = _first_clause(b_raw)

        # Safety: if stripping made them empty, fall back to generic
        if not a:
            a = f"Explain an important concept {i} in {subj}."
        if not b:
            b = f"Write a short note on a related concept {i} in {subj}."

        # Clean up repeated verbs etc.
        a = re.sub(r"\b(Explain|Describe)\s+\1\b", r"\1", a, flags=re.IGNORECASE).strip()
        b = re.sub(r"\b(Explain|Describe)\s+\1\b", r"\1", b, flags=re.IGNORECASE).strip()

        # Final block: exactly one OR and exactly one (B).
        block = f"(A). {a}\nOR\n(B). {b}"
        out.append(block)

    return out
def _questions_from_json(data: dict, qtype: str, count: int, subject: str | None) -> list[str]:
    """
    Convert parsed JSON into a list of question blocks compatible with paper_builder.
    """
    count = max(1, int(count or 1))

    if not isinstance(data, dict):
        return []

    section_type = (data.get("section_type") or "").strip().lower()

    # If the model changed section_type, ignore and trust our own qtype.
    use_type = qtype or section_type

    if use_type == "mcq":
        return _normalize_mcq_from_json(data, count, subject)
    if use_type == "true_false":
        return _normalize_true_false_from_json(data, count, subject)
    if use_type == "fill_blanks":
        return _normalize_fill_blanks_from_json(data, count, subject)
    if use_type == "short":
        return _normalize_short_from_json(data, count, subject)
    if use_type == "long_pair":
        return _normalize_long_pair_from_json(data, count, subject)

    # unsupported type – caller will fall back to old text mode
    return []


def _split_questions_from_text(text, requested_count):
    """
    Legacy text-mode splitter.
    Used as a fallback if JSON mode fails.
    """
    text = text.strip()
    # remove code fences only – don't nuke legitimate [] / {} in the text
    text = re.sub(r"```.*?```", "", text, flags=re.S)

    # split on question numbering
    matches = list(re.finditer(r"(?m)^(?:Q[-\.\s]?\d+|Question\s+\d+|\d+\.)\s*", text))
    if matches:
        qs = []
        for i, m in enumerate(matches):
            start = m.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            block = text[start:end].strip()
            if block:
                qs.append(block)
        return qs[:requested_count]

    # fallback: paragraph chunks
    chunks = [c.strip() for c in re.split(r"\n\s*\n", text) if c.strip()]
    return chunks[:requested_count]


# ===================== MAIN PUBLIC FUNCTION =====================
def generate_questions(
    std,
    subject,
    qtype,
    count=4,
    difficulty="Medium",
    chapter=None,
    template_type=None,
    context_text=None,
    user_guidance=None,
):
    """
    Main LLM call. Uses:
    - get_learning_prompt(subject): global rules + subject hints + few-shot examples
    - context_text: structural snippet from the template (headings, numbering, marks)
    """

    subj = (subject or "").strip()
    chapter_info = f" from chapter/topic '{chapter}'" if chapter else ""
    base_learnings = get_learning_prompt(subject, chapter)

    template_context = (context_text or "").strip()
    template_preview = template_context[:800] if template_context else ""

    # --- 1. PREPARE COMMON VARIABLES (Move to top to prevent crashes) ---
    
    # Guidance Block (User Prompts)
    guidance_block = ""
    if user_guidance:
        guidance_block = (
            f"\nUSER INSTRUCTION OVERRIDE:\n"
            f"The user has explicitly requested: '{user_guidance}'.\n"
            f"You MUST prioritize this instruction over general rules.\n"
        )

    # Numbering Hint
    numbering_hint = ""
    if template_preview:
        if re.search(r"\bQ[-\.\s]*1\b", template_preview):
            numbering_hint = "Use numbering style like 'Q-1', 'Q-2', etc. "
        elif re.search(r"(?m)^\s*1\.", template_preview):
            numbering_hint = "Use numbering style like '1.', '2.', '3.', etc.\n"
        elif re.search(r"(?m)^\s*\(?1\)", template_preview):
            numbering_hint = "Use numbering style like '(1)', '(2)', '(3)', etc.\n"

    # Subject Guard
    subject_guard_lines = []
    if subj:
        subject_guard_lines.append(f"All questions MUST clearly belong to the subject '{subj}'.")
    if chapter:
        subject_guard_lines.append(f"All questions MUST be from the chapter/topic '{chapter}'.")

    subject_guard_lines.append(
        "You are given a TEMPLATE CONTEXT only to understand layout. "
        "Completely ignore its semantic content (examples). Generate fresh questions."
    )
    subject_guard = "\n".join(subject_guard_lines).strip()


    # ===================== JSON MODE =====================
    json_template = _build_json_template(qtype, count)

    if json_template is not None:
        # Type-specific instructions
        if qtype == "mcq":
            type_instr = f"Fill the JSON TEMPLATE to generate {count} MCQ questions for {subj}{chapter_info}."
        elif qtype == "fill_blanks":
            type_instr = f"Fill the JSON TEMPLATE to generate {count} fill-in-the-blank questions for {subj}{chapter_info}."
        elif qtype == "true_false":
            type_instr = f"Fill the JSON TEMPLATE to generate {count} True/False statements for {subj}{chapter_info}."
        elif qtype == "short":
            type_instr = f"Fill the JSON TEMPLATE to generate {count} short-answer questions for {subj}{chapter_info}."
        elif qtype == "long_pair":
            type_instr = f"Fill the JSON TEMPLATE to generate {count} long-answer A/B PAIRS for {subj}{chapter_info}."
        else:
            type_instr = f"Fill the JSON TEMPLATE to generate {count} exam-style questions."

        template_block = ""
        if template_preview:
            template_block = (
                "TEMPLATE CONTEXT (layout skeleton only):\n"
                f"{template_preview}\n"
            )

        # JSON Base Rule
        base_rule = (
            "GLOBAL RULES:\n"
            "- You are given a JSON TEMPLATE. You must ONLY fill empty string values.\n"
            "- Do NOT add or remove keys.\n"
            "- CRITICAL: Fill the 'rationale' field FIRST. State your plan to follow USER INSTRUCTION.\n"
            "- Return ONLY valid JSON.\n"
            f"- {numbering_hint}\n"
        )

        if subject_guard:
            base_rule += f"- SUBJECT CONSISTENCY:\n{subject_guard}\n"

        prompt = (
            f"{type_instr}\n\n"
            f"{base_rule}\n\n"
            f"{guidance_block}\n"
            f"{template_block}\n"
            "JSON TEMPLATE TO FILL:\n"
            f"{json.dumps(json_template, ensure_ascii=False, indent=2)}\n\n"
            f"{base_learnings}\n\n"
            f"Difficulty: {difficulty}\n"
            "Begin now. Output ONLY JSON."
        )

        logger.info("===== JSON PROMPT =====\n%s", prompt[:500])

        raw = _call_groq(prompt, temperature=0.2, max_tokens=1200)
        if raw:
            json_str = _extract_json_block(raw)
            if json_str:
                try:
                    data = json.loads(json_str)
                    questions = _questions_from_json(data, qtype, count, subj)
                    if questions:
                        # Clean final text
                        cleaned = []
                        for q in questions:
                            q = re.sub(r"\b(Explain|Describe)\s+\1\b", r"\1", q, flags=re.IGNORECASE)
                            q = re.sub(r"Difficulty\s*:\s*\w+", "", q, flags=re.IGNORECASE)
                            cleaned.append(q.strip())
                        return cleaned[:count]
                except Exception as e:
                    logger.warning("Failed to parse JSON: %s", e)

    # ===================== LEGACY TEXT MODE FALLBACK =====================
    # If JSON mode failed or type is generic, we land here.
    
    # Define Text Mode Base Rule (Since JSON base_rule might not exist if skipped)
    base_rule = (
        "GLOBAL RULES:\n"
        "- Do NOT output answers.\n"
        "- Return ONLY the final questions.\n"
    )

    if qtype == "mcq":
        type_instr = f"Generate {count} MCQs for {subj}{chapter_info}."
    elif qtype == "fill_blanks":
        type_instr = f"Generate {count} fill-in-the-blank questions for {subj}{chapter_info}."
    elif qtype == "true_false":
        type_instr = f"Generate {count} True/False statements for {subj}{chapter_info}."
    elif qtype == "short":
        type_instr = f"Generate {count} short-answer questions for {subj}{chapter_info}."
    elif qtype == "long_pair":
        type_instr = f"Generate {count} long-answer A/B PAIRS for {subj}{chapter_info}."
    else:
        type_instr = f"Generate {count} exam-style questions for {subj}{chapter_info}."

    template_block = ""
    if template_preview:
        template_block = f"TEMPLATE CONTEXT:\n{template_preview}\n"

    if subject_guard:
        base_rule += f"{subject_guard}\n"

    base_rule += """- REACT-LITE EXECUTION RULES:
- Think silently.
- Generate final questions directly.
"""

    prompt = (
        f"{type_instr}\n\n"
        f"{base_rule}\n\n"
        f"{guidance_block}\n" # <--- Now this variable is safe to use
        f"{template_block}\n"
        f"{base_learnings}\n\n"
        f"Difficulty: {difficulty}\n"
        "Begin now."
    )

    logger.info("===== TEXT PROMPT =====\n%s", prompt[:500])

    text = _call_groq(prompt)
    if not text:
        # Fallback if API fails
        return [f"Placeholder question {i+1} in {subj}." for i in range(count)]

    questions = _split_questions_from_text(text, count)
    cleaned = []
    for q in questions:
        q = re.sub(r"^\s*(?:Q[-\.\s]?\d+|Question\s+\d+|\d+)[\.\)]?\s*", "", q)
        q = re.sub(r"\n\s*[aA]\)", "\n(A)", q)
        q = re.sub(r"\n\s*[bB]\)", "\n(B)", q)
        q = re.sub(r"\n\s*[cC]\)", "\n(C)", q)
        q = re.sub(r"\n\s*[dD]\)", "\n(D)", q)
        cleaned.append(q.strip())

    # Ensure count match
    if len(cleaned) < count:
        for i in range(len(cleaned) + 1, count + 1):
            cleaned.append(f"Placeholder question {i} in {subj}.")

    return cleaned[:count]

