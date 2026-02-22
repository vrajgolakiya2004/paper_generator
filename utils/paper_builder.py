import os
import re
import logging
from docx import Document
from docx.oxml import OxmlElement
from docx.text.paragraph import Paragraph
from docx.enum.text import WD_ALIGN_PARAGRAPH

logger = logging.getLogger("paper_builder") 
logger.setLevel(logging.INFO)

UNDERLINE_RE = re.compile(r"_{3,}")
OR_RE = re.compile(r"^\s*OR\s*$", re.IGNORECASE)

def _strip_long_pair_labels_builder(text: str, qnum: int | None = None) -> str:
    """
    Extra safety on the builder side:
    strip any 'Q-<num> (A/B).', '(A).', '(B).' at the start of a block.

    This catches cases where:
    - JSON mode was bypassed (legacy text mode)
    - or old cache still contains numbered content
    """
    if not text:
        return ""

    t = text.strip()

    # If we know the question number, strip that specifically first
    if qnum is not None:
        t = re.sub(
            rf"^\s*Q[-\s]*{qnum}\s*\([ABab]\)\.?\s*",
            "",
            t,
            flags=re.IGNORECASE,
        )

    # Generic: strip any 'Q-<num> (A/B).' at start
    t = re.sub(
        r"^\s*Q[-\s]*\d+\s*\([ABab]\)\.?\s*",
        "",
        t,
        flags=re.IGNORECASE,
    )

    # Strip leading '(A).' or '(B).'
    t = re.sub(
        r"^\s*\([ABab]\)\.?\s*",
        "",
        t,
        flags=re.IGNORECASE,
    )

    # Strip bare 'Q-<num>' if still present
    t = re.sub(
        r"^\s*Q[-\s]*\d+\.?\s*",
        "",
        t,
        flags=re.IGNORECASE,
    )

    # Strip leading 'OR' if somehow present
    t = re.sub(
        r"^\s*OR\s*",
        "",
        t,
        flags=re.IGNORECASE,
    )

    return t.strip()


def _insert_paragraph_after(paragraph, text=""):
    new_p = OxmlElement("w:p")
    paragraph._p.addnext(new_p)
    p = Paragraph(new_p, paragraph._parent)
    if text:
        p.text = text
    return p


def _write_text(obj, text):
    if not hasattr(obj, "text"):
        return False
    try:
        # NEW: If the object currently contains only underscores/placeholders, 
        # we completely replace it.
        current_text = obj.text or ""
        # If it's mostly underscores or empty
        if set(current_text.strip()) <= {"_", ".", " "}:
            obj.text = text
        else:
            # Otherwise we overwrite simply
            obj.text = text
        return True
    except Exception as e:
        logger.debug(f"Failed writing text: %s", e)
        return False


def _clean_text(qtext):
    q = (qtext or "").strip()
    q = re.sub(r"\.\s*\.", ".", q)
    q = re.sub(r"\s+", " ", q)
    # remove stray "Difficulty:" or similar long-tail tokens
    q = re.sub(r"\bDifficulty\s*:\s*\w+\b", "", q, flags=re.IGNORECASE)
    # remove duplicated short verbs like "Explain Explain"
    q = re.sub(r"\b(Explain|Describe)\s+\1\b", r"\1", q, flags=re.IGNORECASE)
    return q.strip()

def _clean_option_text(opt: str) -> str:
    """
    Remove any leading option label(s) like '(A)', 'A)', 'A.', '(a)', repeated labels,
    and trim whitespace. Keeps only the option content.

    Examples:
      "(a) (A) 2 cm" -> "2 cm"
      "C) 8 cm"       -> "8 cm"
      "(D). 16 cm"    -> "16 cm"
    """
    if not opt:
        return ""
    t = opt.strip()

    # remove any leading repeated labels like "(A)", "A)", "A.", "(a).", possibly repeated
    t = re.sub(r'^(?:\(?[A-Da-d]\)?[.)]?\s*)+', '', t)

    # remove accidental duplicate label tokens inside parentheses at start (defensive)
    t = re.sub(r'^\s*[:\-–—]\s*', '', t)  # remove leading separators if any
    return t.strip()


def _split_inline_options(line):
    """
    Return (question_text, [opt1,opt2,opt3,opt4]) handling:
    - options on following lines (usual case)
    - inline like "Q. Who? (A) x (B) y (C) z (D) w"
    - inline separated by / or ; fallback
    """
    # find (A) ... patterns
    opts = re.findall(r"\([A-Da-d]\)\s*([^(\n]+)", line)
    if opts and len(opts) >= 2:
        opts = [o.strip() for o in opts]
        # if there are exactly 4 return
        return re.split(r"\([A-Da-d]\)", line)[0].strip(), opts[:4]
    # try semicolon or slash split
    if ";" in line:
        parts = [p.strip() for p in line.split(";") if p.strip()]
        if len(parts) >= 4:
            return "", parts[:4]
    if "/" in line and line.count("/") >= 3:
        parts = [p.strip() for p in line.split("/") if p.strip()]
        if len(parts) >= 4:
            return "", parts[:4]
    return line.strip(), []

def _clean_option_text(opt: str) -> str:
    """
    Remove ANY leading labels:
    (A), A), A., (a), (B), b), etc.
    Remove repeated labels.
    Output ONLY pure text.
    """
    if not opt:
        return ""
    t = opt.strip()

    # strip repeated labels like "(A) (a) (B)"
    t = re.sub(r'^(?:\(?[A-Da-d]\)?[.)]?\s*)+', '', t)

    return t.strip()

def _format_mcq(target, qtext, qnum):
    """
    Smart MCQ Formatter with Deep Scan:
    1. Writes the question stem.
    2. Scans ahead (skipping blank lines) to find option placeholders.
    3. Overwrites them if found; otherwise inserts new lines.
    """
    if not (qtext or "").strip():
        _write_text(target, "")
        return

    qtext = _clean_text(qtext)
    lines = [l.strip() for l in qtext.split("\n") if l.strip()]

    question_line = lines[0] if lines else ""
    options = []
    
    # Extract options
    if len(lines) > 1:
        for l in lines[1:]:
            opt = _clean_option_text(l)
            if opt: options.append(opt)
    
    if not options:
        question_line, inline_opts = _split_inline_options(question_line)
        if inline_opts:
            options = [_clean_option_text(o) for o in inline_opts]

    # Ensure 4 options
    while len(options) < 4:
        options.append("Option")

    # 1. Write Stem
    _write_text(target, f"{qnum}. {question_line}")

    # 2. Write Options with Empty Line Skipping
    labels = ["(a)", "(b)", "(c)", "(d)"]
    labels_clean = ["a", "b", "c", "d"]
    
    current_para = target
    
    for i in range(4):
        opt_text = f"{labels[i]} {options[i]}"
        
        # --- LOOKAHEAD LOGIC START ---
        scan_ptr = current_para._p.getnext()
        found_placeholder = False
        placeholder_para = None
        
        # Scan up to 5 paragraphs ahead to skip blank lines
        steps = 0
        while scan_ptr is not None and steps < 5:
            try:
                temp_para = Paragraph(scan_ptr, current_para._parent)
                txt = (temp_para.text or "").strip().lower()
                
                # If blank line, keep scanning
                if not txt:
                    scan_ptr = scan_ptr.getnext()
                    steps += 1
                    continue

                # Check if this looks like the specific option placeholder we need
                # Matches: "(a)", "a)", "a.", or just "_______"
                is_match = (
                    txt.startswith(labels[i]) or 
                    txt.startswith(f"{labels_clean[i]}.") or 
                    txt.startswith(f"{labels_clean[i]})") or
                    set(txt) <= {"_", ".", " "} # Only underscores/dots
                )

                if is_match:
                    placeholder_para = temp_para
                    found_placeholder = True
                
                # Whether match or mismatch, we stop scanning once we hit text
                break 
            except Exception:
                break
        # --- LOOKAHEAD LOGIC END ---

        if found_placeholder and placeholder_para:
            # Overwrite existing placeholder
            _write_text(placeholder_para, opt_text)
            current_para = placeholder_para
        else:
            # Insert new if not found
            current_para = _insert_paragraph_after(current_para, opt_text)
            
def _cleanup_stray_b_paragraphs(target, qnum):
    """
    After building a long-pair block, clean up:
    - placeholder 'Q-n (B). ________' lines
    - stray 'OR' lines that appear after the real B question.

    This fixes dirty templates like the Mid-Term and universal templates.
    """
    p = target._p.getnext()
    seen_real_b = False

    # look ahead a few paragraphs; enough to catch the junk around this pair
    for _ in range(10):
        if p is None:
            break
        try:
            par = Paragraph(p, target._parent)
            txt = (par.text or "").strip()
        except Exception:
            break

        # remove placeholder "Q-n (B). ________" lines
        m = re.match(rf"Q[-\s]*{qnum}\s*\(B\)\.?\s*(.*)$", txt, flags=re.IGNORECASE)
        if m:
            rest = m.group(1)
            # if rest is empty or only underscores/spaces, it's a placeholder -> nuke it
            if not rest or set(rest) <= {"_", " "}:
                par.text = ""
                p = p.getnext()
                continue
            else:
                # this is the real B line we just wrote (has real text)
                seen_real_b = True

        # after we've seen a real B line, any pure 'OR' is suspicious junk
        if seen_real_b and OR_RE.fullmatch(txt or ""):
            par.text = ""

        p = p.getnext()


def _format_long_pair(target, qtext, qnum, next_b_text=None):
    """
    Fill A/B long-answer pairs.

    Cases handled:
    - "Q-1 (A) ... OR ... Q-1 (B) ..." in a single block
    - Only A provided -> auto-generate B and insert an OR line
    """
    qtext = _clean_text(qtext)
    # strip marks tokens like "(10 Marks)" etc.
    qtext = re.sub(r"\(\s*\d+\s*Marks?\s*\)", "", qtext, flags=re.IGNORECASE).strip()
    # remove trailing 'OR' if model left it dangling
    qtext = re.sub(r"\bOR\b\s*$", "", qtext, flags=re.IGNORECASE).strip()

    # combined A/B in one block: "(A) ... OR (B) ..."
    if re.search(r"\(A\).*?\bOR\b.*?\(B\)", qtext, re.IGNORECASE | re.S):
        parts = re.split(r"\bOR\b", qtext, maxsplit=1, flags=re.IGNORECASE)
        raw_a = parts[0] if len(parts) > 0 else ""
        raw_b = parts[1] if len(parts) > 1 else ""

        # STRIP labels from both halves
        a_text = _strip_long_pair_labels_builder(raw_a, qnum)
        b_text = _strip_long_pair_labels_builder(raw_b, qnum)

        if not a_text:
            a_text = "Explain an important concept."
        if not b_text:
            b_text = "Write a short note on a related concept."

        _write_text(target, f"Q-{qnum} (A). {a_text}")

        # Insert a fresh OR line regardless of any junk in the original
        or_para = _insert_paragraph_after(target, "OR")
        or_para.alignment = WD_ALIGN_PARAGRAPH.CENTER

        # Insert the B part
        _insert_paragraph_after(or_para, f"Q-{qnum} (B). {b_text}")
        # Ensure a blank line after the OR block
        _insert_paragraph_after(or_para, "")

        _cleanup_stray_b_paragraphs(target, qnum)
        return

    # case: only A provided (most common when using JSON-mode block "(A). ...")
    # First strip any labels the model might have added
    qtext = _strip_long_pair_labels_builder(qtext, qnum)
    _write_text(target, f"Q-{qnum} (A). {qtext}")

    # check next para for OR presence to avoid double-OR
    next_p = target._p.getnext()
    duplicate_or = False
    if next_p is not None:
        try:
            next_text = getattr(next_p, "text", "") or ""
            duplicate_or = bool(OR_RE.search(next_text))
        except Exception:
            duplicate_or = False

    if not duplicate_or:
        or_para = _insert_paragraph_after(target, "OR")
        or_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    else:
        # normalize existing OR paragraph
        or_para = Paragraph(next_p, target._parent)
        or_para.text = "OR"
        or_para.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # improved auto alternate generation if next_b_text is missing or generic
    if not next_b_text or "Alternate" in (next_b_text or ""):
        # drop leading verbs like Explain/Describe/Discuss/Define/Write
        words = qtext.split()
        if words and words[0].lower() in {"explain", "describe", "discuss", "define", "write"}:
            core = words[1:7]
        else:
            core = words[:6]
        topic_fragment = " ".join(core).strip()
        if topic_fragment:
            b_text = f"Write a short note on {topic_fragment}."
        else:
            b_text = "Write a short note on the above concept."
    else:
        b_text = _strip_long_pair_labels_builder(next_b_text, qnum)

    # cleanup repeated verbs
    b_text = re.sub(r"\b(Explain|Describe)\s+\1\b", r"\1", b_text, flags=re.IGNORECASE)

    _insert_paragraph_after(or_para, f"Q-{qnum} (B). {b_text}")
    # ensure single blank line after OR block
    following = or_para._p.getnext()
    if following is None or (getattr(following, "text", "").strip() != ""):
        _insert_paragraph_after(or_para, "")

    _cleanup_stray_b_paragraphs(target, qnum)


def build_paper(
    template_path,
    generated_blocks,
    output_path,
    default_marks=10,
    preserve_layout=True,
    reset_qnum_per_section=True,
):
    """
    `generated_blocks` is a list of dicts:
    {
        "section": str,
        "type": "mcq" | "short" | "true_false" | "long_pair" | "generic" | None,
        "header_idx": int | None,
        "placeholders": [doc_idx, ...],
        "questions": [str, ...]
    }

    RULE: We ONLY overwrite placeholders. We NEVER remove or append
    arbitrary header/footer text. Existing headers/footers/logos remain
    exactly as in the template.
    """
    doc = Document(template_path)

    paragraphs = list(doc.paragraphs)

    table_cells = []
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                table_cells.append(cell)

    editable = [{"type": "para", "obj": p, "idx": i} for i, p in enumerate(paragraphs)]
    offset = len(editable)
    for i, c in enumerate(table_cells):
        editable.append({"type": "cell", "obj": c, "idx": offset + i})
    idx_map = {e["idx"]: e for e in editable}

    # sort by header index to keep original layout order
    ordered_blocks = sorted(generated_blocks, key=lambda b: (b.get("header_idx") or 9999))

    qnum = 1
    for block in ordered_blocks:
        qtype = block.get("type")
        placeholders = block.get("placeholders", [])
        questions = block.get("questions", []) or []

        if not isinstance(placeholders, (list, tuple)):
            placeholders = list(placeholders.keys()) if isinstance(placeholders, dict) else []

        if reset_qnum_per_section:
            qnum = 1

        for i, doc_idx in enumerate(placeholders):
            if doc_idx not in idx_map:
                continue
            target = idx_map[doc_idx]["obj"]
            q = questions[i] if i < len(questions) else ""

            if qtype == "mcq":
                _format_mcq(target, q, qnum)
            elif qtype == "long_pair":
                _format_long_pair(target, q, qnum)
            else:
                clean_q = _clean_text(q)
                if not clean_q:
                    _write_text(target, "")
                    continue
                _write_text(target, f"Q-{qnum}. {clean_q}")

            qnum += 1

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    doc.save(output_path)
    logger.info("✅ Final clean formatted paper saved: %s", output_path)
    return output_path