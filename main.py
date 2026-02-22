import os
import logging
from datetime import datetime
from enum import Enum
import re
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
import shutil
from utils.paper_builder import build_paper

from fastapi import FastAPI, UploadFile, File, Form, Query
from fastapi.responses import FileResponse, JSONResponse
from utils.groq_generate import normalize_dashes
from docx.enum.text import WD_ALIGN_PARAGRAPH


from docx import Document  # NEW: used to build final paper

from utils.short_learnings import get_learning_prompt
from utils.groq_generate import generate_questions, refine_single_question
from utils.groq_generate import (
    extract_full_text_from_docx,
    phase1_identify_layout,
    phase2_identify_sections,
    phase3_generate_plan,
)

UPLOAD_FOLDER = "uploads"
OUTPUT_FOLDER = "generated_papers"
LOG_FOLDER = "logs"
CACHE_FOLDER = ".cache"
for folder in (UPLOAD_FOLDER, OUTPUT_FOLDER, LOG_FOLDER, CACHE_FOLDER):
    os.makedirs(folder, exist_ok=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("papergen")

app = FastAPI(title="Universal AI Question Paper Generator")


class Difficulty(str, Enum):
    easy = "Easy"
    medium = "Medium"
    hard = "Hard"
    mixed = "Mixed"

class RenderRequest(BaseModel):
    template_filename: str
    generated_blocks: List[Dict[str, Any]]
    # Add these two fields:
    header_text: str = ""
    footer_text: str = ""

class RenderRequest(BaseModel):
    template_filename: str
    generated_blocks: List[Dict[str, Any]]
    header_text: str = ""
    footer_text: str = ""

class RefineRequest(BaseModel):
    subject: str
    section_index: int       # Which section (0, 1, 2...)
    question_index: int      # Which question inside that section (0, 1, 2...)
    user_prompt: str         # Instruction: "Make it harder", "Change to Bubble Sort"
    generated_blocks: List[Dict[str, Any]] # The FULL JSON you have so far

def extract_count(skeleton: Any, qtype: str, default_marks: int = 10) -> int:
    """
    Robust extraction for text, dicts, and visual placeholders.
    Updated to handle templates that use underscores (____) instead of explicit numbers.
    """
    # 1. Extract the raw text string
    if isinstance(skeleton, dict):
        text = skeleton.get("text", "") or ""
    else:
        text = str(skeleton or "")

    # -------------------------------
    # GLOBAL: Common Pattern Detection
    # -------------------------------
    
    # 1. Visual Placeholders: Lines that are mostly underscores, dots, or dashes
    # e.g. "__________" or "................"
    visual_placeholders = re.findall(r"(?m)^\s*[_.\-]{4,}\s*$", text)
    
    # 2. Numbered Placeholders: e.g. "1. _______" or "Q1. ......."
    # Catches cases where there is a number but no text
    numbered_placeholders = re.findall(r"(?m)^\s*(?:Q[-\s]*\d+|\d+)[\.\)]?\s*[_.]+", text)

    # 3. Marks-based Inference: e.g. "(5 x 1 = 5)"
    marks_match = re.search(r"\((\d+)\s*[×x]\s*\d+", text)
    marks_count = int(marks_match.group(1)) if marks_match else None

    # -------------------------------
    # TYPE-SPECIFIC LOGIC
    # -------------------------------

    if qtype == "mcq":
        # Priority 1: Standard numbered stems (1. Question...)
        mcq_nums = re.findall(r"(?m)^\s*\d+\.\s*", text)
        if len(mcq_nums) > 1:
            return len(mcq_nums)
        
        # Priority 2: Visual/Numbered placeholders (1. ______)
        if len(numbered_placeholders) > 0:
            return len(numbered_placeholders)
            
        # Priority 3: Guess based on marks
        if marks_count:
            return marks_count
            
        return default_marks

    elif qtype == "long_pair":
        # Priority 1: Explicit OR with underscores (Visual Placeholder for OR)
        # e.g. "_______ \n OR \n _______"
        or_matches = re.findall(r"_{4,}\s*\n\s*OR\s*\n\s*_{4,}", text, flags=re.I | re.MULTILINE)
        if or_matches:
            return len(or_matches)
        
        # Priority 2: Standard (A)/(B) detection
        pairs = re.findall(r"\(A\)", text, re.IGNORECASE)
        if pairs:
            return len(pairs)
            
        return 1

    elif qtype == "short":
        # Priority 1: Numbered lines (Q1. ...)
        short_nums = re.findall(r"(?m)^\s*(?:Q[-\s]*\d+|\d+)\.\s*", text)
        if len(short_nums) > 1:
            return len(short_nums)
            
        # Priority 2: Visual Placeholders (lines of just underscores)
        # This is critical for templates like "Q1. _____" where text extraction might miss the "Q1"
        if len(visual_placeholders) > 1:
            return len(visual_placeholders)

        if marks_count:
            return marks_count

        return default_marks

    elif qtype == "true_false":
        # Priority 1: Lines ending in (T/F)
        tf_lines = re.findall(r"(?m)^\s*.*\b\(T\/F\)\b\s*$", text, flags=re.I)
        if tf_lines:
            return len(tf_lines)
            
        # Priority 2: Placeholders followed by (T/F)
        tf_placeholders = re.findall(r"_{4,}\s*\(T/F\)", text, flags=re.I)
        if tf_placeholders:
            return len(tf_placeholders)

        # Priority 3: Just counting (T/F) occurrences
        inline_tf = re.findall(r"\(T\/F\)", text, re.I)
        if inline_tf:
            return len(inline_tf)

    elif qtype == "fill_blanks":
        # Priority 1: Numbered lines
        fb_nums = re.findall(r"(?m)^\s*\d+\.\s*", text)
        if fb_nums:
            return len(fb_nums)
            
        # Priority 2: Just count the blanks
        if len(visual_placeholders) > 0:
            return len(visual_placeholders)

    # -------------------------------
    # FINAL FALLBACK
    # -------------------------------
    if marks_count:
        return marks_count

    return default_marks

def build_structural_context(raw_text: str) -> str:
    if not raw_text:
        return ""

    lines = [l for l in raw_text.splitlines() if l.strip()]
    struct_lines: list[str] = []

    layout_keywords_re = re.compile(
        r"(Section|Part|Group|Marks|Multiple Choice|MCQ|Short Answer|Long Answer|True|False|Fill|Match)",
        re.IGNORECASE,
    )
    qnum_re = re.compile(r"^(Q[-\.\s]?\d+|Question\s+\d+|\(?\d+\)|\d+\.)")

    for line in lines:
        stripped = line.strip()

        # --- Normalize noisy MCQ placeholder patterns like "(a) (A)" ---
        stripped = re.sub(
            r"\([a-d]\)\s*\([A-D]\)", 
            "(a)", 
            stripped, 
            flags=re.IGNORECASE
        )

        # Keep OR lines
        if re.fullmatch(r"OR", stripped, flags=re.IGNORECASE):
            struct_lines.append("OR")
            continue

        # Keep layout/meta lines with keywords
        if layout_keywords_re.search(stripped):
            struct_lines.append(stripped)
            continue

        # Keep only the numbering part of question lines
        m = qnum_re.match(stripped)
        if m:
            struct_lines.append(m.group(1))
            continue

        # Everything else is actual question content -> discard

    return "\n".join(struct_lines)

def assemble_docx(header_text: str, footer_text: str, blocks: list, output_path: str):
    """
    Builds the final DOCX from the plan. Used by both generate and render endpoints.
    """
    doc = Document()

    # 1. Header
    if header_text:
        for line in header_text.splitlines():
            if line.strip():
                p = doc.add_paragraph(line)
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        doc.add_paragraph("")  # Spacer

    # 2. Sections & Questions
    for block in blocks:
        section_title = block.get("section", "")
        qtype = block.get("type", "generic")
        questions = block.get("questions", [])

        if section_title:
            doc.add_paragraph(section_title)
            doc.add_paragraph("")

        qnum = 1
        
        # --- MCQ Format ---
        if qtype == "mcq":
            for q in questions:
                lines = [l for l in q.splitlines() if l.strip()]
                if not lines: continue
                doc.add_paragraph(f"{qnum}. {lines[0]}") # Stem
                opts = lines[1:]
                labels = ["(a)", "(b)", "(c)", "(d)"]
                while len(opts) < 4: opts.append("Option")
                for i in range(4):
                    doc.add_paragraph(f"    {labels[i]} {opts[i]}")
                doc.add_paragraph("")
                qnum += 1

        # --- Long Answer Pair ---
        elif qtype == "long_pair":
            for q in questions:
                for line in q.splitlines():
                    doc.add_paragraph(line)
                doc.add_paragraph("")
                qnum += 1

        # --- Generic / Short / True-False ---
        else:
            for q in questions:
                clean_q = q.strip()
                if re.match(r"^(Q[-\s]*)?\d+[\.)]", clean_q):
                    doc.add_paragraph(clean_q)
                else:
                    doc.add_paragraph(f"Q-{qnum}. {clean_q}")
                qnum += 1
            doc.add_paragraph("")

    # 3. Footer
    if footer_text:
        doc.add_paragraph("")
        for line in footer_text.splitlines():
            if line.strip():
                p = doc.add_paragraph(line)
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER

    doc.save(output_path)
    return output_path

@app.get("/")
async def home():
    return {"message": "Universal AI Question Paper Generator running", "docs": "/docs"}


@app.get("/analyze-learning")
async def analyze_learning(subject: str | None = Query(default=None)):
    """
    Return the full short-learning + few-shot prompt.
    Optional `subject` to see subject-specific context (python, math, dbms, etc.).
    """
    return {"short_learnings_context": get_learning_prompt(subject).strip()}


@app.post("/debug-phases")
async def debug_phases(file: UploadFile = File(...)):
    """
    Debug endpoint: run Phase 0, Phase 1, Phase 2 and return raw JSON.
    This does NOT generate questions or modify the template.
    """
    filename = os.path.basename(file.filename or "template.docx")
    saved_path = os.path.join(UPLOAD_FOLDER, filename)
    with open(saved_path, "wb") as f:
        f.write(await file.read())

    # Phase 0: extract raw text
    raw_text = extract_full_text_from_docx(saved_path)

    # Phase 1: header / main / footer
    phase1 = phase1_identify_layout(raw_text)
    if not phase1:
        return JSONResponse({"error": "Phase1 failed"}, status_code=500)

    # Phase 2: sections inside main_content
    main_content = phase1.get("main_content", "") or ""
    main_content = normalize_dashes(main_content)
    phase2 = phase2_identify_sections(main_content)


    if not phase2:
        return JSONResponse({"error": "Phase2 failed"}, status_code=500)

    return {
        "phase1": phase1,
        "phase2": phase2,
    }


@app.post("/generate-paper")
async def generate_paper(
    standard: str = Form(...),
    subject: str = Form(...),
    difficulty: Difficulty = Form(Difficulty.medium),
    chapter: str | None = Form(None),
    default_marks: int = Form(10),
    file: UploadFile = File(...),
    preserve_layout: bool = Form(True),
    requested_per_section: int = Form(0),
    mode: str = Form("auto"),
    user_guidance: str | None = Form(None),
):
    logger.info("🧠 Received generation request | %s | %s", standard, subject)

    # --- Save uploaded template ---
    filename = os.path.basename(file.filename or "template.docx")
    saved_path = os.path.join(UPLOAD_FOLDER, filename)
    with open(saved_path, "wb") as f:
        f.write(await file.read())

    # --- PHASE 0: Extract text ---
    raw_text = extract_full_text_from_docx(saved_path)

    # --- PHASE 1 ---
    phase1 = phase1_identify_layout(raw_text)
    if not phase1:
        return JSONResponse({"error": "Phase1 failed"}, status_code=500)

    # ----------- FIX: Normalize header, main_content, footer -----------
    def _force_to_text(v):
        if isinstance(v, dict):
            return "\n".join(f"{k}: {val}" for k, val in v.items())
        if v is None:
            return ""
        return str(v)

    phase1["header"] = _force_to_text(phase1.get("header", ""))
    phase1["main_content"] = _force_to_text(phase1.get("main_content", ""))
    phase1["footer"] = _force_to_text(phase1.get("footer", ""))

    # --- PHASE 2 ---
    main_content = normalize_dashes(phase1["main_content"])
    phase2 = phase2_identify_sections(main_content)

    if not phase2:
        return JSONResponse({"error": "Phase2 failed"}, status_code=500)

    sections_meta = phase2.get("sections", [])
    if not sections_meta:
        return JSONResponse({"error": "No sections found in Phase2"}, status_code=400)

    # --- Build generation plan ---
    merged_sections: list[dict] = []
    for s in sections_meta:
        qtype = (s.get("type") or "generic").strip()
        label = s.get("label") or "Auto Section"
        skeleton = s.get("skeleton") or ""

        if requested_per_section > 0:
            count = requested_per_section
        else:
            count = extract_count(skeleton, qtype, default_marks)

        merged_sections.append(
            {
                "section": label,
                "type": qtype,
                "count": int(count),
                "skeleton": skeleton,
            }
        )

    # --- PHASE 3: Generate questions ---
    generated_blocks: list[dict] = []

    for block in merged_sections:
        qtype = block["type"]
        count = block["count"]
        
        # [FIX START] Handle Dict vs String Skeleton
        raw_skeleton = block["skeleton"]
        if isinstance(raw_skeleton, dict):
            skeleton_text = raw_skeleton.get("text", "") or ""
        else:
            skeleton_text = str(raw_skeleton or "")
        # [FIX END]

        logger.info(
            "⚙️ Generating | section=%s | type=%s | count=%s",
            block["section"], qtype, count
        )

        try:
            questions = generate_questions(
                std=standard,
                subject=subject,
                qtype=qtype,
                count=count,
                difficulty=difficulty.value,
                chapter=chapter,
                template_type=qtype,
                context_text=skeleton_text,  # <--- PASS THE STRING 'skeleton_text'
                user_guidance=user_guidance
            )

            # --- SAFETY CHECK: Detect Raw JSON Leakage ---
            # Sometimes LLM returns raw JSON strings even in the final list.
            # We catch this to prevent "section_type": "mcq" appearing in the DOCX.
            cleaned_questions = []
            for q in questions:
                # If a question string contains JSON-like syntax unrelated to code
                if isinstance(q, str) and "{" in q and "}" in q and '"section_type"' in q:
                    logger.warning("⚠️ Detected raw JSON leak in question output. Replacing with placeholder.")
                    cleaned_questions.append(f"Generated question for {subject} (Error: Raw JSON detected)")
                else:
                    cleaned_questions.append(q)
            questions = cleaned_questions
            # ---------------------------------------------

        except Exception:
            logger.exception("❌ Generation failed for section %s", block["section"])
            questions = [f"Placeholder question {i+1}" for i in range(count)]

        generated_blocks.append(
            {
                "section": block["section"],
                "type": qtype,
                "questions": questions,
            }
        )

    # --- Build Final DOCX ---
    # NOTE: This part builds a NEW doc from scratch (Auto Mode).
    # If using "preserve_layout=True" logic (Template Mode), 
    # you normally call build_paper() here instead. 
    # Assuming this endpoint is for the Auto-Builder logic as per your snippet:
    
    doc = Document()

    # Header
    header_text = phase1["header"]
    for line in header_text.splitlines():
        if line.strip():
            p = doc.add_paragraph(line)
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph("")

    # Sections + Questions
    for block in generated_blocks:
        section_title = block["section"]
        qtype = block["type"]
        questions = block["questions"]

        if section_title:
            doc.add_paragraph(section_title)
            doc.add_paragraph("")

        qnum = 1

        if qtype == "mcq":
            for q in questions:
                lines = [l for l in q.splitlines() if l.strip()]
                if not lines:
                    continue
                stem = lines[0]
                opts = lines[1:]
                doc.add_paragraph(f"{qnum}. {stem}")

                labels = ["(a)", "(b)", "(c)", "(d)"]
                while len(opts) < 4:
                    opts.append("Option")

                for i in range(4):
                    doc.add_paragraph(f"{labels[i]} {opts[i]}")

                qnum += 1
                doc.add_paragraph("")

        elif qtype in ["true_false", "fill_blanks"]:
            for q in questions:
                doc.add_paragraph(f"{qnum}. {q}")
                qnum += 1

        elif qtype == "short":
            for q in questions:
                doc.add_paragraph(f"Q-{qnum}. {q}")
                qnum += 1

        elif qtype == "long_pair":
            for q in questions:
                lines = [l for l in q.splitlines() if l.strip()]
                if len(lines) >= 3:
                    a_line = lines[0]
                    b_line = lines[-1]
                else:
                    a_line = q
                    b_line = "Write a short note on the above concept."

                a_clean = re.sub(r"^\s*\(A\)\.?\s*", "", a_line, flags=re.IGNORECASE).strip()
                b_clean = re.sub(r"^\s*\(B\)\.?\s*", "", b_line, flags=re.IGNORECASE).strip()

                doc.add_paragraph(f"Q-{qnum} (A). {a_clean}")
                doc.add_paragraph("OR")
                doc.add_paragraph(f"Q-{qnum} (B). {b_clean}")

                qnum += 1
            doc.add_paragraph("")

        else:  # generic
            for q in questions:
                doc.add_paragraph(f"Q-{qnum}. {q}")
                qnum += 1
            doc.add_paragraph("")

    # Footer
    footer_text = phase1["footer"]
    if footer_text.strip():
        doc.add_paragraph("")
        for line in footer_text.splitlines():
            if line.strip():
                p = doc.add_paragraph(line)
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # Output
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    safe_subject = subject.replace(" ", "_")
    safe_standard = standard.replace(" ", "_")
    out_name = f"{safe_subject}_{safe_standard}_paper_{timestamp}.docx"
    out_path = os.path.join(OUTPUT_FOLDER, out_name)

    doc.save(out_path)

    logger.info("✅ Paper generated: %s", out_path)
    return FileResponse(out_path, filename=out_name)

async def preview_paper(
    standard: str = Form(...),
    subject: str = Form(...),
    difficulty: Difficulty = Form(Difficulty.medium),
    chapter: str | None = Form(None),
    default_marks: int = Form(10),
    file: UploadFile = File(...),
    requested_per_section: int = Form(0),
    user_guidance: str | None = Form(None),
):
    # 1. Save Template
    filename = f"preview_{os.path.basename(file.filename)}"
    saved_path = os.path.join(UPLOAD_FOLDER, filename)
    with open(saved_path, "wb") as f:
        f.write(await file.read())

    # 2. Extract & Analyze
    raw_text = extract_full_text_from_docx(saved_path)
    phase1 = phase1_identify_layout(raw_text)
    if not phase1: return JSONResponse({"error": "Phase 1 Failed"}, 500)

    # Capture Headers/Footers
    header_text = str(phase1.get("header", ""))
    footer_text = str(phase1.get("footer", ""))

    main_content = normalize_dashes(str(phase1.get("main_content", "")))
    
    # --- PHASE 2 WITH VALIDATION CHECK ---
    phase2 = phase2_identify_sections(main_content)
    
    if not phase2: 
        return JSONResponse({"error": "Phase 2 Failed"}, 500)

    # [NEW] Check for validation error
    if "error" in phase2:
        return JSONResponse(
            {"message": phase2["error"], "error_type": "InvalidDocument"}, 
            status_code=400
        )
    
    # 3. Build Plan (Proceed normally if valid)
    sections_meta = phase2.get("sections", [])
    merged_sections = []

    # ... (Rest of your existing logic for Step 3, 4, 5 remains exactly the same) ...
    for s in sections_meta:
        # Your existing loop logic...
        qtype = (s.get("type") or "generic").strip()
        label = s.get("label") or "Auto Section"
        
        # [FIX] Handle Skeleton Dictionary vs String
        raw_skeleton = s.get("skeleton")
        if isinstance(raw_skeleton, dict):
            skeleton_data = raw_skeleton
            skeleton_text = raw_skeleton.get("text", "") or ""
        else:
            skeleton_text = str(raw_skeleton or "")
            skeleton_data = {"text": skeleton_text}

        if requested_per_section > 0:
            count = requested_per_section
        else:
            count = extract_count(skeleton_text, qtype, default_marks)

        merged_sections.append({
            "section": label,
            "type": qtype,
            "count": int(count),
            "skeleton": skeleton_data, # Keep dict for storage
            "context_text": skeleton_text # Keep text for AI
        })

    # 4. Generate Questions
    generated_blocks = []
    
    for block in merged_sections:
        try:
            questions = generate_questions(
                std=standard,
                subject=subject,
                qtype=block["type"],
                count=block["count"],
                difficulty=difficulty.value,
                chapter=chapter,
                context_text=block["context_text"],# [FIX] Pass ONLY the string
                user_guidance=user_guidance
            )
        except Exception as e:
            logger.error(f"Gen failed for {block['section']}: {e}")
            questions = [f"Error generating question {i+1}" for i in range(block['count'])]

        generated_blocks.append({
            "section": block["section"],
            "type": block["type"],
            "questions": questions,
            "skeleton": block["skeleton"] # Return the Dict to frontend
        })

    # 5. Return JSON
    return {
        "message": "Preview generated. Please edit and submit to /render-paper.",
        "template_filename": filename,
        "header_text": header_text, # Pass header/footer so render step can use them
        "footer_text": footer_text,
        "generated_blocks": generated_blocks
    }
@app.post("/render-paper")
async def render_paper(payload: RenderRequest):
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_name = f"Final_Paper_{timestamp}.docx"
    out_path = os.path.join(OUTPUT_FOLDER, out_name)

    try:
        # Use the shared builder so output looks exactly like generate_paper
        assemble_docx(
            header_text=payload.header_text,
            footer_text=payload.footer_text,
            blocks=payload.generated_blocks,
            output_path=out_path
        )
    except Exception as e:
        logger.exception("Rendering failed")
        return JSONResponse({"error": str(e)}, status_code=500)

    return FileResponse(out_path, filename=out_name)

@app.post("/refine-question")
async def refine_question(payload: RefineRequest):
    """
    EDIT LOGIC:
    1. Receives the current full JSON paper.
    2. Takes user instruction to modify ONE specific question.
    3. Returns the UPDATED full JSON paper.
    
    You can call this endpoint MULTIPLE TIMES. 
    Just pass the 'updated_generated_blocks' from the previous response 
    into the next request.
    """
    try:
        # 1. Locate the specific question
        target_block = payload.generated_blocks[payload.section_index]
        current_question_text = target_block["questions"][payload.question_index]
        
        logger.info(f"Refining Section {payload.section_index}, Q {payload.question_index}")

        # 2. Call LLM to rewrite ONLY this question
        new_text = refine_single_question(
            current_question=current_question_text,
            user_instruction=payload.user_prompt,
            subject=payload.subject
        )

        # 3. Update the JSON structure in memory
        payload.generated_blocks[payload.section_index]["questions"][payload.question_index] = new_text

        # 4. Return the FULL updated JSON
        return {
            "message": "Question refined. Use 'updated_generated_blocks' for the next edit or freeze.",
            "original_question": current_question_text,
            "new_question": new_text,
            "updated_generated_blocks": payload.generated_blocks # <--- PASS THIS TO NEXT REQUEST
        }

    except IndexError:
        return JSONResponse({"error": "Invalid Section or Question Index"}, status_code=400)
    except Exception as e:
        logger.error(f"Refinement Error: {e}")
        return JSONResponse({"error": str(e)}, status_code=500)



