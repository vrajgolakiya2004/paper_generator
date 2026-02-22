def get_learning_prompt(subject: str = None, chapter: str = None):
    """
    Returns the global learning context + subject-specific short learnings +
    universal few-shot examples. This context teaches the model how to
    fill any unseen question-paper format correctly.

    NOTE:
    - This file stays STATIC in terms of patterns and examples.
    - Dynamic JSON templates are built at runtime in groq_generate.py.
    - Here we only teach patterns, general subject hints, and inject
      the current subject + chapter context.
    """

    base_learnings = """
SHORT LEARNINGS – AI Question Paper Generator Context

1. Section Identification and Classification:
   Detect and classify sections like MCQ, Short Answer, Long Answer, and True/False
   using keywords such as "Section – A", "Part I", "Answer any TWO", "Multiple Choice",
   and marks formats like (5×2=10 Marks) or (10 Marks each).

2. Marks-Based Inference:
   Interpret expressions like (5×1=5) or (2×10=20 Marks) to infer both
   number of questions and difficulty level automatically.

3. Placeholder Recognition:
   Identify underscores, (T/F), and (a) ____ placeholders as question anchors
   for insertion, ensuring layout consistency.

4. Layout Preservation:
   Always modify the document in-place using python-docx to retain
   headers, logos, spacing, and numbering without altering design.

5. Question Formatting Rules:
   - MCQ: Four options labeled (A)-(D), one per line.
   - Long Pair: Two sub-questions (A) and (B) separated by 'OR'.
   - True/False: Append '(T/F)' at the end of each statement.
   - Fill Blanks: Use standardized '_____' for blanks.
   - Short Answer: 1–2 line factual or conceptual prompts.

6. Fallback and LLM Integration:
   Use AI/LLM models for generating realistic questions and structure inference.
   Fall back to template-based generation if API unavailable.

7. Scalability:
   Support both single-section and multi-section templates,
   across any university or exam format.

8. Universal Adaptability:
   The generator must infer and fill *any unseen question-paper layout*
   by recognizing patterns of numbering, marks, and placeholders.

9. JSON-Based Structured Generation:
   The LLM may be given a JSON TEMPLATE and asked to fill only the empty
   values (like "stem", "options", "statement", "a", "b"). It must:
   - NOT add or remove keys.
   - NOT change ids or section_type.
   - Return ONLY valid JSON with the same schema.

10. Example Semantics:
   Any example questions shown below are ONLY to teach FORMAT.
   When generating real questions, always follow the runtime 'subject'
   and 'chapter/topic' provided, and ignore the example topics.
"""

    # Subject-specific short learnings (optional, only used if subject key matches)
    subjects = {
        "python": """
Python-Specific Short Learnings:
- Focus on syntax, functions, loops, modules, and OOP concepts.
- MCQs test understanding of code behavior and data structures.
- Short answers: explain purpose, logic, or differences.
- Long answers: describe concepts, advantages, and real-world applications.
""",
        "math": """
Mathematics-Specific Short Learnings:
- Use numeric and symbolic problem statements with clear conditions.
- MCQs involve formulas, identities, or quick calculations.
- Short answers: direct computation, definitions, or statements of properties.
- Long answers: derivations, proofs, or multi-step problem solving.
""",
        "science": """
Science-Specific Short Learnings:
- Cover definitions, processes, diagrams, and conceptual understanding.
- MCQs: factual, cause–effect, or concept identification type.
- Short answers: concise explanations of phenomena or terms.
- Long answers: stepwise descriptions of experiments, cycles, or mechanisms.
""",
        "dbms": """
DBMS Short Learnings:
- Focus on SQL, normalization, keys, constraints, and relational design.
- MCQs: identify correct SQL syntax or conceptual differences.
- Short answers: definitions, advantages, and use-cases.
- Long answers: compare models, show schema design, or normalize tables.
""",
        "it": """
Information Technology Short Learnings:
- Cover software, hardware, networking, internet, and cybersecurity basics.
- MCQs: identify components, protocols, or definitions.
- Short answers: explain terms or basic operations.
- Long answers: describe architectures, models, or workflows.
"""
    }

    # --- Few-shot learning examples (generic + multi-subject + JSON-based patterns) ---
    few_shot_examples = """
FEW-SHOT LEARNING EXAMPLES (Universal Patterns)

# These examples are ONLY for PATTERN and LAYOUT.
# When generating questions, you MUST use the runtime subject and chapter,
# not the topics used in these examples.

Example 1 – Long Answer Pair (Text Layout):

[Input]
Answer the Following Questions: (10 Marks each)
Q-1 (A).
     OR
Q-1 (B).
Q-2 (A).
     OR
Q-2 (B).

[Output]
Q-1 (A). Explain the greenhouse effect and its impact on global climate.
     OR
Q-1 (B). Discuss the major causes of global warming.
Q-2 (A). Explain the process of photosynthesis in plants.
     OR
Q-2 (B). Describe the structure and function of chloroplasts.

Pattern learned:
- Use Q-n (A) / Q-n (B) with an OR line between them.
- Both (A) and (B) are long, descriptive questions on related but not identical concepts.

---

Example 2 – Mixed Sections (Text Layout):

[Input]
Section – A: Objective Type Questions (5 × 1 = 5 Marks)
1. ___________________________________________
(a) ____ (b) ____ (c) ____ (d) ____
Section – B: Short Answer Questions
Section – C: Long Answer Questions
Section – D: True/False

[Output]
Section – A:
1. Which of the following numbers is a prime number?
(a) 15  (b) 21  (c) 29  (d) 35

2. The chemical symbol for water is:
(a) CO2 (b) H2O (c) O2 (d) H2

Section – D:
1. The sum of the interior angles of a triangle is 180 degrees. (T/F)
2. Sound can travel through solids, liquids, and gases. (T/F)

Pattern learned:
- MCQs: one stem + four options listed vertically.
- True/False: statement followed by '(T/F)'.

---

Example 3 – Part-wise Layout (Text):

[Input]
Part I: Multiple Choice (4 × 1 = 4 Marks)
Part II: Brief Answers (3 × 2 = 6 Marks)
Part III: Essay Type (2 × 5 = 10 Marks)

[Output]
Part I:
1. Which data structure uses LIFO (Last In First Out) principle?
(a) Queue (b) Stack (c) Array (d) Linked list

Part II:
1. Define an acute angle.
2. State Ohm's law.

Part III:
Q-1 (A). Discuss the advantages and disadvantages of using nuclear energy.
     OR
Q-1 (B). Explain the process of electricity generation in a thermal power plant.

Pattern learned:
- MCQ numbering: plain numbers with options under them.
- Brief answers: short, direct, 1–2 line questions.
- Essay type: long-pair OR pattern with Q-n (A)/(B).

---

Example 4 – JSON-Based MCQ Template:

[Input JSON Template]
{
  "section_type": "mcq",
  "count": 2,
  "questions": [
    { "id": 1, "stem": "", "options": ["", "", "", ""] },
    { "id": 2, "stem": "", "options": ["", "", "", ""] }
  ]
}

[Output Filled JSON]
{
  "section_type": "mcq",
  "count": 2,
  "questions": [
    {
      "id": 1,
      "stem": "Which of the following is a solution of the equation 2x + 3 = 7?",
      "options": ["x = 1", "x = 2", "x = 3", "x = 4"]
    },
    {
      "id": 2,
      "stem": "Which organ is primarily responsible for pumping blood in the human body?",
      "options": ["Lungs", "Brain", "Heart", "Kidneys"]
    }
  ]
}

Rules learned from this:
- Do not add or remove keys.
- Keep exactly four options for each MCQ.
- Only fill empty strings with meaningful, subject-relevant content.

---

Example 5 – JSON-Based Long Answer Pair Template:

[Input JSON Template]
{
  "section_type": "long_pair",
  "count": 1,
  "pairs": [
    { "id": 1, "a": "", "b": "" }
  ]
}

[Output Filled JSON]
{
  "section_type": "long_pair",
  "count": 1,
  "pairs": [
    {
      "id": 1,
      "a": "Explain the Pythagorean theorem and illustrate it with a numerical example.",
      "b": "Discuss the applications of the Pythagorean theorem in real-life situations."
    }
  ]
}

Rules:
- 'a' and 'b' are two alternate long-answer questions for the same logical pair.
- They must be conceptually related but not duplicates.
"""

    runtime_block_parts = []

    if subject:
        runtime_block_parts.append(
            f"""RUNTIME SUBJECT CONTEXT:
- This paper is for the subject: "{subject}".
- All questions must clearly belong to this subject and its typical syllabus.
"""
        )

    if chapter:
        runtime_block_parts.append(
            f"""RUNTIME CHAPTER/TOPIC CONTEXT:
- Focus questions on the chapter/topic: "{chapter}".
- Avoid concepts from unrelated chapters or units.
"""
        )

    runtime_context = "\n".join(runtime_block_parts).strip()

    # --- Fuzzy subject mapping (so "Maths 11", "Mathematics", etc. still work) ---
    raw = (subject or "").strip().lower()

    if not raw:
        subject_context = ""
    else:
        if "python" in raw:
            subject_context = subjects.get("python", "")
        elif "math" in raw or "mathematics" in raw or "applied math" in raw:
            subject_context = subjects.get("math", "")
        elif "dbms" in raw or "database" in raw:
            subject_context = subjects.get("dbms", "")
        elif "it" in raw or "information technology" in raw:
            subject_context = subjects.get("it", "")
        elif any(k in raw for k in ["physics", "chemistry", "biology", "science"]):
            subject_context = subjects.get("science", "")
        else:
            subject_context = "" 

    parts_to_join = [base_learnings]
    if runtime_context:
        parts_to_join.append(runtime_context)
    if subject_context:
        parts_to_join.append(subject_context)
    parts_to_join.append(few_shot_examples)

    return "\n\n".join(parts_to_join).strip()