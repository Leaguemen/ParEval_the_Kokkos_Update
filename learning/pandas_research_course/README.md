# Pandas for your research data

Start with **pandas_research_crash_course.pdf**. It contains 13 lessons with theory, exercises, executed solutions, actual outputs, and two figures, plus optional seaborn and SciPy exercises.

- `practice.ipynb`: setup and ingestion supplied; complete the remaining exercises in order.
- `solutions.ipynb`: worked solutions with captured outputs and figures.
- `exports/`: figures, source hashes, analysis tables, and methods/package versions.
- `course.md`: editable PDF source.
- `build_course.py`: executes the core solutions and regenerates Markdown and notebooks.

Input: `results_after_running/as_json/*.json`, resolved relative to the repository root. Raw inputs are unchanged. All 13 files are audited; the main teaching analysis explicitly uses the 11 `real` files, keeping `real2` files out of that analysis without claiming that either version is authoritative.

To regenerate from the repository root:

```bash
MPLCONFIGDIR=/tmp/pareval-course-mpl venv/bin/python learning/pandas_research_course/build_course.py
cd learning/pandas_research_course
pandoc course.md -o pandas_research_crash_course.pdf --pdf-engine=pdflatex --highlight-style=tango
```

Core examples were executed sequentially with Python 3.12.3, pandas 3.0.5, NumPy 2.5.1, and Matplotlib 3.11.1. Optional seaborn/SciPy examples were not executed. PDF generation additionally needs Pandoc and LaTeX with fvextra and fancyhdr. Notebook launch instructions are in the PDF.
