"""
HOLISTIC PYTHON DATASHEET FOR MACHINE LEARNING
===============================================
A comprehensive, executable reference covering the full picture:
history, philosophy, execution model, language features, limitations,
error taxonomy, versions, libraries, installation, environments,
jargon, and documentation-level insights that tutorials often skip.

Run: python holistic_python_datasheet.py
"""

# =============================================================================
# SECTION 1: ORIGIN STORY — WHO, WHY, AND THE NAME
# =============================================================================

"""
WHO:
    Guido van Rossum, a Dutch computer scientist, created Python.
    He was working at CWI (Centrum Wiskunde & Informatica) in the
    Netherlands in December 1989 when he started it as a "Christmas
    project" to stay busy during the holidays.

WHY:
    Two forces converged:

    1. Frustration with ABC (a teaching language he had helped build).
       ABC was elegant but NOT EXTENSIBLE — its biggest flaw. It had
       an idiosyncratic syntax (ALL UPPERCASE KEYWORDS) and could not
       be easily extended to solve real problems.

    2. A practical need in the Amoeba distributed operating system group.
       They needed a better way to do system administration than writing
       C programs or Bourne shell scripts. Amoeba had its own system-call
       interface that was not easily accessible from the shell. Van Rossum
       realized a scripting language with ABC-like syntax but with access
       to Amoeba system calls would fill the gap.

    DESIGN PRINCIPLES (stated by Guido himself):
        - Easy to read (indentation instead of braces)
        - Extensible (users can create reusable modules)
        - A short, unique, and slightly mysterious name
        - Exception handling as a first-class feature
        - Generally extensible, not tied to one OS

    THE NAME:
        "Python" does NOT come from the snake. Van Rossum was a fan of
        Monty Python's Flying Circus, the British comedy troupe. He wanted
        a name that was short, unique, and slightly mysterious. The package
        repository later became known as "the Cheese Shop" — a reference
        to the famous Monty Python "Cheese Shop" sketch.

    LEADERSHIP:
        Van Rossum served as "Benevolent Dictator For Life" (BDFL) until
        July 12, 2018, when he stepped down, exhausted by the rigors of
        supervising the language's explosive growth. Python is now governed
        by a Steering Council elected by the community.

KEY INSIGHT (few know this from tutorials):
    Python was designed "from the ground up to be a tool for pro
    programmers," NOT as a teaching language. Guido deliberately dropped
    features he liked from ABC if their implementation was "hairy" (e.g.,
    type inferencing) — a pragmatic engineering choice that shaped the
    language's character.
"""

# =============================================================================
# SECTION 2: WHAT PYTHON IS — FEATURES AND LIMITATIONS
# =============================================================================

"""
FEATURES (the "why people love it" list):

    - INTERPRETED & INTERACTIVE:
      Code runs line by line; you can type Python at a prompt and see
      results immediately. Great for exploration and debugging.

    - DYNAMICALLY TYPED:
      You don't declare types. A variable can hold an integer, then a
      string. This speeds up prototyping but shifts type errors to runtime.

    - OBJECT-ORIENTED + MULTI-PARADIGM:
      Supports OOP, procedural, and functional styles. Functions are
      first-class objects; you can pass them around, return them, and
      use lambdas.

    - HIGH-LEVEL DATA TYPES:
      Built-in list, dict, set, tuple, and str. No manual memory management.

    - AUTOMATIC MEMORY MANAGEMENT:
      Reference counting + a cycle-detecting garbage collector. You rarely
      call free() or malloc().

    - EXCEPTIONS:
      Errors are handled via try/except. Unlike C, you cannot silently
      ignore an exception — it propagates.

    - EXTENSIBLE IN C/C++:
      Performance-critical code can be written in C and exposed as Python
      modules (NumPy is the classic example).

    - LARGE STANDARD LIBRARY:
      "Batteries included" — os, sys, json, re, datetime, collections,
      itertools, urllib, sqlite3, and hundreds more.

    - PORTABLE:
      Runs on Linux, macOS, Windows, and many Unix variants.

    - INDENTATION-BASED SYNTAX:
      No begin/end braces. Indentation IS the block structure. This
      forces a consistent visual style and reduces style wars.

LIMITATIONS (the "why sometimes it hurts" list):

    - SLOW COMPARED TO COMPILED LANGUAGES:
      Python is interpreted (bytecode + VM), not compiled to native
      machine code. Raw loops can be 10–100x slower than C. NumPy and
      Cython mitigate this by moving work into compiled code.

    - GLOBAL INTERPRETER LOCK (GIL):
      In CPython (the reference implementation), only ONE THREAD can
      execute Python bytecode at a time. This means CPU-bound multi-
      threading does NOT give true parallelism. The GIL is released
      during I/O, so I/O-bound threading works well. Multiprocessing
      is the workaround for CPU-bound parallelism.

    - DYNAMIC TYPING CAN HIDE BUGS:
      Type errors that a compiler would catch at build time only
      surface at runtime. Type hints + static checkers (mypy, pyright)
      help but are optional.

    - MEMORY OVERHEAD:
      Python objects carry a lot of metadata. A list of integers uses
      far more memory than a C array. NumPy arrays are the solution
      for numerical data.

    - MOBILE DEVELOPMENT:
      Python is not a first-class language for iOS or Android.

    - PACKAGING FRAGMENTATION:
      pip, conda, poetry, pipenv, uv — multiple tools coexist with
      overlapping responsibilities. This can confuse beginners.

THE DEEP TRADE-OFF:
    Python prioritizes DEVELOPER TIME over MACHINE TIME. You write
    less code, debug faster, and iterate quickly. The cost is CPU
    cycles and memory. For ML, this trade-off is usually worth it
    because the heavy numerical work is delegated to C/Fortran/CUDA
    libraries underneath.

FLOATING-POINT GOTCHA (documented but rarely explained in tutorials):
    >>> 1.2 - 1.0
    0.19999999999999996
    This is NOT a Python bug. CPython's float uses C's double (typically
    53 bits of precision). Many decimal fractions cannot be represented
    exactly in binary. The same issue exists in C, Java, and JavaScript.
    Use decimal.Decimal or math.isclose() for comparisons.
"""

# =============================================================================
# SECTION 3: WHAT HAPPENS WHEN YOU RUN PYTHON CODE — THE EXECUTION MODEL
# =============================================================================

"""
THE PIPELINE (CPython reference implementation):

    Source Code (.py)
        │
        ▼
    LEXER  →  Tokens
        │
        ▼
    PARSER  →  Abstract Syntax Tree (AST)
        │
        ▼
    BYTECODE GENERATOR  →  Bytecode (a low-level instruction set
        │                   for a stack-based virtual machine)
        ▼
    VIRTUAL MACHINE (VM)  →  Executes bytecode
        │                   (the file ceval.c in CPython maps
        ▼                   bytecode instructions to C functions)
    Results / Side Effects

KEY POINTS:

    1. Python compiles to BYTECODE, not to native machine code.
       Bytecode is an internal representation. It is NOT the same
       as CPU machine code.

    2. Bytecode is CACHED in __pycache__/ as .pyc files.
       The first run compiles source → bytecode. Subsequent runs
       reuse the .pyc if the source has not changed. This is why
       the second import of a module feels faster.

    3. The VM is a STACK MACHINE.
       Instructions like BINARY_ADD pop two values from an evaluation
       stack, add them, and push the result.

    4. "INTERPRETED" IS A SIMPLIFICATION.
       Python does compile to bytecode. The term "interpreted" means
       there is no separate ahead-of-time compilation to native machine
       code. The VM interprets bytecode at runtime.

    5. OTHER IMPLEMENTATIONS:
       CPython is the reference and most common implementation, written
       in C. Alternatives include:
         - PyPy: JIT-compiled Python, often much faster for pure Python.
         - Jython: Python for the JVM.
         - IronPython: Python for .NET.
         - MicroPython / CircuitPython: for microcontrollers.
       The LANGUAGE is defined by the Python Language Reference; the
       implementation is a separate thing.

WHAT FEW PEOPLE REALIZE:
    When you run `python script.py`, the interpreter does NOT
    immediately execute your code line by line in the naive sense.
    It first parses and compiles the ENTIRE file to bytecode, then
    executes that bytecode instruction by instruction. You can
    inspect bytecode with the `dis` module:

        import dis
        dis.dis(lambda x: x + 1)
"""

# =============================================================================
# SECTION 4: VERSIONS — THE 2 VS 3 SCHISM AND MODERN ERA
# =============================================================================

"""
TIMELINE:

    1991 — Python 0.9.1 published to alt.sources (first public release).
    1994 — Python 1.0. Adds lambda, map, filter, reduce.
    2000 — Python 2.0. Adds list comprehensions, cycle-detecting GC,
           Unicode support.
    2008 — Python 3.0 released (December 3). BACKWARDS-INCOMPATIBLE.
           Major changes:
             - print becomes a function, not a statement.
             - All strings are Unicode by default.
             - Integer division `/` returns float; `//` is floor division.
             - Many redundant ways of doing things were removed.
    2010 — Python 2.7 released (final major 2.x release).
    2020 — Python 2 reaches end-of-life (January 1). No more security
           patches. The 2to3 tool automated much of the migration.
    2024 — Python 3.13 released (October).
    2026 — Python 3.14.x is the latest stable line (as of this snapshot).

MODERN VERSION POLICY:
    Python uses a "PEP 8"-style release cadence: a new minor version
    roughly every 12 months. Each minor release receives bug fixes for
    about 18 months and security fixes for 5 years.

WHY THE 2→3 SPLIT MATTERS (documentation-level insight):
    Python 3 was not just an incremental upgrade. It was a deliberate
    cleanup. Guido and the community decided to break backwards
    compatibility to remove redundancy and fix deep design flaws
    (especially Unicode handling). This caused a decade of community
    division. Libraries had to maintain dual compatibility. The
    `six` library and `__future__` imports were created to smooth the
    transition. Today, Python 2 is dead, but legacy codebases still
    exist in enterprises.

PRACTICAL TAKEAWAY:
    Learn Python 3. Never write new Python 2 code. If you see
    `print "hello"` (without parentheses) in a tutorial, it is
    ancient.
"""

# =============================================================================
# SECTION 5: ERROR TAXONOMY — SYNTAX ERRORS VS EXCEPTIONS
# =============================================================================

"""
Python distinguishes between two fundamental kinds of errors:

    1. SYNTAX ERRORS (compile-time, before any code runs):
       The parser cannot understand your code. The program does not
       start executing at all.

         Example: `if x > 5` (missing colon)
         Output: SyntaxError: expected ':'

    2. EXCEPTIONS (runtime errors):
       The code is syntactically valid, but something goes wrong during
       execution. Exceptions propagate up the call stack until caught by
       a try/except block.

       All exceptions derive from BaseException. The recommended base
       class for user-defined exceptions is Exception (NOT BaseException,
       which is reserved for system-exiting exceptions like KeyboardInterrupt
       and SystemExit).

HIERARCHY (simplified):

    BaseException
     ├── SystemExit
     ├── KeyboardInterrupt
     ├── GeneratorExit
     └── Exception
          ├── ArithmeticError
          │    ├── ZeroDivisionError
          │    ├── OverflowError
          │    └── FloatingPointError
          ├── LookupError
          │    ├── IndexError
          │    └── KeyError
          ├── ValueError
          ├── TypeError
          ├── AttributeError
          ├── NameError
          ├── OSError (formerly IOError)
          ├── ImportError
          │    └── ModuleNotFoundError
          ├── RuntimeError
          │    └── RecursionError
          └── StopIteration

COMMON ERRORS IN ML WORKFLOWS — REASONS AND FIXES:

    TypeError:
        Mixing incompatible types (e.g., str + int).
        Fix: explicit conversion (int(), float(), str()).

    ValueError:
        Right type, wrong value (e.g., float("N/A")).
        Fix: pd.to_numeric(..., errors='coerce') for data columns.

    KeyError:
        Missing dict key or DataFrame column.
        Fix: check .columns / .keys(); use .get() for safe access.

    IndexError:
        Sequence index out of range.
        Fix: check len() before indexing.

    ModuleNotFoundError:
        Library not installed.
        Fix: pip install <package>.

    AttributeError:
        Object lacks the attribute/method.
        Fix: check the object's type and available methods (dir()).

    RuntimeError (often NaN loss in deep learning):
        Causes: unnormalized inputs, learning rate too high,
        unstable activations.
        Fix: standardize features, reduce LR, gradient clipping.

    Data Leakage (not an exception, but a silent correctness bug):
        Fitting a scaler on the full dataset before train/test split.
        Fix: fit ONLY on training data, transform test separately.
        Use sklearn.pipeline.Pipeline to enforce this.

EXCEPTION CHAINING (few know this):
    When a new exception is raised while handling another, Python
    automatically sets __context__. You can use `raise new_exc from
    original_exc` to set an explicit __cause__. This produces a
    clearer traceback that shows the root cause.
"""

# =============================================================================
# SECTION 6: LIBRARIES — THE ECOSYSTEM MAP
# =============================================================================

"""
Python's power comes from its ecosystem. Below is a category map.
"Standard library" = ships with Python. "Third-party" = pip install.

CORE / STANDARD LIBRARY:
    os, sys, json, re, datetime, collections, itertools, functools,
    math, random, statistics, pathlib, typing, dataclasses, enum,
    sqlite3, urllib, http, socket, subprocess, threading, multiprocessing.

NUMERICAL & SCIENTIFIC COMPUTING:
    NumPy       — N-dimensional arrays, vectorized math (the foundation).
    SciPy       — Optimization, statistics, signal processing, sparse matrices.
    SymPy       — Symbolic mathematics (algebra, calculus).
    Numba       — JIT compilation of Python numerical functions.

DATA MANIPULATION & ANALYTICS:
    pandas      — DataFrames, cleaning, joins, time series.
    Polars      — Fast, parallel DataFrame library (Rust-backed).
    DuckDB      — In-process SQL over files and DataFrames.
    PyArrow     — Columnar memory format and Parquet workflows.
    Dask        — Parallel computing for larger-than-memory datasets.

VISUALIZATION:
    Matplotlib  — The foundational plotting library; highly customizable.
    Seaborn     — Statistical graphics with concise syntax.
    Plotly      — Interactive charts and dashboards.
    Altair      — Declarative statistical visualization.

CLASSICAL MACHINE LEARNING:
    scikit-learn — Pipelines, preprocessing, model selection, evaluation.
    XGBoost      — Gradient-boosted trees (tabular data champion).
    LightGBM     — Efficient boosting for tabular data.
    CatBoost     — Boosting with native categorical feature support.
    statsmodels  — Statistical inference, econometrics, time series.

DEEP LEARNING:
    PyTorch         — Research-first, dynamic computation graphs.
    TensorFlow      — Production and deployment ecosystem.
    Keras           — High-level neural network API (runs on TF/JAX).
    JAX             — NumPy-like API with automatic differentiation and XLA.
    Hugging Face Transformers — Pretrained transformer models.

NLP / GENERATIVE AI:
    spaCy, NLTK, Transformers, sentence-transformers, LangChain.

WEB DEVELOPMENT:
    Django      — Full-stack, batteries-included.
    Flask       — Lightweight and flexible.
    FastAPI     — Async, type-hint-driven, automatic OpenAPI docs.

AUTOMATION & SCRAPING:
    Requests, BeautifulSoup, Scrapy, Selenium, Playwright.

TESTING & QUALITY:
    pytest, unittest, mypy (static type checking), Ruff (fast linter).

NOTEBOOKS & INTERACTIVE:
    Jupyter, IPython, Marimo (reactive notebooks).

TOOLING (2026-era):
    uv (fast package/project manager), Poetry, pip-tools.

WHAT FEW TUTORIALS TELL YOU:
    NumPy is not just "fast lists." Its power is VECTORIZATION:
    operating on entire arrays without Python-level loops, pushing
    the loop into compiled C code. If you write a Python `for` loop
    over a NumPy array, you are probably doing it wrong (and paying
    a performance penalty).

    scikit-learn is built on NumPy/SciPy. Understanding arrays is a
    prerequisite for using sklearn effectively. pandas is built on
    NumPy too.
"""

# =============================================================================
# SECTION 7: INSTALLATION, PACKAGES, AND ENVIRONMENTS
# =============================================================================

"""
INSTALLING PYTHON ITSELF:

    Official source: python.org
    Use the official installer for your OS. On Windows, the Microsoft
    Store listing is also maintained by the Python Software Foundation.
    On Linux, use your package manager or pyenv for version management.
    Avoid random third-party "Python download" sites.

PIP — THE PACKAGE INSTALLER:

    pip install <package>          # install
    pip install <package>==1.2.3   # specific version
    pip uninstall <package>
    pip list                       # show installed packages
    pip freeze > requirements.txt  # export exact versions
    pip install -r requirements.txt

    Packages come from PyPI (the Python Package Index), historically
    nicknamed "the Cheese Shop."

VIRTUAL ENVIRONMENTS — WHY THEY ARE NON-NEGOTIABLE:

    Without a virtual environment, every project shares one global
    package space. Project A needs pandas 1.3.5; Project B needs
    pandas 2.0.0. Installing one breaks the other. This is the root
    of "it works on my machine."

    A virtual environment is an ISOLATED directory containing:
        - a copy of the Python interpreter (or a symlink)
        - the standard library
        - its own pip
        - its own site-packages (where third-party libraries go)

    VENV (built-in since Python 3.3):
        python -m venv .venv
        source .venv/bin/activate        # Linux/macOS
        .venv\\Scripts\\activate           # Windows CMD
        .venv\\Scripts\\Activate.ps1       # Windows PowerShell
        deactivate                        # leave the environment

    CONDA (Anaconda/Miniconda):
        A cross-language package and environment manager. It can install
        not just Python packages but also compilers, CUDA libraries, and
        system-level dependencies. Popular in data science and ML because
        scientific packages often have complex binary dependencies.
        conda create -n myenv python=3.11
        conda activate myenv
        conda install numpy pandas

    VIRTUALENV (third-party, older but still used):
        Preceded venv, supports older Python versions, faster creation,
        more options.

    PIPENV / POETRY / UV:
        Higher-level tools that combine environment management and
        dependency resolution. uv (Rust-based) is rapidly gaining
        adoption for speed.

WHEN TO USE WHAT (few know this clearly):
    - Pure Python project, simple dependencies → venv + pip.
    - Scientific/ML stack with binary dependencies (CUDA, MKL, etc.)
      → conda is often smoother.
    - You need reproducible, locked dependencies for a team → Poetry
      or uv with a lockfile.
    - You want maximum speed and modern UX → uv.

THE CARDINAL RULE:
    NEVER pip install into the system Python on Linux/macOS. You can
    break OS tools that depend on the system Python. Always use a
    virtual environment.
"""

# =============================================================================
# SECTION 8: WHAT YOU CAN DO WITH PYTHON
# =============================================================================

"""
Python is a GENERAL-PURPOSE language. The same language is used for:

    - MACHINE LEARNING & AI:
      Data preprocessing, model training, evaluation, deployment.
      Libraries: scikit-learn, PyTorch, TensorFlow, XGBoost.

    - DATA ANALYSIS & STATISTICS:
      Cleaning, exploring, visualizing, and modeling data.
      Libraries: pandas, NumPy, SciPy, statsmodels, Matplotlib.

    - WEB DEVELOPMENT:
      Backend APIs and full-stack sites.
      Frameworks: Django, Flask, FastAPI.

    - AUTOMATION & SCRIPTING:
      Renaming files, scraping websites, sending emails, scheduling jobs.
      Libraries: os, pathlib, requests, BeautifulSoup, Selenium.

    - SCIENTIFIC COMPUTING:
      Simulations, numerical methods, bioinformatics, astronomy.

    - DEVOPS & CLOUD:
      Infrastructure scripts, AWS Lambda functions, configuration management.

    - DESKTOP GUIs:
      Tkinter (built-in), PyQt, Kivy.

    - GAME DEVELOPMENT (limited but possible):
      Pygame.

    - EDUCATION:
      One of the most recommended first languages due to readability.

    - EMBEDDED / MICROCONTROLLERS:
      MicroPython, CircuitPython.

WHAT PYTHON IS NOT GREAT AT:
    - Mobile app development (Swift/Kotlin dominate).
    - Ultra-low-latency systems (C/C++/Rust).
    - AAA game engines.
    - Browser front-end (JavaScript/TypeScript dominate).
"""

# =============================================================================
# SECTION 9: JARGON, SLANG, AND ABBREVIATIONS — THE INSIDER GLOSSARY
# =============================================================================

"""
TERMS EVERY PYTHONISTA HEARS:

    Pythonic
        Code that follows the idioms and philosophy of Python. Readable,
        simple, explicit. The opposite of "writing C in Python."

    The Zen of Python (PEP 20)
        A collection of 19 aphorisms that capture Python's design
        philosophy. "Beautiful is better than ugly." "Explicit is
        better than implicit." "Simple is better than complex."
        "Readability counts." Accessible via `import this`.

    PEP (Python Enhancement Proposal)
        A design document describing a new feature, process, or
        standard. PEP 8 is the style guide. PEP 484 introduced type
        hints. PEP 572 introduced the walrus operator (:=).

    BDFL (Benevolent Dictator For Life)
        Guido van Rossum's former title. He had final say on language
        decisions until stepping down in 2018. Python is now governed
        by a Steering Council.

    PyPI (Python Package Index)
        The official repository of third-party packages.
        Nickname: "the Cheese Shop" (Monty Python reference).

    pip
        "Pip Installs Packages" (a recursive acronym). The standard
        package installer.

    venv / virtualenv / conda
        Tools for creating isolated Python environments.

    REPL (Read-Eval-Print Loop)
        The interactive Python prompt. You type an expression, it is
        evaluated, the result is printed, and the loop repeats.

    CPython
        The reference implementation of Python, written in C.

    Bytecode / .pyc
        The intermediate representation Python compiles to, cached in
        __pycache__/.

    GIL (Global Interpreter Lock)
        A mutex in CPython that allows only one thread to execute
        Python bytecode at a time. Limits CPU-bound multithreading.

    Duck Typing
        "If it walks like a duck and quacks like a duck, it's a duck."
        Python cares about whether an object has the required methods/
        attributes, NOT its declared type or inheritance. This is why
        you can pass any object with a .read() method to code expecting
        a "file-like" object.

    EAFP vs LBYL
        EAFP: "Easier to Ask Forgiveness than Permission." Try the
        operation and catch the exception. (Pythonic style.)
        LBYL: "Look Before You Leap." Check conditions first.
        Python culture generally prefers EAFP.

    Mutable default argument gotcha
        def f(x, cache={}): ...  # The SAME dict is reused across calls!
        This is a classic bug. Use None as the default and create the
        mutable object inside the function.

    Walrus operator (:=)
        Assignment expression introduced in Python 3.8. Assigns and
        returns a value in one expression:
            if (n := len(data)) > 10: ...

    Comprehension
        A concise syntax for building a list, dict, or set from an
        iterable: [x**2 for x in range(10)].

    Generator
        A function that yields values lazily using `yield`. Produces
        items one at a time instead of building a full list in memory.

    Decorator
        A function that wraps another function to modify its behavior.
        Syntax: @decorator.

    Context manager
        An object usable with `with` that sets up and tears down
        resources (e.g., files, locks). Implements __enter__/__exit__.

    Magic methods / Dunder methods
        Special methods with double underscores (__init__, __str__,
        __add__, __len__) that hook into Python's syntax and built-ins.

    Monkey patching
        Modifying a class or module at runtime. Powerful but fragile.
        "Harder to read, understand, and debug" — use sparingly.

    Footgun
        A feature or design choice that makes it easy to shoot yourself
        in the foot (cause subtle bugs). Mutable defaults are a classic
        Python footgun.

    Pythonista
        An enthusiast or expert Python programmer.

    The Cheese Shop
        Nickname for PyPI, from the Monty Python sketch.

    Batteries included
        The philosophy that the standard library should cover most
        common tasks without third-party packages.
"""

# =============================================================================
# SECTION 10: WHAT EVERYONE KNOWS VS. WHAT FEW READ IN THE DOCS
# =============================================================================

"""
EVERYONE KNOWS:
    - How to write a for loop.
    - How to define a function.
    - That Python is "easy to learn."
    - That you `pip install` packages.
    - That NumPy is for arrays and pandas is for DataFrames.

FEWER PEOPLE KNOW (documentation-level insights):

    1. THE GIL EXISTS, AND IT MATTERS FOR ML.
       The Global Interpreter Lock means Python threads cannot run
       CPU-bound Python code in parallel. For ML preprocessing that
       is CPU-heavy, use multiprocessing, not threading. NumPy
       releases the GIL for many operations, so vectorized NumPy
       code CAN run in parallel across threads — but pure Python
       loops cannot.

    2. "INTERPRETED" DOES NOT MEAN "NO COMPILATION."
       Python compiles to bytecode and caches it in .pyc files. The
       VM interprets bytecode. PyPy goes further with JIT compilation.

    3. MUTABLE DEFAULT ARGUMENTS ARE EVALUATED ONCE.
       def add(item, container=[]): container.append(item)
       The SAME list persists across calls. This is a deliberate
       design consequence of how defaults are evaluated, not a bug.

    4. STRINGS ARE IMMUTABLE FOR A REASON.
       Strings are treated as "elemental" as numbers. Immutability
       enables safe sharing, hashing (so strings can be dict keys),
       and predictable behavior. Every "modification" creates a new
       string.

    5. FLOATING-POINT INACCURACY IS NOT A PYTHON BUG.
       It is a consequence of binary representation and hardware.
       The docs explicitly explain this; tutorials rarely do.

    6. DUCK TYPING BEATS isinstance() CHECKS.
       Python culture prefers "ask for behavior, not type." If an
       object has the methods you need, use it. This is why Python
       code is flexible and why abstract base classes (ABCs) exist
       as a complement, not a replacement.

    7. THE STANDARD LIBRARY IS HUGE.
       Many developers install third-party packages for tasks that
       the standard library already handles (e.g., argparse for CLI,
       pathlib for paths, itertools for combinatorics).

    8. VIRTUAL ENVIRONMENTS ARE NOT OPTIONAL FOR SERIOUS WORK.
       System Python is fragile. One bad global install can break
       your OS tools. Isolate every project.

    9. DATA LEAKAGE IS A SILENT KILLER.
       Fitting preprocessing on the full dataset before splitting
       inflates validation scores. The fix is trivial (fit on train,
       transform test) but the mistake is extremely common.

    10. __pycache__ IS NOT MAGIC.
        It contains compiled bytecode. You can delete it safely; it
        will be regenerated. It should be in .gitignore.

    11. THE `dis` MODULE LETS YOU SEE BYTECODE.
        import dis; dis.dis(my_function) — a powerful debugging and
        learning tool that almost no tutorial mentions.

    12. EXCEPTION CHAINING (`raise ... from ...`) EXISTS.
        It preserves the original cause and produces a clearer
        traceback. Few beginners use it.

    13. PYTHON'S NAME HAS NOTHING TO DO WITH SNAKES.
        It is a Monty Python reference. The official documentation
        and the Cheese Shop nickname are part of the culture.

    14. THE BDFL STEPPED DOWN.
        Guido resigned in 2018. Python is now governed by an elected
        Steering Council. The "BDFL" era is over.

    15. PACKAGING IS FRAGMENTED BY DESIGN (AND HISTORY).
        pip, conda, poetry, pipenv, and uv coexist because they solve
        overlapping but not identical problems. There is no single
        "right" tool — choose based on your workflow.
"""

# =============================================================================
# SECTION 11: QUICK REFERENCE CHEAT SHEET
# =============================================================================

"""
┌─────────────────────────────────────────────────────────────────────┐
│                    HOLISTIC PYTHON — QUICK CARD                      │
├─────────────────────────────────────────────────────────────────────┤
│ CREATOR      Guido van Rossum, Dec 1989, CWI Netherlands           │
│ MOTIVATION   Fix ABC's non-extensibility; replace shell/C for      │
│              Amoeba OS administration                               │
│ NAME ORIGIN  Monty Python's Flying Circus (not the snake)          │
│ FIRST PUBLIC  Python 0.9.1, February 1991                          │
│ PYTHON 2→3   3.0 released Dec 2008; Python 2 EOL Jan 2020         │
│ GOVERNANCE   Formerly BDFL; now an elected Steering Council        │
├─────────────────────────────────────────────────────────────────────┤
│ EXECUTION    Source → Lexer → Parser → AST → Bytecode → VM         │
│ CACHING      Bytecode cached in __pycache__/ as .pyc               │
│ KEY LIMIT    GIL prevents parallel CPU-bound threading in CPython  │
│ KEY STRENGTH Readability, ecosystem, extensibility in C            │
├─────────────────────────────────────────────────────────────────────┤
│ ERRORS       SyntaxError (compile-time) vs Exceptions (runtime)    │
│              BaseException → Exception → specific types            │
│              Know: TypeError, ValueError, KeyError, IndexError,    │
│              AttributeError, ModuleNotFoundError, RuntimeError     │
├─────────────────────────────────────────────────────────────────────┤
│ ENVIRONMENTS venv (built-in), conda (scientific), uv/poetry (modern)│
│ RULE         Never pip install into system Python                  │
├─────────────────────────────────────────────────────────────────────┤
│ JARGON       Pythonic, PEP, BDFL, PyPI, GIL, Duck Typing,         │
│              EAFP, Walrus, Dunder, Footgun, Pythonista             │
├─────────────────────────────────────────────────────────────────────┤
│ FEW KNOW     Mutable defaults are shared; dis module exposes       │
│              bytecode; exception chaining; data leakage;           │
│              float precision is hardware, not Python               │
└─────────────────────────────────────────────────────────────────────┘
"""

# =============================================================================
# DEMONSTRATIONS (executable portion)
# =============================================================================

import sys
import platform
import dis


def demonstrate_execution_model():
    """Show that Python compiles functions to bytecode."""
    print("\n" + "=" * 60)
    print("EXECUTION MODEL DEMO: disassembling a simple function")
    print("=" * 60)

    def add_one(x):
        return x + 1

    dis.dis(add_one)
    print("→ The above is BYTECODE, not native machine code.")
    print("  CPython's VM interprets these instructions.")


def demonstrate_float_issue():
    """Show the floating-point representation gotcha."""
    print("\n" + "=" * 60)
    print("FLOATING-POINT GOTCHA (documented, not a bug)")
    print("=" * 60)
    print(f"1.2 - 1.0 = {1.2 - 1.0}")
    print("Explanation: binary floating-point cannot represent 1.2 exactly.")
    print("Fix: use math.isclose() or decimal.Decimal for comparisons.")


def demonstrate_mutable_default():
    """Show the mutable default argument footgun."""
    print("\n" + "=" * 60)
    print("MUTABLE DEFAULT ARGUMENT FOOTGUN")
    print("=" * 60)

    def bad_append(item, container=[]):
        container.append(item)
        return container

    print("First call:", bad_append(1))
    print("Second call:", bad_append(2))  # NOT [2] — the same list!
    print("→ The default list is shared across calls. Use None instead.")


def demonstrate_duck_typing():
    """Show duck typing: behavior over type."""
    print("\n" + "=" * 60)
    print("DUCK TYPING — behavior matters, not type")
    print("=" * 60)

    class Duck:
        def quack(self):
            return "Quack!"

    class Robot:
        def quack(self):
            return "Beep quack!"

    for obj in (Duck(), Robot()):
        # We don't check isinstance(obj, Duck). We just call .quack().
        print(f"{type(obj).__name__}: {obj.quack()}")


def show_environment_info():
    """Show interpreter and platform information."""
    print("\n" + "=" * 60)
    print("ENVIRONMENT INFORMATION")
    print("=" * 60)
    print(f"Python version : {sys.version.split()[0]}")
    print(f"Implementation : {platform.python_implementation()}")
    print(f"Executable     : {sys.executable}")
    print(f"Platform       : {platform.platform()}")


if __name__ == "__main__":
    print("=" * 60)
    print("HOLISTIC PYTHON DATASHEET — EXECUTABLE DEMONSTRATIONS")
    print("=" * 60)

    show_environment_info()
    demonstrate_execution_model()
    demonstrate_float_issue()
    demonstrate_mutable_default()
    demonstrate_duck_typing()

    print("\n" + "=" * 60)
    print("END OF DEMONSTRATIONS")
    print("Read the docstrings and comments above for the full manual.")
    print("=" * 60)
