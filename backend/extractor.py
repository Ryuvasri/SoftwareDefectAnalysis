import ast
import tokenize
import io
import math

# EXACT ORDER FROM TRAINING (39 features total)
SELECTED_FEATURES = [
    "LOC_BLANK","BRANCH_COUNT","CALL_PAIRS","LOC_CODE_AND_COMMENT",
    "LOC_COMMENTS","CONDITION_COUNT","CYCLOMATIC_COMPLEXITY",
    "CYCLOMATIC_DENSITY","DECISION_COUNT","DECISION_DENSITY",
    "DESIGN_COMPLEXITY","DESIGN_DENSITY","EDGE_COUNT",
    "ESSENTIAL_COMPLEXITY","ESSENTIAL_DENSITY",  # <- ADDED #15
    "LOC_EXECUTABLE","PARAMETER_COUNT",  # <- ADDED #17
    "HALSTEAD_CONTENT","HALSTEAD_DIFFICULTY","HALSTEAD_EFFORT",
    "HALSTEAD_ERROR_EST","HALSTEAD_LENGTH","HALSTEAD_LEVEL",
    "HALSTEAD_PROG_TIME","HALSTEAD_VOLUME","MAINTENANCE_SEVERITY",
    "MODIFIED_CONDITION_COUNT","MULTIPLE_CONDITION_COUNT",
    "NODE_COUNT","NORMALIZED_CYLOMATIC_COMPLEXITY",
    "NUM_OPERANDS","NUM_OPERATORS","NUM_UNIQUE_OPERANDS",
    "NUM_UNIQUE_OPERATORS","NUMBER_OF_LINES","PERCENT_COMMENTS",
    "LOC_TOTAL","GLOBAL_DATA_COMPLEXITY","GLOBAL_DATA_DENSITY"
]

def extract_metrics(code: str):
    """
    Extract NASA-style software metrics from Python source code
    Returns exactly 39 features in the order expected by the trained model
    """
    try:
        # Detect language (basic check)
        if "public class" in code or "System.out" in code:
            return extract_java_metrics(code)

        tree = ast.parse(code)
    except SyntaxError as e:
        raise SyntaxError(f"Cannot parse code: {e}")
    
    lines = code.splitlines()

    # Line counts
    total_lines = len(lines)
    blank_lines = sum(1 for l in lines if not l.strip())
    comment_lines = sum(1 for l in lines if l.strip().startswith("#"))
    code_lines = total_lines - blank_lines

    # AST-based complexity metrics
    branches = sum(isinstance(n, ast.If) for n in ast.walk(tree))
    loops = sum(isinstance(n, (ast.For, ast.While)) for n in ast.walk(tree))
    decisions = branches + loops
    
    # Parameter count - total parameters across all functions
    param_count = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            param_count += len(node.args.args)

    # Cyclomatic complexity
    cyclomatic = 1 + branches + loops
    cyclomatic_density = cyclomatic / max(total_lines, 1)
    
    # Essential complexity (for simplicity, same as cyclomatic)
    essential_complexity = cyclomatic
    essential_density = essential_complexity / max(code_lines, 1)

    # Halstead metrics
    operators, operands = [], []
    try:
        tokens = tokenize.generate_tokens(io.StringIO(code).readline)
        for tok in tokens:
            if tok.type == tokenize.OP:
                operators.append(tok.string)
            elif tok.type == tokenize.NAME:
                operands.append(tok.string)
    except tokenize.TokenError:
        pass  # Handle incomplete code gracefully

    n1, n2 = len(set(operators)), len(set(operands))
    N1, N2 = len(operators), len(operands)
    vocabulary = n1 + n2
    length = N1 + N2
    volume = length * math.log2(vocabulary) if vocabulary > 0 else 0
    difficulty = (n1 / 2) * (N2 / max(n2, 1)) if n2 > 0 else 0
    effort = difficulty * volume
    time = effort / 18
    bugs = volume / 3000

    # Build feature dictionary with ALL 39 features
    extracted = {
        "LOC_BLANK": blank_lines,
        "BRANCH_COUNT": branches,
        "CALL_PAIRS": 0,  # Requires call graph analysis
        "LOC_CODE_AND_COMMENT": code_lines,
        "LOC_COMMENTS": comment_lines,
        "CONDITION_COUNT": branches,
        "CYCLOMATIC_COMPLEXITY": cyclomatic,
        "CYCLOMATIC_DENSITY": cyclomatic_density,
        "DECISION_COUNT": decisions,
        "DECISION_DENSITY": decisions / max(total_lines, 1),
        "DESIGN_COMPLEXITY": 0,  # Requires module-level analysis
        "DESIGN_DENSITY": 0,
        "EDGE_COUNT": branches + loops,
        "ESSENTIAL_COMPLEXITY": essential_complexity,
        "ESSENTIAL_DENSITY": essential_density,  # ADDED
        "LOC_EXECUTABLE": code_lines,
        "PARAMETER_COUNT": param_count,  # ADDED
        "HALSTEAD_CONTENT": vocabulary,
        "HALSTEAD_DIFFICULTY": difficulty,
        "HALSTEAD_EFFORT": effort,
        "HALSTEAD_ERROR_EST": bugs,
        "HALSTEAD_LENGTH": length,
        "HALSTEAD_LEVEL": 1 / max(difficulty, 1),
        "HALSTEAD_PROG_TIME": time,
        "HALSTEAD_VOLUME": volume,
        "MAINTENANCE_SEVERITY": 0,
        "MODIFIED_CONDITION_COUNT": branches,
        "MULTIPLE_CONDITION_COUNT": branches,
        "NODE_COUNT": branches + loops,
        "NORMALIZED_CYLOMATIC_COMPLEXITY": cyclomatic / max(code_lines, 1),
        "NUM_OPERANDS": N2,
        "NUM_OPERATORS": N1,
        "NUM_UNIQUE_OPERANDS": n2,
        "NUM_UNIQUE_OPERATORS": n1,
        "NUMBER_OF_LINES": total_lines,
        "PERCENT_COMMENTS": (comment_lines / max(total_lines, 1)) * 100,
        "LOC_TOTAL": total_lines,
        "GLOBAL_DATA_COMPLEXITY": 0,
        "GLOBAL_DATA_DENSITY": 0
    }

    # Return features in the EXACT order expected by the model
    return [extracted[f] for f in SELECTED_FEATURES]

import re

def extract_java_metrics(code: str):
    """
    Basic Java metrics extraction (approximation using regex)
    Matches the same 39 features as Python version
    """
    lines = code.splitlines()

    total_lines = len(lines)
    blank_lines = sum(1 for l in lines if not l.strip())
    comment_lines = sum(1 for l in lines if l.strip().startswith("//") or l.strip().startswith("/*"))
    code_lines = total_lines - blank_lines

    # Branch & loop detection
    branches = len(re.findall(r'\bif\b', code))
    loops = len(re.findall(r'\b(for|while)\b', code))
    decisions = branches + loops

    # Parameter count (method arguments)
    param_matches = re.findall(r'\((.*?)\)', code)
    param_count = sum(len(p.split(',')) for p in param_matches if p.strip())

    # Cyclomatic complexity
    cyclomatic = 1 + branches + loops
    cyclomatic_density = cyclomatic / max(total_lines, 1)

    essential_complexity = cyclomatic
    essential_density = essential_complexity / max(code_lines, 1)

    # Operators & operands (simple approximation)
    operators = re.findall(r'[+\-*/=<>!&|]', code)
    operands = re.findall(r'\b[a-zA-Z_][a-zA-Z0-9_]*\b', code)

    n1, n2 = len(set(operators)), len(set(operands))
    N1, N2 = len(operators), len(operands)

    vocabulary = n1 + n2
    length = N1 + N2

    volume = length * math.log2(vocabulary) if vocabulary > 0 else 0
    difficulty = (n1 / 2) * (N2 / max(n2, 1)) if n2 > 0 else 0
    effort = difficulty * volume
    time = effort / 18
    bugs = volume / 3000

    extracted = {
        "LOC_BLANK": blank_lines,
        "BRANCH_COUNT": branches,
        "CALL_PAIRS": 0,
        "LOC_CODE_AND_COMMENT": code_lines,
        "LOC_COMMENTS": comment_lines,
        "CONDITION_COUNT": branches,
        "CYCLOMATIC_COMPLEXITY": cyclomatic,
        "CYCLOMATIC_DENSITY": cyclomatic_density,
        "DECISION_COUNT": decisions,
        "DECISION_DENSITY": decisions / max(total_lines, 1),
        "DESIGN_COMPLEXITY": 0,
        "DESIGN_DENSITY": 0,
        "EDGE_COUNT": branches + loops,
        "ESSENTIAL_COMPLEXITY": essential_complexity,
        "ESSENTIAL_DENSITY": essential_density,
        "LOC_EXECUTABLE": code_lines,
        "PARAMETER_COUNT": param_count,
        "HALSTEAD_CONTENT": vocabulary,
        "HALSTEAD_DIFFICULTY": difficulty,
        "HALSTEAD_EFFORT": effort,
        "HALSTEAD_ERROR_EST": bugs,
        "HALSTEAD_LENGTH": length,
        "HALSTEAD_LEVEL": 1 / max(difficulty, 1),
        "HALSTEAD_PROG_TIME": time,
        "HALSTEAD_VOLUME": volume,
        "MAINTENANCE_SEVERITY": 0,
        "MODIFIED_CONDITION_COUNT": branches,
        "MULTIPLE_CONDITION_COUNT": branches,
        "NODE_COUNT": branches + loops,
        "NORMALIZED_CYLOMATIC_COMPLEXITY": cyclomatic / max(code_lines, 1),
        "NUM_OPERANDS": N2,
        "NUM_OPERATORS": N1,
        "NUM_UNIQUE_OPERANDS": n2,
        "NUM_UNIQUE_OPERATORS": n1,
        "NUMBER_OF_LINES": total_lines,
        "PERCENT_COMMENTS": (comment_lines / max(total_lines, 1)) * 100,
        "LOC_TOTAL": total_lines,
        "GLOBAL_DATA_COMPLEXITY": 0,
        "GLOBAL_DATA_DENSITY": 0
    }

    return [extracted[f] for f in SELECTED_FEATURES]