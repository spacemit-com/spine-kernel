#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT
"""Expand the C++ and GNU assembler macros in a Spine-Kernel inner kernel header."""

import argparse
import json
import operator
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from bisect import bisect_right
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path


# GNU assembler expressions, macros and directives.

_NAME = r"[A-Za-z_.$][A-Za-z0-9_.$]*"
_OPERAND = re.compile(r"%\[([A-Za-z_]\w*)\]")
_SYMBOL = rf"(?:{_NAME})(?:%=[\w.$]*)?"
_SYMBOL_SPELLING = rf'(?:{_SYMBOL}|"(?:\\.|[^"\\])*")'
_ASSIGNMENT = re.compile(rf'({_SYMBOL_SPELLING})\s*(==?)\s*(.*)')
_NAMED_LABEL = re.compile(rf'({_SYMBOL_SPELLING}):')
_EXPR_TOKEN = re.compile(
    rf"\s*(0[xX][0-9a-fA-F]+|0[bB][01]+|[0-9]+|{_SYMBOL}|"
    r"!=|<>|==|<=|>=|<<|>>|&&|\|\||[-+*/%~!^&|<>()])"
)
# GAS puts shifts alongside multiplication, and bitwise operators above addition.
_PRECEDENCE = {
    op: rank for rank, group in enumerate(
        ("||", "&&", "== != <> < <= > >=", "+ -", "| & ^ !", "* / % << >>"), 1
    ) for op in group.split()
}
_BITS = (1 << 64) - 1
_COMPARISONS = {
    "==": operator.eq, "!=": operator.ne, "<>": operator.ne,
    "<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge,
}
_BINARY_OPS = {
    "+": operator.add, "-": operator.sub, "*": operator.mul,
    "&": operator.and_, "|": operator.or_, "^": operator.xor, "!": lambda x, y: x | ~y,
}
_UNARY_OPS = {"+": operator.pos, "-": operator.neg, "~": operator.invert, "!": operator.not_}


class UnresolvedOperand(ValueError):
    """An assembly-time decision depends on a missing named immediate."""

    def __init__(self, name):
        self.name = name
        super().__init__(f"cannot resolve %[{name}]; supply --define-operand {name}=VALUE")


def _signed(value):
    return ((value + (1 << 63)) & _BITS) - (1 << 63)


def _binary(op, a, b):
    if op in ("/", "%"):
        if b == 0:
            raise ValueError("division by zero in assembler expression")
        quotient = abs(a) // abs(b) * (-1 if (a < 0) != (b < 0) else 1)
        return quotient if op == "/" else a - quotient * b
    if op in ("<<", ">>"):
        if not 0 <= b < 64:
            raise ValueError(f"unsupported RV64 shift count {b}")
        return a << b if op == "<<" else (a & _BITS) >> b
    if op in ("&&", "||"):
        return int(bool(a and b) if op == "&&" else bool(a or b))
    if op in _COMPARISONS:
        return -int(_COMPARISONS[op](a, b))  # GAS represents a true comparison as -1.
    return _BINARY_OPS[op](a, b)


def _integer(expr, symbols, constants):
    """Read a GNU as absolute RV64 integer expression, without executing source."""
    expr = _OPERAND.sub(lambda m: str(constants.get(m[1], m[0])), expr)
    missing = _OPERAND.search(expr)
    if missing:
        raise UnresolvedOperand(missing[1])
    tokens = []
    pos = 0
    expr = expr.strip()
    while pos < len(expr):
        token = _EXPR_TOKEN.match(expr, pos)
        if not token:
            raise ValueError(f"unsupported assembler expression {expr!r}")
        tokens.append(token[1])
        pos = token.end()
    pos = 0

    def parse(min_precedence):
        nonlocal pos
        if pos == len(tokens):
            raise ValueError(f"missing operand in {expr!r}")
        token = tokens[pos]
        pos += 1
        if token == "(":
            value = parse(1)
            if pos == len(tokens) or tokens[pos] != ")":
                raise ValueError(f"missing ')' in {expr!r}")
            pos += 1
        elif token in _UNARY_OPS:
            value = _UNARY_OPS[token](parse(7))
        elif token[0].isdigit():
            base = 8 if len(token) > 1 and token[0] == "0" and token[1].isdigit() else 0
            value = int(token, base)
        elif token in symbols:
            value = symbols[token]
            if isinstance(value, UnresolvedOperand):
                raise value
            if isinstance(value, ValueError):
                raise ValueError(f"cannot resolve {token}: {value}")
        else:
            raise ValueError(f"not a known absolute assembler constant: {token!r} in {expr!r}")
        value = _signed(value)
        while pos < len(tokens) and _PRECEDENCE.get(tokens[pos], 0) >= min_precedence:
            op = tokens[pos]
            pos += 1
            value = _signed(_binary(op, value, parse(_PRECEDENCE[op] + 1)))
        return value

    result = parse(1)
    if pos != len(tokens):
        raise ValueError(f"unexpected {tokens[pos]!r} in assembler expression {expr!r}")
    return result


@dataclass(frozen=True)
class _Line:
    raw: str
    code: str


def _lines(text):
    """Keep original comments for output, masking them for directive recognition."""
    # Retain quotes verbatim, including any embedded comment or statement delimiters.
    lex = re.compile(r'"(?:\\.|[^"\\])*"|/\*[\s\S]*?(?:\*/|\Z)|//[^\n]*|#[^\n]*|[;\n]')
    clean = list(text)
    cuts = []
    for match in lex.finditer(text):
        word = match[0]
        if word[0] == '"':
            continue
        if word == ";" or word == "\n":
            cuts.append(match.start())
        else:
            clean[match.start():match.end()] = " " * len(word)
    start = 0
    for end in [*cuts, len(text)]:
        if start == len(text):
            break
        yield _Line(text[start:end], "".join(clean[start:end]).strip())
        start = end + 1


def _head(code):
    parts = code.split(None, 1)
    return (parts[0].lower(), parts[1] if len(parts) == 2 else "") if parts else ("", "")


def _arguments(text):
    """Split comma/space lists; groups protect spaces/commas. Keep positional holes."""
    values, word, close = [], [], []
    last_comma = False
    for match in re.finditer(r'"(?:\\.|""|[^"\\])*"|[^\s]|\s+', text):
        token = match[0]
        if token.startswith('"'):
            if len(token) == 1:
                raise ValueError(f"unterminated quoted macro argument in {text!r}")
            word.append(token[1:-1].replace('""', '"').replace(r'\"', '"'))
        elif token in ("(", "["):
            close.append(")" if token == "(" else "]")
            word.append(token)
        elif token in (")", "]"):
            if not close or close.pop() != token:
                raise ValueError(f"unbalanced macro argument in {text!r}")
            word.append(token)
        elif not close and token == ",":
            if word or last_comma or not values:
                values.append("".join(word))
            word.clear()
            last_comma = True
        elif not close and token.isspace():
            if word:
                values.append("".join(word))
                word.clear()
                last_comma = False
        else:
            word.append(token)
    if close:
        raise ValueError(f"unbalanced macro argument in {text!r}")
    if word or last_comma:
        values.append("".join(word))
    return values


def _bind(formals, actuals):
    bound = {}
    saw_keyword = False
    for value in actuals:
        keyword = re.match(r"^([A-Za-z_]\w*)=(?!=)(.*)$", value)
        if keyword:
            saw_keyword = True
            name, value = keyword.groups()
            if name not in formals or name in bound:
                raise ValueError(f"unknown or repeated macro argument {name!r}")
        else:
            if saw_keyword:
                raise ValueError("positional macro argument after a keyword argument")
            name = next((n for n, (kind, _) in formals.items()
                         if n not in bound or kind == "vararg"), None)
            if name is None:
                raise ValueError("too many assembler macro arguments")
            if formals[name][0] == "vararg" and name in bound:
                value = bound[name] + ", " + value
        bound[name] = value
    for name, (kind, default) in formals.items():
        if not bound.get(name):
            if kind == "req":
                raise ValueError(f"missing required macro argument {name!r}")
            bound[name] = default
    return bound


_REFERENCE = re.compile(r"\\(@|[A-Za-z_.$][\w.$]*)(?:\\\(\))?")
_OPEN = {".if": ".endif", ".macro": ".endm", ".irp": ".endr", ".rept": ".endr"}
_CLOSE = set(_OPEN.values())
_UNSUPPORTED_DIRECTIVES = {
    ".altmacro", ".noaltmacro", ".irpc", ".exitm", ".include", ".mri",
    ".reptc", ".rep", ".endrpt", ".eqv",
}


def _substitute(lines, params):
    def replace(match):
        name = match[1]
        if name not in params:
            # GAS consumes a concatenation delimiter at the current expansion
            # level even if the identifier is for a nested .irp.
            return match[0].removesuffix(r"\()")
        value = params[name]
        if name == "@":
            # GCC's %= differentiates copies of this inline asm. GAS's local
            # invocation counter alone would produce duplicate named labels.
            prefix = match.string[:match.start()]
            before = re.search(r"[A-Za-z_.$](?:[\w.$]|%=)*$", prefix)
            after = re.match(r"(?:[\w.$]|%=)*", match.string[match.end():])[0]
            if before and "%=" not in before[0] + after and prefix.count('"') % 2 == 0:
                value += "_%="
        return value
    return [_Line(_REFERENCE.sub(replace, line.raw), _REFERENCE.sub(replace, line.code))
            for line in lines]


def _sections(lines, start, directive):
    """Locate a balanced block and the conditions on its top-level branches."""
    stack = [_OPEN[directive]]
    branch = _head(lines[start].code)[1]
    sections = []
    body = start + 1
    for i in range(body, len(lines)):
        op, args = _head(lines[i].code)
        if op in _OPEN:
            stack.append(_OPEN[op])
        elif op in _CLOSE:
            if op != stack.pop():
                raise ValueError(f"unexpected {op} inside {directive}")
            if not stack:
                sections.append((branch, lines[body:i]))
                return sections, i + 1
        elif op in (".elseif", ".else") and len(stack) == 1 and directive == ".if":
            if branch is None or (op == ".else" and args):
                raise ValueError(f"invalid {op} after {lines[start].code!r}")
            sections.append((branch, lines[body:i]))
            branch = args if op == ".elseif" else None
            body = i + 1
    raise ValueError(f"missing {_OPEN[directive]} for {lines[start].code!r}")


def expand_directives(assembly: str, constants: dict[str, int] | None = None) -> str:
    """Expand block-local macros. Leave labels, ordinary directives and register operands intact.

    Explicit constants are named GCC operands. Unknown operands in assembly-time
    decisions raise ValueError. Only the normal (non-altmacro) GAS syntax is used.
    """
    constants = constants or {}
    macros, symbols, output = {}, {}, []
    defined_names = set()
    protected_symbols = {}
    invocation = 0

    def symbol_name(name):
        name = name.strip()
        if name.startswith('"') and name.endswith('"'):
            name = name[1:-1]
        if not re.fullmatch(_SYMBOL, name):
            raise ValueError(f"unsupported assembler symbol name: {name!r}")
        return name

    def assign(name, expr, directive):
        name = symbol_name(name)
        if not expr.strip():
            raise ValueError(f"missing expression in assignment to {name!r}")
        if name == ".":
            # The location counter depends on instruction sizes and section layout.
            return
        if name in protected_symbols or (directive == ".equiv" and name in symbols):
            raise ValueError(f"assembler symbol {name!r} is already defined")
        if directive == ".equiv":
            protected_symbols[name] = ".equiv"
        try:
            symbols[name] = _integer(expr, symbols, constants)
        except ValueError as exc:
            # Preserve relocations for the assembler, but never select a branch
            # using an old value when an assignment cannot be evaluated here.
            symbols[name] = exc

    def run(lines, depth=0):
        nonlocal invocation
        if depth > 100:
            raise ValueError("assembler macro/loop nesting exceeds 100 levels")
        i = 0
        while i < len(lines):
            line = lines[i]
            op, args = _head(line.code)
            i += 1
            if assignment := _ASSIGNMENT.fullmatch(line.code):
                name, sign, expr = assignment.groups()
                if sign == "==":
                    raise ValueError(f"unsupported deferred .eqv assignment: {line.code}")
                op, args = ".set", f"{name}, {expr}"
            if op in _OPEN:
                parts, i = _sections(lines, i - 1, op)
                body = parts[0][1]
                if op == ".if":
                    for condition, branch in parts:
                        if condition is None or _integer(condition, symbols, constants):
                            run(branch, depth + 1)
                            break
                elif op == ".rept":
                    count = _integer(args, symbols, constants)
                    if count < 0:
                        raise ValueError(f"negative .rept count: {count}")
                    for _ in range(count):
                        run(body, depth + 1)
                elif op == ".irp":
                    names = _arguments(args)
                    if not names or not re.fullmatch(_NAME, names[0]):
                        raise ValueError(f"invalid .irp variable in {args!r}")
                    for value in names[1:] or [""]:
                        run(_substitute(body, {names[0]: value}), depth + 1)
                else:
                    fields = _arguments(args)
                    if not fields or not re.fullmatch(_NAME, fields[0]):
                        raise ValueError(f"invalid .macro signature {args!r}")
                    name = fields[0].lower()
                    if name in macros:
                        raise ValueError(f"macro {name!r} redefined without .purgem")
                    formals = {}
                    for j, field in enumerate(fields[1:], 2):
                        m = re.fullmatch(r"([A-Za-z_]\w*)(?::(req|vararg))?(?:=(.*))?", field)
                        if not m or m[1] in formals or (m[2] == "vararg" and j != len(fields)):
                            raise ValueError(f"invalid formal {field!r} in {args!r}")
                        formals[m[1]] = (m[2], m[3] or "")
                    macros[name] = (formals, body)
                    defined_names.add(name)
            elif op in macros:
                formals, body = macros[op]
                bindings = _bind(formals, _arguments(args))
                bindings["@"] = str(invocation)
                invocation += 1
                run(_substitute(body, bindings), depth + 1)
            elif op in defined_names:
                raise ValueError(f"macro {op!r} used without an active definition")
            elif op == ".purgem":
                if args.lower() not in macros:
                    raise ValueError(f"unknown macro in .purgem {args}")
                del macros[args.lower()]
            elif op == ".error":
                raise ValueError(f"assembler .error: {args}")
            elif op in _CLOSE or op in (".elseif", ".else"):
                raise ValueError(f"unexpected {line.code}")
            elif op.startswith(".if") or op in _UNSUPPORTED_DIRECTIVES:
                raise ValueError(f"unsupported assembler directive {op}")
            else:
                if op in (".set", ".equ", ".equiv"):
                    name, comma, expr = args.partition(",")
                    if not comma:
                        raise ValueError(f"unsupported {line.code!r}")
                    assign(name, expr, op)
                elif label := _NAMED_LABEL.fullmatch(line.code):
                    name = symbol_name(label[1])
                    if protected_symbols.get(name) == ".equiv":
                        raise ValueError(f"assembler symbol {name!r} is already defined")
                    symbols[name] = ValueError(f"{name!r} is a section-relative label")
                    protected_symbols[name] = "label"
                unquoted = re.sub(r'"(?:\\.|[^"\\])*"', "", line.code)
                if "\\" in unquoted:
                    raise ValueError(f"unresolved assembler macro parameter in {line.code!r}")
                output.append(line.raw)

    # Split a leading label only when it shares a statement with another opcode.
    # This keeps e.g. "1: spe_zero_vregs v8" expandable.
    lines = []
    for line in _lines(assembly):
        while True:
            label = re.match(r"^([^\s:]+:)\s*(\S.*)$", line.code)
            if not label:
                break
            index = line.raw.index(label[1]) + len(label[1])
            lines.append(_Line(line.raw[:index], label[1]))
            line = _Line(line.raw[index:], label[2])
        lines.append(line)
    run(lines)
    return "\n".join(output) + ("\n" if output and assembly.endswith("\n") else "")


# C++ inline assembly templates and instruction layout.

_COMMENT = r"//[^\n]*|/\*[\s\S]*?\*/"
_TRIVIA = re.compile(r"(?:\s|" + _COMMENT + r")*")
_COMMENTS = re.compile(_COMMENT)
# Raw strings can contain arbitrary quotes, comments and newlines. Their delimiter
# must match exactly, including when it is empty.
_STRING = re.compile(
    r'(?P<prefix>u8|L|u|U)?(?:R"(?P<delim>[^\s()\\]{0,16})\((?P<raw>[\s\S]*?)\)'
    r'(?P=delim)"|"(?P<normal>(?:\\[\s\S]|[^"\\])*)")'
)
_CHAR = r"'(?:\\[\s\S]|[^'\\\n])*'"
_CPP_TOKEN = re.compile(
    _STRING.pattern + "|" + _COMMENT + r"|(?<=\w)'(?=\w)|" + _CHAR
    + r"|\b(?P<asm>__asm__|__asm|asm)\b"
)
_CONSTRAINT_TOKEN = re.compile(
    _STRING.pattern + "|" + _COMMENT + r"|(?<=\w)'(?=\w)|" + _CHAR
    + r"|\[\s*(?P<binding>[A-Za-z_]\w*)\s*\]|(?P<punctuation>[():])"
)
_QUALIFIER = re.compile(r"(?:__volatile__|__volatile|volatile|inline|__inline__|__inline|goto)\b")
_ESCAPE = re.compile(
    r"\\(?:x[0-9a-fA-F]+|[0-7]{1,3}|u[0-9a-fA-F]{4}|U[0-9a-fA-F]{8}|\r?\n|[\s\S])"
)
_ESCAPES = {
    "\\": "\\", "'": "'", '"': '"', "?": "?", "a": "\a", "b": "\b", "f": "\f",
    "n": "\n", "r": "\r", "t": "\t", "v": "\v", "e": "\x1b", "\n": "", "\r\n": "",
}
_INSTRUCTION = re.compile(r'([a-zA-Z.][.\w]*)(?:[ \t]+(.+))?')
_LABEL = re.compile(r'[\w.$%=]+:\s*(?:(?:#|//|/\*).*)?')
_VECTOR_CONFIG = {"vsetvli", "vsetivli", "vsetvl"}
_LEADS_GROUP = _VECTOR_CONFIG | {".align", ".balign", ".p2align"}


def _decode_escape(match):
    escape = match[0][1:]
    if escape in _ESCAPES:
        return _ESCAPES[escape]
    if escape.startswith(("u", "U")) and len(escape) > 1:
        return chr(int(escape[1:], 16))
    if escape.startswith("x") and len(escape) > 1:
        value = int(escape[1:], 16)
    elif escape[0] in "01234567":
        value = int(escape, 8)
    else:
        raise ValueError(f"unsupported C++ escape in asm template: {match[0]!r}")
    if value > 255:
        raise ValueError(f"escape exceeds one byte in narrow asm template: {match[0]}")
    # Use surrogateescape to round-trip explicitly encoded non-ASCII bytes.
    return bytes([value]).decode("ascii", "surrogateescape")


def _literal_contents(match):
    if match["prefix"] not in (None, "u8"):
        raise ValueError("asm template requires a narrow string literal")
    if match["raw"] is not None:
        return match["raw"]
    return _ESCAPE.sub(_decode_escape, match["normal"])


def _escape_cpp_string(line):
    parts = []
    for char in line:
        if char in ('"', "\\"):
            parts.append("\\" + char)
        elif ord(char) < 32 or ord(char) == 127 or 0xDC80 <= ord(char) <= 0xDCFF:
            parts.append("\\%03o" % (ord(char) & 255))
        else:
            parts.append(char)
    return "".join(parts)


_LITERAL_INTEGER = re.compile(
    r"\(\s*(true|false|[+-]?(?:0[xX][0-9a-fA-F]+|0[bB][01]+|0[0-7]*|[1-9][0-9]*))\s*\)"
)


def _integer_value(token):
    if token in ("true", "false"):
        return int(token == "true")
    unsigned = token.lstrip("+-")
    if len(unsigned) > 1 and unsigned[0] == "0" and unsigned[1].isdigit():
        return int(token, 8)
    return int(token, 0)


def _immediate_inputs(source, start):
    """Find the parenthesized C++ input expressions and the end of this asm."""
    bindings = {}
    depth = section = 0
    name = None
    for token in _CONSTRAINT_TOKEN.finditer(source, start):
        char = token["punctuation"]
        if char == "(":
            if not depth:
                opening = token.start()
            depth += 1
        elif char == ")":
            if not depth:
                return bindings, token.end()
            depth -= 1
            if not depth and name is not None:
                bindings[name] = (opening, token.end())
                name = None
        elif not depth and char == ":":
            section += 1
        elif not depth and section == 2 and token["binding"]:
            pos = _TRIVIA.match(source, token.end()).end()
            constraint = _STRING.match(source, pos)
            if constraint and re.fullmatch(
                r"[inIJK]+(?:,[inIJK]+)*", _literal_contents(constraint)
            ):
                name = token["binding"]
    raise ValueError("unterminated extended asm operand list")


def _expand_template(source, start, body, overrides):
    """Resolve operands only as reached .if/.rept decisions request them."""
    inputs = None
    asm_end = None
    values = {}
    guards = []
    while True:
        try:
            return expand_directives(body, values), guards, asm_end
        except UnresolvedOperand as error:
            if inputs is None:
                inputs, asm_end = _immediate_inputs(source, start)
            name = error.name
            if name not in inputs:
                if name in overrides:
                    raise ValueError(f"%[{name}] needs an immediate-only input constraint "
                                     "in this asm block to use --define-operand") from error
                raise
            begin, end = inputs[name]
            literal = _LITERAL_INTEGER.fullmatch(source[begin:end])
            if literal:
                value = _integer_value(literal[1])
                if name in overrides and overrides[name] != value:
                    raise ValueError(f"--define-operand {name}={overrides[name]} conflicts "
                                     f"with the literal input {name}={value}") from error
            elif name in overrides:
                value = overrides[name]
                if not -(1 << 63) <= value < (1 << 64):
                    raise ValueError(
                        f"--define-operand {name}={value} is outside RV64 range"
                    ) from error
                guards.append((begin, end, name, value))
            else:
                raise
            values[name] = value


def _template_trivia(source, start, end, offset, has_previous_literal):
    """Record blank source lines and comments in their original order."""
    cursor = start
    for comment in _COMMENTS.finditer(source, start, end):
        if source.count("\n", cursor, comment.start()) > 1:
            yield offset, None, False
        trailing = has_previous_literal and "\n" not in source[start:comment.start()]
        yield offset, comment[0], trailing
        cursor = comment.end()
    if source.count("\n", cursor, end) > 1:
        yield offset, None, False


def _anchor_comments(body, comments):
    """Carry C++ comments and blank lines through expansion at instruction boundaries."""
    if not comments:
        return body, {}
    prefix = "# __spine_cpp_comment_"
    while prefix in body:
        prefix += "_"
    pieces, markers = [], {}
    start = 0
    # A physical newline inside assembler string data, a block comment, or a
    # continued line is not a statement boundary.
    separators = re.compile(r'"(?:\\[\s\S]|[^"\\])*"|/\*[\s\S]*?\*/|//[^\n]*|#[^\n]*|\\\n|(\n)')
    boundaries = [0] + [m.end() for m in separators.finditer(body) if m[1]]
    for offset, comment, trailing in comments:
        # A C++ comment can even sit between two fragments of the same opcode.
        # In that case, finish the instruction before inserting the comment.
        index = bisect_right(boundaries, offset)
        boundary = boundaries[index - 1]
        inside = bool(body[boundary:offset].strip())
        if comment is None:
            # An empty C++ source line may split an opcode, an operand, or a
            # literal. Preserve it only after a completed assembler statement.
            duplicate = boundary == start and pieces and pieces[-1] == "\n"
            if not inside and boundary >= start and not duplicate:
                pieces.extend((body[start:boundary], "\n"))
                start = boundary
            continue
        if inside:
            boundary = boundaries[index] if index < len(boundaries) else len(body)
        boundary = max(boundary, start)
        marker = prefix + str(len(markers))
        markers[marker] = (comment, trailing)
        pieces.append(body[start:boundary])
        if boundary and body[boundary - 1] != "\n":
            pieces.append("\n")
        pieces.append(marker + "\n")
        start = boundary
    pieces.append(body[start:])
    return "".join(pieces), markers


def _paragraph_starts(lines, markers):
    """Find visual breaks without separating a label or setup from its first instruction."""
    code = [i for i, line in enumerate(lines)
            if line and line not in markers and not line.startswith(("#", "//", "/*"))]
    ops = [lines[i].split(None, 1)[0] for i in code]
    starts = {n for n, i in enumerate(code)
              if _LABEL.fullmatch(lines[i]) or ops[n] in _VECTOR_CONFIG}
    # A sequence of matching opcodes often loads, initializes or writes a register tile.
    # Keep interleaved load/compute pairs together throughout the hot loop.
    for op, run in groupby(range(len(ops)), key=ops.__getitem__):
        members = list(run)
        if len(members) >= 4 and not op.startswith("."):
            starts.update((members[0], members[-1] + 1))

    breaks = set()
    for n in starts:
        if not 0 < n < len(code):
            continue
        prev, current = code[n - 1], code[n]
        if _LABEL.fullmatch(lines[prev]) or ops[n - 1] in _LEADS_GROUP:
            continue
        # Leave a final branch (or other single instruction) with its basic block.
        if (
            n + 1 < len(code)
            and _LABEL.fullmatch(lines[code[n + 1]])
            and not _LABEL.fullmatch(lines[current])
        ):
            continue
        # A standalone comment introduces the next group. A trailing comment belongs
        # to the previous instruction and stays above the blank line.
        while current > prev + 1:
            before = lines[current - 1]
            if before in markers:
                if markers[before][1]:
                    break
            elif not before.startswith(("#", "//", "/*")):
                break
            current -= 1
        breaks.add(current)
    return breaks


def _format_lines(template, indent, markers):
    lines = [line.strip(" \t\r") for line in template.strip().split("\n")]
    # clang-format markers control the surrounding C++, even if the assembler
    # repeats or discards the branch in which one of them was written.
    controls = [key for key, (comment, _) in markers.items()
                if re.match(r"/[/*]\s*clang-format (?:off|on)\b", comment)]
    if controls and [line for line in lines if line in controls] != controls:
        lines = [line for line in lines if line not in controls]
        lines = controls[:1] + lines + controls[1:]
    breaks = _paragraph_starts(lines, markers)
    instructions = [_INSTRUCTION.fullmatch(line) for line in lines]
    longest_op = max((len(insn[1]) for insn in instructions if insn and insn[2]), default=0)
    # The handwritten TransB template uses columns 1, 21 and 55 inside the quotes.
    op_column = max(20, longest_op + 1)
    literals = []
    for line, insn in zip(lines, instructions):
        if insn:
            op, operands = insn.groups()
            # Assembler data directives and quoted strings can contain literal commas.
            if (
                operands and not op.startswith(".")
                and not re.search(r"""["'#]|//|/\*""", operands)
            ):
                operands = re.sub(r"[ \t]*,[ \t]*", ", ", operands)
            line = op.ljust(op_column) + operands if operands else op
        literals.append(line if line in markers else _escape_cpp_string(line))
    # Widen the field together for blocks with longer operands.
    width = max(54, 1 + max((len(s) for s in literals if s not in markers), default=0))
    rendered = []
    have_instruction = False
    for i, literal in enumerate(literals):
        if (i in breaks or not literal) and have_instruction and rendered[-1]:
            rendered.append("")
        if not literal:
            continue
        if literal in markers:
            comment, trailing = markers[literal]
            if trailing and rendered and "\n" not in comment and rendered[-1].endswith('"'):
                rendered[-1] += "  " + comment
            else:
                rendered.append(indent + comment)
        else:
            rendered.append(indent + '"' + literal.ljust(width) + r'\n\t"')
            have_instruction = True
    if not have_instruction:
        rendered.append(indent + '""')
    return "\n".join(rendered).rstrip("\n")


def format_inline_asm(source: str, constants=None) -> str:
    """Expand volatile and extended GNU asm; leave declaration-level asm names intact.

    A bare integer or boolean bound to an immediate input can resolve a directive.
    An explicit override used by a directive adds a compile-time assertion on
    its input expression. Unused inputs and GCC register placeholders stay intact.
    """
    pieces = []
    cursor = 0
    for token in _CPP_TOKEN.finditer(source):
        if token["asm"] is None or token.start() < cursor:
            continue
        pos = _TRIVIA.match(source, token.end()).end()
        qualifiers = []
        while qualifier := _QUALIFIER.match(source, pos):
            qualifiers.append(qualifier[0].strip("_"))
            pos = _TRIVIA.match(source, qualifier.end()).end()
        if not source.startswith("(", pos):
            continue

        start = pos + 1
        first = _TRIVIA.match(source, start).end()
        literal = _STRING.match(source, first)
        if not literal:
            if "volatile" in qualifiers:
                raise ValueError("nonliteral volatile asm template (preprocess the header first)")
            continue
        comments = list(_template_trivia(source, start, first, 0, False))
        template = []
        size = 0
        while literal:
            fragment = _literal_contents(literal)
            template.append(fragment)
            size += len(fragment)
            end = literal.end()
            following = _TRIVIA.match(source, end).end()
            literal = _STRING.match(source, following)
            if literal:
                comments.extend(_template_trivia(source, end, following, size, True))
        # A literal followed by an expression is outside the supported literal
        # template grammar. Never transform just the first part of an expression.
        separator = source[following:following + 1]
        template_text = "".join(template)
        if separator == ")" and "volatile" not in qualifiers:
            if not re.search(r"[;\n]", template_text):
                continue  # A bare asm("name") can label a function or register declaration.
        if separator not in (":", ")"):
            raise ValueError("nonliteral tokens after asm template (preprocess the header first)")
        if separator == ")" and r"\@" in template_text:
            raise ValueError(
                r"macro invocation labels (\@) need extended asm for unique labels after inlining"
            )

        body, markers = _anchor_comments(template_text, comments)
        expanded, guards, asm_end = _expand_template(source, following, body, constants or {})
        line_start = source.rfind("\n", 0, token.start()) + 1
        base_indent = re.match(r"[ \t]*", source[line_start:token.start()])[0]
        indent = base_indent + "    "
        if guards:
            semicolon = _TRIVIA.match(source, asm_end).end()
            if not source.startswith(";", semicolon):
                raise ValueError("expected a terminating semicolon after the specialized asm")
            # The braces keep an unbraced if/else, loop or label attached to one
            # statement. A static assertion introduces no object or runtime code.
            pieces.append(source[cursor:token.start()] + "{\n")
            for begin, stop, name, value in sorted(guards):
                expression = source[begin:stop]
                bits = value % (1 << 64)
                pieces.append(
                    f"{indent}static_assert(static_cast<unsigned long long>{expression} "
                    f'== {bits}ULL, "expanded asm requires {name}={value}");\n'
                )
            pieces.append(indent + source[token.start():start] + "\n")
            indent += "    "
        else:
            pieces.append(source[cursor:start] + "\n")
        pieces.append(_format_lines(expanded, indent, markers))
        # Inline constraints are common after preprocessing. Put them below the
        # last instruction while preserving all constraint expressions verbatim.
        tail = re.match(r"[ \t]*(?=[:)])", source[end:])
        if tail:
            pieces.append("\n" + (indent if separator == ":" else indent[:-4]))
            end += tail.end()
        if guards:
            pieces.append(source[end:semicolon + 1] + "\n" + base_indent + "}")
            end = semicolon + 1
        cursor = end
    return "".join(pieces) + source[cursor:]


# Header preprocessing and command-line interface.

ROOT = Path(__file__).resolve().parents[1]
LINE_MARKER = re.compile(r'^#\s+(\d+)\s+("(?:[^"\\]|\\.)*")(.*)$')
ASM_INCLUDE = re.compile(
    r'^#\s*include\s*["<](?:[^">]*/)?(?:[^">]*_asm|spe_kernel_asm_(?:common|operands))\.h[">]'
)
ASSERT_LOCATION = re.compile(
    r",\s*__builtin_FILE\s*\(\s*\)\s*,\s*__builtin_LINE\s*\(\s*\)"
    r"(?=\s*,\s*(?:__extension__\s+)?__PRETTY_FUNCTION__)"
)
# Preserve the project's declaration spelling before clang-format aligns the parameters.
_DECL_PREFIX = r"^([ \t]*(?:template\s*<[^;{}]*>\s*)?(?:(?:static|constexpr|friend|extern)\s+)*)"
_PROJECT_INLINE = re.compile(_DECL_PREFIX + r"SPINE_FORCE_INLINE\b")
_COMPILER_INLINE = re.compile(
    _DECL_PREFIX + r"(?:__forceinline\b|inline\b(?:\s+__attribute__\s*"
    r"\(\s*\(\s*always_inline\s*\)\s*\))?)"
)


def backend_directory(header):
    for directory in header.parents:
        if directory.parent == ROOT / "src":
            return directory
    return None


def _response_words(text):
    # GNU response files allow backslash to escape any character, even inside either quote.
    word = []
    quote = None
    started = False
    chars = iter(text)
    for char in chars:
        if char == "\\":
            escaped = next(chars, None)
            if escaped is None:
                raise ValueError("unterminated escape")
            word.append(escaped)
        elif quote:
            if char == quote:
                quote = None
            else:
                word.append(char)
        elif char in ("'", '"'):
            quote = char
        elif char.isspace():
            if started:
                yield "".join(word)
            word.clear()
            started = False
            continue
        else:
            word.append(char)
        started = True
    if quote:
        raise ValueError("unterminated quote")
    if started:
        yield "".join(word)


def _response_arguments(args, cwd, parents=()):
    """Expand GCC/Clang GNU-style response files relative to the build directory."""
    for arg in args:
        if not arg.startswith("@") or arg == "@":
            yield arg
            continue
        path = (cwd / arg[1:]).resolve()
        if path in parents:
            raise ValueError(f"recursive compiler response file: {path}")
        try:
            words = list(_response_words(path.read_text()))
        except (OSError, ValueError) as error:
            raise ValueError(f"cannot read compiler response file {path}: {error}") from error
        yield from _response_arguments(words, cwd, (*parents, path))


# These options take a separate value. Joined spellings and standalone semantic flags
# are passed through as written, so the compiler still owns target and language semantics.
_CPP_PAIRED = {
    "-I", "-D", "-U", "-B", "-F", "-x", "-isystem", "-iquote", "-idirafter", "-isysroot",
    "-imacros", "-include", "-iframework", "--sysroot", "-target", "--target", "-resource-dir",
    "--gcc-toolchain", "--gcc-install-dir", "-arch", "-stdlib", "-iprefix", "-iwithprefix",
    "-iwithprefixbefore", "-ivfsoverlay", "-cxx-isystem",
}
_IGNORED_PAIRED = {
    "-o", "-MF", "-MT", "-MQ", "-MJ", "--output", "-dependency-file", "-serialize-diagnostics",
    "--serialize-diagnostics", "-Xassembler", "-Xlinker", "-L", "-l",
}
# Driver actions, unfiltered frontend forwarding, plugins, and options that can write
# auxiliary files or change the structure of -E output cannot be replayed on stdin.
_UNSUPPORTED_PREFIXES = (
    "-X", "-Wp,", "-mllvm", "-mmlir", "-cc1", "-ccc-", "-plugin", "-load", "-fplugin",
    "-specs", "--specs", "-wrapper", "-save-temps", "--save-temps", "-save-stats", "-fdump",
    "-dump", "-aux", "-ftime-trace", "-fopt-info", "-fsave-optimization-record",
    "-foptimization-record", "-fdiagnostics-format=", "-fdiagnostics-add-output",
    "-fdiagnostics-set-output", "-fdiagnostics-file", "-fmodules", "-fmodule-", "-fdeps-",
    "-fimplicit-module", "-include-pch", "-emit-", "--analyze", "-analyze", "--precompile",
    "-print-", "--print-", "--help", "-fstack-usage", "-fcallgraph-info",
)
_UNSUPPORTED_OPTIONS = {
    "-P", "-dM", "-dD", "-dN", "-dU", "-fpreprocessed", "-fdirectives-only",
    "-frewrite-includes", "-fkeep-system-includes", "-fcxx-modules", "-###", "--version",
}


def _entry_command(entry, cwd):
    source = (cwd / entry["file"]).resolve()
    argv = list(entry.get("arguments") or shlex.split(entry["command"]))
    while argv and Path(argv[0]).name in ("ccache", "sccache"):
        argv.pop(0)
    if not argv:
        raise ValueError(f"missing compiler in compile command for {source}")
    compiler = argv[0]
    args = iter(_response_arguments(argv[1:], cwd))
    flags = []
    for arg in args:
        if arg in _IGNORED_PAIRED or arg in _CPP_PAIRED:
            value = next(args, None)
            if value is None:
                raise ValueError(f"missing value for {arg} in compile command for {source}")
            if arg in _CPP_PAIRED:
                flags.extend((arg, value))
        elif arg in {"-c", "-S", "-E", "-M", "-MM", "-MD", "-MMD", "-MP", "-MG", "-pipe",
                     "-fsyntax-only"}:
            continue
        elif arg.startswith(("-o", "-MF", "-MT", "-MQ", "-MJ", "--output=", "-Wa,", "-Wl,",
                             "-L")) or re.fullmatch(r"-Wp,-M(?:MD|D),[^,]+", arg):
            continue
        elif arg == "--":
            if any((cwd / name).resolve() != source for name in args):
                raise ValueError(f"extra compiler inputs after -- in compile command for {source}")
        elif arg in _UNSUPPORTED_OPTIONS or arg.startswith(_UNSUPPORTED_PREFIXES):
            raise ValueError(f"unsupported option {arg!r} in compile command for {source}")
        elif arg.startswith("-l") and arg != "-l":
            continue
        elif arg.startswith("-") and arg != "-":
            flags.append(arg)
        elif (cwd / arg).resolve() != source:
            raise ValueError(f"unexpected compiler input or option value {arg!r} for {source}")
    return compiler, flags, cwd


def build_arguments(database, backend, header):
    """Require the best matching compile entries to agree on the preprocessing context."""
    entries = json.loads(database.read_text())
    if not isinstance(entries, list):
        raise ValueError(f"{database}: expected an array of compile command objects")
    scores = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict) or not all(
            isinstance(entry.get(key), str) and entry[key] for key in ("directory", "file")
        ):
            raise ValueError(f"{database}: entry {index} needs directory and file strings")
        if "arguments" in entry:
            args = entry["arguments"]
            if not (isinstance(args, list) and args and all(isinstance(a, str) for a in args)):
                raise ValueError(f"{database}: entry {index} needs a non-empty arguments array")
        elif not isinstance(entry.get("command"), str) or not entry["command"].strip():
            raise ValueError(f"{database}: entry {index} needs a command or arguments array")
        cwd = (database.parent / entry["directory"]).resolve()
        source = (cwd / entry["file"]).resolve()
        if source.suffix not in (".cc", ".cpp", ".cxx") or (backend and source.parent != backend):
            continue
        scores.append((len(os.path.commonprefix([header.stem, source.stem])), entry, cwd))
    if not scores:
        raise ValueError(f"{database}: no C++ compile entry for {backend or header}")
    highest = max(score for score, _, _ in scores)
    matches = ((entry, cwd) for score, entry, cwd in scores if score == highest)
    first, cwd = next(matches)
    chosen = _entry_command(first, cwd)
    for entry, cwd in matches:
        if _entry_command(entry, cwd) != chosen:
            raise ValueError(
                f"{database}: ambiguous compile flags for {header.name} "
                f"({first.get('output') or first['file']} and "
                f"{entry.get('output') or entry['file']}). "
                "Use --build-dir with a single-configuration compile_commands.json"
            )
    return chosen


def compiler_command(opts, header):
    backend = backend_directory(header)
    database = None
    if opts.build_dir:
        database = opts.build_dir.resolve()
        if database.is_dir():
            database /= "compile_commands.json"
    elif backend:
        databases = sorted(ROOT.glob("build*/compile_commands.json"))
        default = ROOT / "build/compile_commands.json"
        if default in databases:
            database = default
        elif len(databases) == 1:
            database = databases[0]
        elif len(databases) > 1:
            raise ValueError("multiple compilation databases found, select one with --build-dir")

    if database:
        compiler, flags, cwd = build_arguments(database, backend, header)
    else:
        flags, cwd = ["-std=c++17"], Path.cwd()
        toolchain = os.environ.get("RISCV_ROOT_PATH")
        compiler = opts.cxx or os.environ.get("CXX") or (
            str(Path(toolchain) / "bin/riscv64-unknown-linux-gnu-g++") if toolchain else "c++")
        if backend and ("riscv" in compiler or os.uname().machine.startswith("riscv")):
            flags.extend(["-march=rv64gcv_zfh_zvfh_zba", "-mabi=lp64d"])
        for inc in [ROOT / "src", ROOT / "inc", ROOT / "utils"]:
            flags.extend(["-I", str(inc)])
        if backend:
            for inc in (backend, backend / "micro-kernel", backend / "inner-kernel"):
                flags.extend(["-I", str(inc)])
        if backend and not toolchain and not opts.cxx and not os.environ.get("CXX"):
            if not os.uname().machine.startswith("riscv"):
                raise ValueError(
                    "select the target compiler with --cxx, RISCV_ROOT_PATH or --build-dir"
                )

    for inc in opts.include:
        flags.extend(["-I", str(inc.resolve())])
    flags.extend("-D" + item for item in opts.define)
    flags.extend(opts.cxxflag)
    return [opts.cxx or compiler, *flags, "-E", "-C", "-dI", "-x", "c++", "-"], cwd


def run(command, input_text, cwd=None):
    result = subprocess.run(command, input=input_text, text=True, capture_output=True, cwd=cwd)
    if result.returncode:
        raise ValueError(result.stderr.strip() or f"{command[0]} exited with {result.returncode}")
    return result.stdout


def preprocess(opts, header):
    command, cwd = compiler_command(opts, header)
    try:
        result = run(command, f'#include "{header}"\n', cwd)
    except ValueError as error:
        raise ValueError(
            f"{error}\nCheck --build-dir, -I and the target compiler flags."
        ) from error
    # -dI preserves the active includes. Keep declarations in their original
    # headers and discard the assembler-only includes whose contents we expanded.
    selected = []
    active = False
    filename = str(header)
    line_number = 0
    assert_line = None
    asm_include = None
    include_body = None
    original = header.read_text(encoding="utf-8")
    inline_declarations = {
        n for n, line in enumerate(original.splitlines(), 1) if _PROJECT_INLINE.match(line)
    }
    if re.search(r"^\s*#\s*(?:define|undef)\s+SPINE_FORCE_INLINE\b", original, re.M):
        # A definition private to the input header is consumed by preprocessing.
        inline_declarations.clear()
    for line in result.splitlines():
        if marker := LINE_MARKER.match(line):
            is_root = json.loads(marker[2]) == filename
            if is_root and include_body is not None:
                # A mixed *_asm.h may also supply C++ types. Only omit its
                # include when the entire included subtree emitted no code.
                body = re.sub(r"/\*.*?\*/|//[^\n]*", "", "\n".join(include_body), flags=re.S)
                if not body.strip():
                    selected[asm_include] = ""
                include_body, asm_include = None, None
            elif active and not is_root and asm_include is not None and "1" in marker[3].split():
                include_body = []
            active = is_root
            line_number = int(marker[1])
            continue
        if active:
            if line_number in inline_declarations:
                # Use the preprocessor's source location to distinguish a project
                # annotation from a native inline declaration with the same expansion.
                line = _COMPILER_INLINE.sub(r"\g<1>SPINE_FORCE_INLINE", line, count=1)
            if line.strip():
                asm_include = len(selected) if ASM_INCLUDE.match(line) else None
            if "__assert_fail (" in line or "__assert_fail(" in line:
                assert_line = line_number
            if line_number == assert_line:
                # glibc defers these two values to the C++ compiler. Capture the
                # original assertion site before expanding the header vertically.
                location = f", {json.dumps(filename, ensure_ascii=False)}, {line_number}"
                line = ASSERT_LOCATION.sub(lambda _: location, line)
            if line.startswith("#include"):
                line = line.removesuffix(" /* clang -E -dI */")
            selected.append(line)
        elif include_body is not None and line.strip() and not line.startswith("#include"):
            include_body.append(line)
        line_number += 1
    source = "\n".join(selected).strip()
    if not source:
        raise ValueError(f"{header}: no active header content under this compiler configuration")
    # The preprocessor consumed the include guard. Keep the emitted file safe
    # to include twice without reintroducing a preprocessor macro.
    leading = re.match(r'(?://[^\n]*\n)*', source).end()
    return source[:leading] + "\n#pragma once\n\n" + source[leading:].lstrip() + "\n"


def parse_operand_values(specs):
    """Parse --define-operand bindings and reject conflicting values."""
    values = {}
    for spec in specs:
        name, sep, raw_value = spec.partition("=")
        if not sep or not re.fullmatch(r"[A-Za-z_]\w*", name, re.ASCII):
            raise ValueError(f"invalid --define-operand {spec!r}, expected NAME=INTEGER")
        try:
            value = int(raw_value, 0)
        except ValueError as error:
            raise ValueError(f"invalid integer in --define-operand {spec!r}") from error
        if name in values and values[name] != value:
            raise ValueError(f"conflicting --define-operand values for {name!r}")
        values[name] = value
    return values


def write_header(output, header, contents):
    """Replace the output only after the entire expanded header has been written."""
    tmp = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=output.parent, delete=False
    )
    temp_path = Path(tmp.name)
    try:
        with tmp:
            tmp.write(contents)
        temp_path.chmod((output if output.exists() else header).stat().st_mode & 0o666)
        os.replace(temp_path, output)
    finally:
        temp_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Requires Python 3.10+, GCC or Clang for the target, and clang-format.\n"
            "For CMake builds, enable CMAKE_EXPORT_COMPILE_COMMANDS. If matching entries\n"
            "use different flags, select a single configuration with -p.\n"
            "Retained includes must see the same macro definitions when compiled.\n\n"
            "Example (from the repository root):\n"
            "  scripts/expand_inner_kernel.py -p build "
            "src/rvv/inner-kernel/spe_mmt4d_transb_inner_kernel.h"
        ),
    )
    parser.add_argument("header", type=Path, help="inner kernel header to expand")
    parser.add_argument(
        "-o", "--output", help="destination (default: HEADER.expanded.h), or - for stdout"
    )
    parser.add_argument(
        "-p", "--build-dir", type=Path, help="CMake build directory or compile_commands.json"
    )
    parser.add_argument(
        "-I", dest="include", action="append", default=[], type=Path, metavar="DIR",
        help="additional preprocessor include directory (repeatable)",
    )
    parser.add_argument(
        "-D", dest="define", action="append", default=[], metavar="NAME[=VALUE]",
        help="define a C++ preprocessor macro (repeatable)",
    )
    parser.add_argument("--cxx", help="GCC or Clang C++ preprocessor executable")
    parser.add_argument(
        "--cxxflag", action="append", default=[],
        help="additional compiler flag, e.g. --cxxflag=-march=rv64gcv (repeatable)",
    )
    parser.add_argument(
        "--define-operand", action="append", default=[], metavar="NAME=INTEGER",
        help="specialize an assembly-time decision using the immediate %%[NAME] (repeatable)",
    )
    opts = parser.parse_args()
    try:
        header = opts.header.resolve(strict=True)
        output = Path(opts.output) if opts.output else header.with_suffix(".expanded.h")
        if opts.output == "-":
            output = None
        if output and output.exists() and output.samefile(header):
            raise ValueError("input and output must be different files")
        constants = parse_operand_values(opts.define_operand)
        source = preprocess(opts, header)
        formatter = shutil.which("clang-format")
        if not formatter:
            raise ValueError("clang-format is required to format the expanded C++ header")
        source = run(
            [formatter, "--sort-includes=false", f"--style=file:{ROOT / '.clang-format'}",
             f"--assume-filename={header}"],
            source,
        )
        expanded = format_inline_asm(source, constants)
        if constants:
            values = ", ".join(f"{name}={value}" for name, value in sorted(constants.items()))
            expanded = expanded.replace(
                "#pragma once\n", f"#pragma once\n\n// Assembly-time operands: {values}\n", 1
            )
        if output is None:
            sys.stdout.write(expanded)
        else:
            write_header(output, header, expanded)
            print(output)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
