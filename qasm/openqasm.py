"""
openqasm.py
-------------
A from-scratch OpenQASM 3.0 parser and exporter (OpenQASM 2.0 programs are accepted
too), so circuits written for Qiskit / Cirq / Braket exports run on this engine.

    from qasm import loads, dumps, run_qasm
    qc = loads(open("circuit.qasm").read())          # -> core_engine.circuit.QuantumCircuit
    print(dumps(qc))                                   # OpenQASM 3.0 text
    run_qasm(text, shots=1000)                         # counts keyed like Qiskit (c[n-1]..c[0])

Supported
  * OPENQASM 2.0 / 3 / 3.0 header, include "stdgates.inc" / "qelib1.inc"
  * qubit / qubit[n] / qreg, bit / bit[n] / creg, const / int / uint / float / angle / bool
    variables and `input` parameters (bound with loads(text, params={...}))
  * the full stdgates set: p x y z h s sdg t tdg sx sxdg rx ry rz u u1 u2 u3 id
    cx cy cz ch cp cu1 crx cry crz cu cu3 swap ccx cswap  (+ rzz rxx ryy iswap)
  * user `gate name(params) qubits { ... }` definitions (inlined), nested calls
  * gate modifiers  inv @, pow(k) @, ctrl @, negctrl @  (see limits below)
  * register broadcasting (`h q;`, `cx a, b;`), slices q[0:2], sets q[{0,2}]
  * `for` loops over ranges/sets, constant expressions (+ - * / % ** sin cos ... pi)
  * measure -> mapping to classical bits, barrier, gphase (ignored)
  * v3.3 DYNAMIC CIRCUITS: mid-circuit measurement (`measure q[0] -> c[0];`, `c[0] = measure q[0];`), `reset`
    after gates, classical feed-forward `if (c[0] == 1) x q[1];` / `if (c == 3) { ... } else { ... }`
    (QASM 2 `if(c==1) x q[1];` too) with conditions built from ==, !=, <, <=, >, >=, &&, ||, !, &, |, ^ over
    classical bits and registers.  Executed on the statevector (exact branching / Monte Carlo) and MPS backends
    (core_engine/dynamic.py).  Programs without such constructs still take the old unitary + terminal-measure path.
  * export: dumps() / QuantumCircuit.to_qasm3() and dumps_qasm2() / to_qasm2() for circuits built through the API

Not supported (raises QasmUnsupported with a clear message, never silently wrong)
  * `while` loops, `switch`, subroutines (`def`), arrays, timing (`delay`, `box`), pulse (`defcal`)
  * ctrl@ with >1 control except on x and z (Toffoli/CCZ); ctrl@ on user gates
Global phase is not tracked by the engine (irrelevant for measurement statistics).
NumPy only.
"""
import math
import re

import numpy as np

from core_engine.circuit import QuantumCircuit
from core_engine.custom_gates import (
    gate_H, gate_X, gate_Y, gate_Z, gate_S, gate_S_dag, gate_T, gate_T_dag, gate_SX,
    gate_RX, gate_RY, gate_RZ, gate_P, gate_U3,
)

MAX_QUBITS = 500
MAX_OPS = 200_000


class QasmError(ValueError):
    """Syntax or semantic error in an OpenQASM program."""


class QasmUnsupported(QasmError):
    """Valid OpenQASM that this engine does not support (yet)."""


# ===========================================================================
# Lexer
# ===========================================================================
_TOKEN_RE = re.compile(r"""
    (?P<ws>\s+)
  | (?P<lc>//[^\n]*)
  | (?P<bc>/\*.*?\*/)
  | (?P<str>"[^"\n]*"|'[^'\n]*')
  | (?P<num>(?:0[xX][0-9a-fA-F]+|0[bB][01]+|(?:\d[\d_]*\.?[\d_]*|\.\d[\d_]*)(?:[eE][+-]?\d+)?)(?:im)?)
  | (?P<id>[A-Za-z_\u03c0\u03c4\u2107][A-Za-z_0-9\u03c0\u03c4\u2107]*|\$\d+)
  | (?P<op>->|\*\*|==|!=|<=|>=|&&|\|\||<<|>>|[-+*/%^&|~!<>=@(){}\[\],;:.])
""", re.X | re.S)


def _tokenize(text):
    pos, out, line = 0, [], 1
    while pos < len(text):
        m = _TOKEN_RE.match(text, pos)
        if not m:
            raise QasmError(f"line {line}: unexpected character {text[pos]!r}")
        kind = m.lastgroup
        tok = m.group()
        if kind in ("ws", "lc", "bc"):
            line += tok.count("\n")
        else:
            out.append((kind, tok, line))
        pos = m.end()
    out.append(("eof", "", line))
    return out


# ===========================================================================
# Parser -> AST (tuples)
# ===========================================================================
class _Parser:
    def __init__(self, text):
        self.t = _tokenize(text)
        self.i = 0

    # -- helpers --
    def peek(self, k=0):
        return self.t[min(self.i + k, len(self.t) - 1)]

    def next(self):
        tok = self.t[self.i]
        self.i += 1
        return tok

    def at(self, val, k=0):
        return self.peek(k)[1] == val and self.peek(k)[0] != "str"

    def accept(self, val):
        if self.at(val):
            self.i += 1
            return True
        return False

    def expect(self, val):
        tok = self.next()
        if tok[1] != val:
            raise QasmError(f"line {tok[2]}: expected '{val}' but found '{tok[1] or 'end of file'}'")
        return tok

    def ident(self):
        tok = self.next()
        if tok[0] != "id":
            raise QasmError(f"line {tok[2]}: expected an identifier, found '{tok[1] or 'end of file'}'")
        return tok[1]

    def err(self, msg):
        raise QasmError(f"line {self.peek()[2]}: {msg}")

    # -- program --
    def program(self):
        stmts, version = [], 3
        if self.peek()[1] == "OPENQASM":
            self.next()
            v = self.next()[1]
            version = 2 if v.startswith("2") else 3
            self.expect(";")
        while self.peek()[0] != "eof":
            s = self.statement()
            if s is not None:
                stmts.append(s)
        return version, stmts

    def block(self):
        self.expect("{")
        out = []
        while not self.at("}"):
            if self.peek()[0] == "eof":
                self.err("unterminated '{'")
            s = self.statement()
            if s is not None:
                out.append(s)
        self.expect("}")
        return out

    def body_or_stmt(self):
        if self.at("{"):
            return self.block()
        s = self.statement()
        return [s] if s is not None else []

    _TYPES = {"int", "uint", "float", "angle", "bool", "bit", "complex", "duration", "stretch"}

    def statement(self):
        kind, val, line = self.peek()
        if kind == "op" and val == ";":
            self.next()
            return None
        if val == "include" and kind == "id":
            self.next()
            self.next()
            self.expect(";")
            return None
        if val in ("qubit", "qreg"):
            return self.qubit_decl()
        if val in ("bit", "creg") and not (self.peek(1)[1] in ("=",)):
            return self.bit_decl()
        if val in ("const", "input", "output") or val in self._TYPES:
            return self.classical_decl()
        if val == "gate":
            return self.gate_def()
        if val == "for":
            return self.for_loop()
        if val == "measure":
            return self.measure_stmt(None)
        if val == "barrier":
            while not self.at(";"):
                self.next()
            self.expect(";")
            return None
        if val == "reset":
            self.next()
            q = self.operand()
            self.expect(";")
            return ("reset", q, line)
        if val == "if" and kind == "id":
            return self.if_stmt()
        if val in ("while", "def", "box", "delay", "defcal", "cal", "defcalgrammar", "switch", "extern"):
            raise QasmUnsupported(f"line {line}: '{val}' (classical control / subroutines / timing) is not supported")
        if val == "gphase":
            self.next()
            if self.accept("("):
                self.expr()
                self.expect(")")
            while not self.at(";"):
                self.next()
            self.expect(";")
            return None
        if kind == "id":
            # `c = measure q;`  or  gate call (with optional modifiers)
            if self.at("=", 1) and self.at("measure", 2):
                name = self.ident()
                self.expect("=")
                return self.measure_stmt(("whole", name))
            if self.at("[", 1):
                # c[i] = measure q[j];  -- look ahead for '=' after the closing ']'
                j, depth = self.i + 1, 0
                while True:
                    if self.t[j][1] == "[":
                        depth += 1
                    elif self.t[j][1] == "]":
                        depth -= 1
                        if depth == 0:
                            break
                    j += 1
                if self.t[j + 1][1] == "=" and self.t[j + 2][1] == "measure":
                    target = self.operand()
                    self.expect("=")
                    return self.measure_stmt(("op", target))
            return self.gate_call()
        self.err(f"unexpected '{val}'")

    def if_stmt(self):
        line = self.next()[2]
        self.expect("(")
        cond = self.expr()
        self.expect(")")
        then = self.body_or_stmt()
        other = []
        if self.peek()[0] == "id" and self.peek()[1] == "else":
            self.next()
            other = self.body_or_stmt()
        return ("if", cond, then, other, line)

    # -- declarations --
    def designator(self):
        if self.accept("["):
            e = self.expr()
            self.expect("]")
            return e
        return None

    def qubit_decl(self):
        kw = self.next()[1]
        size = None
        if kw == "qubit":
            size = self.designator()
            name = self.ident()
        else:
            name = self.ident()
            size = self.designator()
        self.expect(";")
        return ("qubit", name, size)

    def bit_decl(self):
        kw = self.next()[1]
        if kw == "bit":
            size = self.designator()
            name = self.ident()
        else:
            name = self.ident()
            size = self.designator()
        if self.accept("="):
            if self.at("measure"):
                return self.measure_stmt(("decl", name, size))
            self.expr()
            self.expect(";")
            return ("bit", name, size)
        self.expect(";")
        return ("bit", name, size)

    def classical_decl(self):
        qual = None
        if self.peek()[1] in ("const", "input", "output"):
            qual = self.next()[1]
        ty = self.next()[1]
        if ty == "bit":                                    # `const bit`? treat as bit decl
            size = self.designator()
            name = self.ident()
            self.expect(";")
            return ("bit", name, size)
        self.designator()                                  # width, ignored
        name = self.ident()
        init = None
        if self.accept("="):
            if self.at("measure"):
                self.err("measurement into a classical variable of this type is unsupported")
            init = self.expr()
        self.expect(";")
        return ("var", name, init, ty, qual)

    def gate_def(self):
        self.expect("gate")
        name = self.ident()
        params = []
        if self.accept("("):
            while not self.at(")"):
                params.append(self.ident())
                if not self.accept(","):
                    break
            self.expect(")")
        qargs = [self.ident()]
        while self.accept(","):
            qargs.append(self.ident())
        body = self.block()
        return ("gatedef", name, params, qargs, body)

    def for_loop(self):
        line = self.next()[2]
        if self.peek()[1] in self._TYPES:
            self.next()
            self.designator()
        var = self.ident()
        self.expect("in")
        if self.at("{"):
            self.next()
            items = [self.expr()]
            while self.accept(","):
                items.append(self.expr())
            self.expect("}")
            spec = ("set", items)
        else:
            self.expect("[")
            a = self.expr()
            self.expect(":")
            b = self.expr()
            c = None
            if self.accept(":"):
                c = self.expr()
            self.expect("]")
            spec = ("range", a, b, c) if c is not None else ("range", a, None, b)  # a:b  or a:step:c
            if c is not None:
                spec = ("range", a, b, c)                  # start:step:stop
            else:
                spec = ("range", a, None, b)               # start:stop
        body = self.body_or_stmt()
        return ("for", var, spec, body, line)

    def measure_stmt(self, target):
        line = self.expect("measure")[2]
        q = self.operand()
        dest = None
        if self.accept("->"):
            dest = self.operand()
        self.expect(";")
        if target is None:
            return ("measure", q, dest, line)
        if target[0] == "whole":
            return ("measure", q, ("id", target[1]), line)
        if target[0] == "op":
            return ("measure", q, target[1], line)
        _, name, size = target                             # bit[n] c = measure q;
        return ("measure_decl", name, size, q, line)

    # -- operands & gate calls --
    def operand(self):
        name = self.ident()
        if self.accept("["):
            sel = self.selector()
            self.expect("]")
            return ("idx", name, sel)
        return ("id", name)

    def selector(self):
        if self.at("{"):
            self.next()
            items = [self.expr()]
            while self.accept(","):
                items.append(self.expr())
            self.expect("}")
            return ("set", items)
        a = self.expr() if not self.at(":") else None
        if self.accept(":"):
            b = self.expr() if not (self.at("]") or self.at(":")) else None
            c = None
            if self.accept(":"):
                c = self.expr() if not self.at("]") else None
            if c is not None:
                return ("slice", a, b, c)                   # start:step:stop
            return ("slice", a, None, b)                    # start:stop
        return ("one", a)

    def gate_call(self):
        line = self.peek()[2]
        mods = []
        while self.peek()[1] in ("inv", "pow", "ctrl", "negctrl") and (
                self.at("@", 1) or self.at("(", 1)):
            m = self.next()[1]
            arg = None
            if self.accept("("):
                arg = self.expr()
                self.expect(")")
            self.expect("@")
            mods.append((m, arg))
        name = self.ident()
        params = []
        if self.accept("("):
            while not self.at(")"):
                params.append(self.expr())
                if not self.accept(","):
                    break
            self.expect(")")
        ops = [self.operand()]
        while self.accept(","):
            ops.append(self.operand())
        self.expect(";")
        return ("call", mods, name, params, ops, line)

    # -- expressions (precedence climbing) --
    _BIN = [("||",), ("&&",), ("|",), ("^",), ("&",), ("==", "!="), ("<", ">", "<=", ">="),
            ("<<", ">>"), ("+", "-"), ("*", "/", "%"), ("**",)]

    def expr(self, level=0):
        if level == len(self._BIN):
            return self.unary()
        left = self.expr(level + 1)
        ops = self._BIN[level]
        while self.peek()[0] == "op" and self.peek()[1] in ops:
            op = self.next()[1]
            right = self.expr(level if op == "**" else level + 1)
            left = ("bin", op, left, right)
            if op == "**":
                break
        return left

    def unary(self):
        if self.peek()[0] == "op" and self.peek()[1] in ("-", "+", "~", "!"):
            op = self.next()[1]
            return ("un", op, self.unary())
        return self.primary()

    def primary(self):
        kind, val, line = self.next()
        if kind == "num":
            v = val.replace("_", "")
            if v.endswith("im"):
                raise QasmUnsupported(f"line {line}: complex literals are not supported")
            if v[:2].lower() in ("0x", "0b"):
                return ("num", float(int(v, 0)))
            return ("num", float(v))
        if kind == "id":
            if val in ("true", "false"):
                return ("num", 1.0 if val == "true" else 0.0)
            if self.at("("):
                self.next()
                args = []
                while not self.at(")"):
                    args.append(self.expr())
                    if not self.accept(","):
                        break
                self.expect(")")
                return ("fn", val, args)
            if self.at("["):                                   # classical bit index  c[i]
                self.next()
                idx = self.expr()
                self.expect("]")
                return ("idx", val, idx)
            return ("var", val)
        if kind == "op" and val == "(":
            e = self.expr()
            self.expect(")")
            return e
        raise QasmError(f"line {line}: unexpected '{val or 'end of file'}' in expression")


# ===========================================================================
# Expression evaluation
# ===========================================================================
_CONSTS = {"pi": math.pi, "\u03c0": math.pi, "tau": 2 * math.pi, "\u03c4": 2 * math.pi,
           "euler": math.e, "\u2107": math.e}
_FUNCS = {"sin": math.sin, "cos": math.cos, "tan": math.tan, "exp": math.exp, "ln": math.log,
          "log": math.log, "sqrt": math.sqrt, "arcsin": math.asin, "arccos": math.acos,
          "arctan": math.atan, "asin": math.asin, "acos": math.acos, "atan": math.atan,
          "floor": math.floor, "ceiling": math.ceil, "ceil": math.ceil, "abs": abs,
          "int": lambda x: float(int(x)), "uint": lambda x: float(int(x)), "float": float,
          "angle": float, "bool": lambda x: float(bool(x)), "mod": math.fmod,
          "pow": math.pow, "sinh": math.sinh, "cosh": math.cosh, "tanh": math.tanh}


def _shift(b):
    if not 0 <= b <= 1024:                       # 1 << 1e18 would allocate until the process dies
        raise QasmError("shift amount must be between 0 and 1024")
    return int(b)


def _bounded_range(start, stop, step, limit, what):
    """Inclusive OpenQASM range, size-checked BEFORE it is materialised."""
    r = range(start, stop + (1 if step > 0 else -1), step)
    if max(0, (r.stop - r.start + step - (1 if step > 0 else -1)) // step) > limit:
        raise QasmError(f"{what} has more than {limit} elements")
    return list(r)


def _eval(e, env, line=None):
    k = e[0]
    if k == "num":
        return e[1]
    if k == "var":
        n = e[1]
        if n in env:
            return env[n]
        if n in _CONSTS:
            return _CONSTS[n]
        raise QasmError(f"unknown identifier '{n}' in expression")
    if k == "un":
        v = _eval(e[2], env)
        return {"-": -v, "+": v, "~": float(~int(v)), "!": float(not v)}[e[1]]
    if k == "bin":
        a, b = _eval(e[2], env), _eval(e[3], env)
        op = e[1]
        try:
            return {
                "+": lambda: a + b, "-": lambda: a - b, "*": lambda: a * b, "/": lambda: a / b,
                "%": lambda: math.fmod(a, b), "**": lambda: a ** b,
                "==": lambda: float(a == b), "!=": lambda: float(a != b), "<": lambda: float(a < b),
                ">": lambda: float(a > b), "<=": lambda: float(a <= b), ">=": lambda: float(a >= b),
                "&&": lambda: float(bool(a) and bool(b)), "||": lambda: float(bool(a) or bool(b)),
                "&": lambda: float(int(a) & int(b)), "|": lambda: float(int(a) | int(b)),
                "^": lambda: float(int(a) ^ int(b)), "<<": lambda: float(int(a) << _shift(b)),
                ">>": lambda: float(int(a) >> _shift(b)),
            }[op]()
        except ZeroDivisionError:
            raise QasmError("division by zero in expression")
    if k == "fn":
        f = _FUNCS.get(e[1])
        if f is None:
            raise QasmUnsupported(f"function '{e[1]}' is not supported")
        try:
            return float(f(*[_eval(a, env) for a in e[2]]))
        except (ValueError, TypeError) as ex:
            raise QasmError(f"bad call {e[1]}(...): {ex}")
    raise QasmError("bad expression")


def _eval_int(e, env, what="index"):
    v = _eval(e, env)
    if abs(v - round(v)) > 1e-9:
        raise QasmError(f"{what} must be an integer, got {v}")
    return int(round(v))


# ===========================================================================
# Gate library: every gate -> primitives understood by QuantumCircuit
# primitive = (engine_gate_name, qubits tuple, params tuple)
# ===========================================================================
PI = math.pi
# name -> (n_params, n_qubits)
STD_GATES = {
    "id": (0, 1), "x": (0, 1), "y": (0, 1), "z": (0, 1), "h": (0, 1), "s": (0, 1), "sdg": (0, 1),
    "t": (0, 1), "tdg": (0, 1), "sx": (0, 1), "sxdg": (0, 1), "p": (1, 1), "phase": (1, 1),
    "rx": (1, 1), "ry": (1, 1), "rz": (1, 1), "u1": (1, 1), "u2": (2, 1), "u3": (3, 1), "u": (3, 1),
    "U": (3, 1),
    "cx": (0, 2), "CX": (0, 2), "cnot": (0, 2), "cy": (0, 2), "cz": (0, 2), "ch": (0, 2),
    "cp": (1, 2), "cphase": (1, 2), "cu1": (1, 2), "crx": (1, 2), "cry": (1, 2), "crz": (1, 2),
    "cu": (4, 2), "cu3": (3, 2), "swap": (0, 2), "iswap": (0, 2), "rzz": (1, 2), "rxx": (1, 2),
    "ryy": (1, 2), "ccx": (0, 3), "cswap": (0, 3), "ccz": (0, 3),
}
# single-qubit matrix of every 1q stdgate (used by ctrl@ and for the controlled-U decomposition)
_M1 = {
    "id": lambda p: np.eye(2, dtype=complex), "x": lambda p: gate_X(), "y": lambda p: gate_Y(),
    "z": lambda p: gate_Z(), "h": lambda p: gate_H(), "s": lambda p: gate_S(),
    "sdg": lambda p: gate_S_dag(), "t": lambda p: gate_T(), "tdg": lambda p: gate_T_dag(),
    "sx": lambda p: gate_SX(), "sxdg": lambda p: gate_SX().conj().T,
    "p": lambda p: gate_P(p[0]), "phase": lambda p: gate_P(p[0]), "u1": lambda p: gate_P(p[0]),
    "rx": lambda p: gate_RX(p[0]), "ry": lambda p: gate_RY(p[0]), "rz": lambda p: gate_RZ(p[0]),
    "u2": lambda p: gate_U3(PI / 2, p[0], p[1]),
    "u3": lambda p: gate_U3(*p), "u": lambda p: gate_U3(*p), "U": lambda p: gate_U3(*p),
}


def _zyz(U):
    """U = e^{i alpha} Rz(beta) Ry(gamma) Rz(delta)."""
    det = np.linalg.det(U)
    alpha = np.angle(det) / 2
    V = U * np.exp(-1j * alpha)                        # SU(2)
    gamma = 2 * math.atan2(abs(V[1, 0]), abs(V[0, 0]))
    if abs(V[0, 0]) < 1e-12:
        beta_plus_delta = 0.0
        beta_minus_delta = 2 * np.angle(V[1, 0])
    elif abs(V[1, 0]) < 1e-12:
        beta_plus_delta = -2 * np.angle(V[0, 0])
        beta_minus_delta = 0.0
    else:
        beta_plus_delta = -2 * np.angle(V[0, 0])
        beta_minus_delta = 2 * np.angle(V[1, 0])
    beta = (beta_plus_delta + beta_minus_delta) / 2
    delta = (beta_plus_delta - beta_minus_delta) / 2
    return alpha, beta, gamma, delta


def _controlled_1q(U, c, t):
    """Exact (global phase included) controlled-U for any 1-qubit unitary, using rz/ry/cnot/p."""
    alpha, beta, gamma, delta = _zyz(U)
    ops = []
    if abs((delta - beta) / 2) > 1e-14:
        ops.append(("rz", (t,), ((delta - beta) / 2,)))          # C
    ops.append(("cnot", (c, t), ()))
    if abs((delta + beta) / 2) > 1e-14:
        ops.append(("rz", (t,), (-(delta + beta) / 2,)))         # B = Ry(-g/2) Rz(-(d+b)/2)
    if abs(gamma) > 1e-14:
        ops.append(("ry", (t,), (-gamma / 2,)))
    ops.append(("cnot", (c, t), ()))
    if abs(gamma) > 1e-14:
        ops.append(("ry", (t,), (gamma / 2,)))                   # A = Rz(b) Ry(g/2)
    if abs(beta) > 1e-14:
        ops.append(("rz", (t,), (beta,)))
    if abs(alpha) > 1e-14:
        ops.append(("p", (c,), (alpha,)))
    return ops


def _std(name, p, q):
    """Primitives for a standard gate call; raises KeyError if `name` is not a stdgate."""
    a = q[0]
    if name == "id":
        return []
    if name in ("x", "y", "z", "h", "s", "sdg", "t", "tdg", "sx"):
        return [(name, (a,), ())]
    if name == "sxdg":
        return [("sx", (a,), ())] * 3
    if name in ("p", "phase", "u1"):
        return [("p", (a,), (p[0],))]
    if name in ("rx", "ry", "rz"):
        return [(name, (a,), (p[0],))]
    if name == "u2":
        return [("u3", (a,), (PI / 2, p[0], p[1]))]
    if name in ("u3", "u", "U"):
        return [("u3", (a,), tuple(p))]
    b = q[1] if len(q) > 1 else None
    if name in ("cx", "CX", "cnot"):
        return [("cnot", (a, b), ())]
    if name == "cz":
        return [("cz", (a, b), ())]
    if name == "swap":
        return [("swap", (a, b), ())]
    if name == "iswap":
        return [("iswap", (a, b), ())]
    if name in ("cp", "cphase", "cu1"):
        return [("cphase", (a, b), (p[0],))]
    if name == "cy":
        return [("sdg", (b,), ()), ("cnot", (a, b), ()), ("s", (b,), ())]
    if name == "ch":
        return [("ry", (b,), (-PI / 4,)), ("cz", (a, b), ()), ("ry", (b,), (PI / 4,))]
    if name == "crz":
        return [("rz", (b,), (p[0] / 2,)), ("cnot", (a, b), ()), ("rz", (b,), (-p[0] / 2,)), ("cnot", (a, b), ())]
    if name in ("crx", "cry"):
        return _controlled_1q(_M1[name[1:]](p), a, b)
    if name == "cu":
        th, ph, lam, gam = p
        return _controlled_1q(np.exp(1j * gam) * gate_U3(th, ph, lam), a, b)
    if name == "cu3":
        return _controlled_1q(gate_U3(*p), a, b)
    if name == "rzz":
        return [("cnot", (a, b), ()), ("rz", (b,), (p[0],)), ("cnot", (a, b), ())]
    if name == "rxx":
        return [("h", (a,), ()), ("h", (b,), ()), ("cnot", (a, b), ()), ("rz", (b,), (p[0],)),
                ("cnot", (a, b), ()), ("h", (a,), ()), ("h", (b,), ())]
    if name == "ryy":
        return [("rx", (a,), (PI / 2,)), ("rx", (b,), (PI / 2,)), ("cnot", (a, b), ()),
                ("rz", (b,), (p[0],)), ("cnot", (a, b), ()), ("rx", (a,), (-PI / 2,)), ("rx", (b,), (-PI / 2,))]
    c = q[2] if len(q) > 2 else None
    if name == "ccx":
        return [("ccx", (a, b, c), ())]
    if name == "ccz":
        return [("h", (c,), ()), ("ccx", (a, b, c), ()), ("h", (c,), ())]
    if name == "cswap":
        return [("cnot", (c, b), ()), ("ccx", (a, b, c), ()), ("cnot", (c, b), ())]
    raise KeyError(name)


_SELF_INV = {"h", "x", "y", "z", "cnot", "cz", "swap"}
_INV_NAME = {"s": "sdg", "sdg": "s", "t": "tdg", "tdg": "t"}


def _invert(prims):
    out = []
    for name, q, p in reversed(prims):
        if name in _SELF_INV or name == "ccx":
            out.append((name, q, p))
        elif name in _INV_NAME:
            out.append((_INV_NAME[name], q, p))
        elif name in ("rx", "ry", "rz", "p", "cphase"):
            out.append((name, q, (-p[0],)))
        elif name == "u3":
            out.append(("u3", q, (-p[0], -p[2], -p[1])))
        elif name == "sx":
            out += [("sx", q, ())] * 3
        elif name == "iswap":
            out += [("iswap", q, ())] * 3
        else:
            raise QasmUnsupported(f"cannot invert primitive '{name}'")
    return out


# ===========================================================================
# Interpreter
# ===========================================================================
class QasmProgram:
    """Result of parse(): the unitary circuit plus classical-bit bookkeeping."""

    def __init__(self):
        self.circuit = None
        self.qregs = {}          # name -> (offset, size)
        self.cregs = {}          # name -> (offset, size) in classical-bit numbering
        self.n_clbits = 0
        self.measurements = []   # list of (qubit, clbit) in program order
        self.version = 3
        self.dynamic = False

    def counts_from_qubit_counts(self, counts):
        """Convert engine counts (qubit 0 first) to Qiskit-style classical-register counts
        (highest classical bit first). With no measurements every qubit is read out."""
        n = self.circuit.n_qubits
        if not self.measurements:
            return {k[::-1]: v for k, v in counts.items()}   # c[n-1]..c[0] with c[i] = qubit i
        out = {}
        for key, v in counts.items():
            bits = ["0"] * self.n_clbits
            for q, cb in self.measurements:
                bits[cb] = key[q]
            s = "".join(reversed(bits))
            out[s] = out.get(s, 0) + v
        return out


class _Interp:
    MAX_DEPTH = 50

    def __init__(self, params):
        self.env = {}
        self.params = params or {}
        self.gates = {}            # user gate defs
        self.prog = QasmProgram()
        self.nq = 0
        self.ops = []
        self.touched = set()       # qubits that already had a gate
        self.measured = set()
        self.dynamic = False       # True once mid-circuit measure / reset / if / gate-after-measure is seen
        self.loop_budget = 10_000_000

    # -- registers --
    def declare_qubit(self, name, size):
        if name in self.prog.qregs:
            raise QasmError(f"qubit register '{name}' declared twice")
        n = 1 if size is None else _eval_int(size, self.env, "register size")
        if n < 1:
            raise QasmError("register size must be >= 1")
        if self.nq + n > MAX_QUBITS:
            raise QasmError(f"too many qubits (limit {MAX_QUBITS})")
        self.prog.qregs[name] = (self.nq, n, size is None)
        self.nq += n

    def declare_bit(self, name, size):
        n = 1 if size is None else _eval_int(size, self.env, "register size")
        if n < 1 or self.prog.n_clbits + n > MAX_OPS:
            raise QasmError(f"classical register size must be 1..{MAX_OPS} bits in total")
        self.prog.cregs[name] = (self.prog.n_clbits, n, size is None)
        self.prog.n_clbits += n

    def resolve(self, operand, regs, local=None):
        """operand -> list of absolute indices (qubits or clbits)."""
        if local is not None and operand[0] == "id" and operand[1] in local:
            return [local[operand[1]]]
        name = operand[1]
        if name not in regs:
            raise QasmError(f"undeclared register '{name}'")
        off, size, scalar = regs[name]
        if operand[0] == "id":
            return list(range(off, off + size))
        sel = operand[2]
        if sel[0] == "one":
            i = _eval_int(sel[1], self.env)
            if i < 0:
                i += size
            if not 0 <= i < size:
                raise QasmError(f"index {i} out of range for '{name}' (size {size})")
            return [off + i]
        if sel[0] == "set":
            idx = [_eval_int(e, self.env) for e in sel[1]]
        else:
            _, a, b, c = sel
            if sel[2] is None and sel[3] is not None and len(sel) == 4:
                pass
            start = 0 if a is None else _eval_int(a, self.env)
            if b is None:                                  # start:stop
                stop = size - 1 if c is None else _eval_int(c, self.env)
                step = 1
            else:                                          # start:step:stop
                step = _eval_int(b, self.env)
                stop = size - 1 if c is None else _eval_int(c, self.env)
            if step == 0:
                raise QasmError("slice step cannot be 0")
            idx = _bounded_range(start, stop, step, MAX_OPS, "slice")
        out = []
        for i in idx:
            if i < 0:
                i += size
            if not 0 <= i < size:
                raise QasmError(f"index {i} out of range for '{name}' (size {size})")
            out.append(off + i)
        return out

    # -- execution --
    def run(self, stmts):
        for s in stmts:
            self.exec(s)

    def exec(self, s, local=None, depth=0):
        k = s[0]
        if k == "qubit":
            self.declare_qubit(s[1], s[2])
        elif k == "bit":
            self.declare_bit(s[1], s[2])
        elif k == "var":
            _, name, init, ty, qual = s
            if qual == "input":
                if name not in self.params:
                    raise QasmError(f"input parameter '{name}' needs a value: loads(text, params={{'{name}': ...}})")
                self.env[name] = float(self.params[name])
            elif init is None:
                self.env[name] = 0.0
            else:
                self.env[name] = _eval(init, self.env)
        elif k == "gatedef":
            self.gates[s[1]] = s[2:]
        elif k == "for":
            self.exec_for(s)
        elif k == "call":
            self.exec_call(s, local, depth)
        elif k == "measure":
            self.exec_measure(s)
        elif k == "measure_decl":
            _, name, size, q, line = s
            self.declare_bit(name, size)
            self.exec_measure(("measure", q, ("id", name), line))
        elif k == "reset":
            _, q, line = s
            for qb in self.resolve(q, self.prog.qregs):
                if qb in self.touched or qb in self.measured:      # reset of a fresh |0> qubit is a no-op
                    self.ops.append(("reset", (qb,), ()))
                    self.touched.add(qb)
                    self.dynamic = True
        elif k == "if":
            _, cond, then, other, line = s
            tree = self.resolve_cond(cond, line)
            blocks = []
            for body in (then, other):
                saved, self.ops = self.ops, []
                try:
                    for st in body:
                        self.exec(st, local, depth)
                finally:
                    blocks.append(self.ops)
                    self.ops = saved
            self.ops.append(("if", (), (tree, blocks[0], blocks[1])))
            self.dynamic = True
        else:
            raise QasmError(f"cannot execute {k}")

    def exec_for(self, s):
        _, var, spec, body, line = s
        if spec[0] == "set":
            values = [_eval(e, self.env) for e in spec[1]]
        else:
            _, a, b, c = spec
            start = _eval_int(a, self.env)
            if b is None:
                step, stop = 1, _eval_int(c, self.env)
            else:
                step, stop = _eval_int(b, self.env), _eval_int(c, self.env)
            if step == 0:
                raise QasmError(f"line {line}: loop step cannot be 0")
            values = _bounded_range(start, stop, step, MAX_OPS, "loop range")
        saved = self.env.get(var)
        for v in values:
            self.loop_budget -= 1
            if self.loop_budget < 0:
                raise QasmError("loop iteration budget exceeded")
            self.env[var] = float(v)
            for st in body:
                self.exec(st)
        if saved is None:
            self.env.pop(var, None)
        else:
            self.env[var] = saved

    def exec_measure(self, s):
        _, q, dest, line = s
        qs = self.resolve(q, self.prog.qregs)
        if dest is None:
            cs = list(range(self.prog.n_clbits, self.prog.n_clbits + len(qs)))
            self.prog.n_clbits += len(qs)
        else:
            cs = self.resolve(dest, self.prog.cregs)
        if len(qs) != len(cs):
            raise QasmError(f"line {line}: measure sizes differ ({len(qs)} qubits -> {len(cs)} bits)")
        for qb, cb in zip(qs, cs):
            self.prog.measurements.append((qb, cb))
            self.measured.add(qb)
            self.ops.append(("measure", (qb,), (cb,)))

    # -- classical conditions --
    def resolve_cond(self, e, line=None):
        """Parser expression -> runtime tree over classical bits (see core_engine/dynamic.py)."""
        k = e[0]
        if k == "num":
            v = e[1]
            return ["num", int(v) if float(v).is_integer() else v]
        if k == "var":
            name = e[1]
            if name in self.prog.cregs:
                off, size, _scalar = self.prog.cregs[name]
                return ["reg", list(range(off, off + size))]
            if name in self.env:
                v = self.env[name]
                return ["num", int(v) if float(v).is_integer() else v]
            if name in _CONSTS:
                return ["num", _CONSTS[name]]
            raise QasmError(f"line {line}: unknown classical variable '{name}' in condition")
        if k == "idx":
            name = e[1]
            if name not in self.prog.cregs:
                raise QasmError(f"line {line}: '{name}' is not a classical register")
            off, size, _scalar = self.prog.cregs[name]
            i = _eval_int(e[2], self.env, "bit index")
            if not 0 <= i < size:
                raise QasmError(f"line {line}: bit index {i} out of range for '{name}[{size}]'")
            return ["bit", off + i]
        if k == "bin":
            return ["bin", e[1], self.resolve_cond(e[2], line), self.resolve_cond(e[3], line)]
        if k == "un":
            return ["un", e[1], self.resolve_cond(e[2], line)]
        raise QasmUnsupported(f"line {line}: '{k}' is not supported inside a classical condition")

    # -- gate calls --
    def exec_call(self, s, local, depth):
        _, mods, name, pexprs, operands, line = s
        if depth > self.MAX_DEPTH:
            raise QasmError(f"line {line}: gate definitions nested too deeply (recursion?)")
        penv = dict(self.env)
        if local is not None:
            penv.update(local[1])
        params = [_eval(e, penv) for e in pexprs]
        regs_local = local[0] if local is not None else None
        qlists = [self.resolve(o, self.prog.qregs, regs_local) for o in operands]
        n_ctrl = sum((_eval_int(a, penv) if a is not None else 1) for m, a in mods if m in ("ctrl", "negctrl"))
        # broadcasting
        sizes = {len(l) for l in qlists if len(l) != 1}
        if len(sizes) > 1:
            raise QasmError(f"line {line}: register sizes do not match in call to '{name}'")
        width = sizes.pop() if sizes else 1
        for i in range(width):
            qs = [l[i] if len(l) > 1 else l[0] for l in qlists]
            if len(set(qs)) != len(qs):
                raise QasmError(f"line {line}: gate '{name}' applied to the same qubit twice")
            prims = self.expand(name, params, qs, mods, line, depth, penv)
            for p in prims:
                if p[0] != "id":
                    if any(qb in self.measured for qb in p[1]):
                        self.dynamic = True                      # gate after a measurement: mid-circuit measurement
                    self.ops.append(p)
                    self.touched.update(p[1])
            if len(self.ops) > MAX_OPS:
                raise QasmError(f"program expands to more than {MAX_OPS} gates")

    def expand(self, name, params, qs, mods, line, depth, penv):
        """Fully inline a call (with modifiers) into primitives."""
        # apply modifiers from the innermost (rightmost) outward
        ctrl_negs = []
        inv = False
        power = 1.0
        n_ctrl = 0
        for m, arg in mods:
            if m == "inv":
                inv = not inv
            elif m == "pow":
                power *= _eval(arg, penv)
            else:
                cnt = 1 if arg is None else _eval_int(arg, penv)
                ctrl_negs += [m == "negctrl"] * cnt
                n_ctrl += cnt
        if n_ctrl:
            ctrls, targets = qs[:n_ctrl], qs[n_ctrl:]
            core = self.expand_core_ctrl(name, params, ctrls, targets, line, penv, ctrl_negs, depth)
        else:
            core = self.expand_core(name, params, qs, line, depth)
        if power != 1.0:
            if abs(power - round(power)) < 1e-12:
                k = int(round(power))
                if k < 0:
                    core, k = _invert(core), -k
                if k * max(1, len(core)) > MAX_OPS:
                    raise QasmError(f"line {line}: pow({power:g}) expands to more than {MAX_OPS} gates")
                core = core * k
            else:
                core = self.fractional_power(core, power, line)
        if inv:
            core = _invert(core)
        return core

    def fractional_power(self, prims, power, line):
        if len(prims) == 1 and prims[0][0] in ("rx", "ry", "rz", "p", "cphase"):
            n, q, p = prims[0]
            return [(n, q, (p[0] * power,))]
        if len(prims) == 1 and prims[0][0] == "x" and abs(power - 0.5) < 1e-12:
            return [("sx", prims[0][1], ())]
        raise QasmUnsupported(f"line {line}: fractional pow({power}) is only supported on rx/ry/rz/p/cp and x^0.5")

    def expand_core(self, name, params, qs, line, depth):
        if name in self.gates:
            return self.expand_user(name, params, qs, line, depth)
        if name in STD_GATES:
            npar, nq = STD_GATES[name]
            if len(params) != npar:
                raise QasmError(f"line {line}: gate '{name}' takes {npar} parameter(s), got {len(params)}")
            if len(qs) != nq:
                raise QasmError(f"line {line}: gate '{name}' acts on {nq} qubit(s), got {len(qs)}")
            return list(_std(name, params, qs))
        raise QasmError(f"line {line}: unknown gate '{name}' (did you forget to define it?)")

    def expand_user(self, name, params, qs, line, depth):
        pnames, qnames, body = self.gates[name]
        if len(params) != len(pnames):
            raise QasmError(f"line {line}: gate '{name}' takes {len(pnames)} parameter(s), got {len(params)}")
        if len(qs) != len(qnames):
            raise QasmError(f"line {line}: gate '{name}' acts on {len(qnames)} qubit(s), got {len(qs)}")
        local = ({qn: q for qn, q in zip(qnames, qs)}, dict(zip(pnames, params)))
        saved_ops, self.ops = self.ops, []
        saved_touch = set(self.touched)
        try:
            for st in body:
                if st[0] != "call":
                    raise QasmUnsupported(f"line {line}: only gate calls are allowed inside gate '{name}'")
                self.exec_call(st, local, depth + 1)
            prims = self.ops
        finally:
            self.ops = saved_ops
            self.touched = saved_touch
        return prims

    def expand_core_ctrl(self, name, params, ctrls, targets, line, penv, negs, depth):
        pre = [("x", (c,), ()) for c, ng in zip(ctrls, negs) if ng]
        n = len(ctrls)
        base = {"cx": "x", "CX": "x", "cnot": "x", "cz": "z", "cy": "y", "ch": "h", "cp": "p", "cphase": "p",
                "cu1": "u1", "crx": "rx", "cry": "ry", "crz": "rz", "cu3": "u3"}
        nm, cs, tg = name, list(ctrls), list(targets)
        # fold an inner controlled stdgate into the control count (ctrl @ cx a,b,c)
        if nm in base:
            nm = base[nm]
            cs, tg = cs + tg[:1], tg[1:]
        if nm == "ccx":
            nm, cs, tg = "x", cs + tg[:2], tg[2:]
        if nm == "ccz":
            nm, cs, tg = "z", cs + tg[:2], tg[2:]
        if nm in self.gates:
            raise QasmUnsupported(f"line {line}: ctrl @ on a user-defined gate is not supported")
        if nm in _M1 and len(tg) == 1:
            if len(params) != STD_GATES[nm][0]:
                raise QasmError(f"line {line}: wrong number of parameters for '{name}'")
            U = _M1[nm](params)
            if len(cs) == 1:
                body = _controlled_1q(U, cs[0], tg[0])
            elif nm == "x" and len(cs) == 2:
                body = [("ccx", (cs[0], cs[1], tg[0]), ())]
            elif nm == "z" and len(cs) == 2:
                body = [("h", (tg[0],), ()), ("ccx", (cs[0], cs[1], tg[0]), ()), ("h", (tg[0],), ())]
            else:
                raise QasmUnsupported(
                    f"line {line}: ctrl({len(cs)}) @ {nm}: only a single control (or Toffoli/CCZ) is supported")
        elif nm == "swap" and len(cs) == 1:
            body = _std("cswap", [], cs + tg)
        else:
            raise QasmUnsupported(f"line {line}: ctrl @ {name} is not supported")
        return pre + body + pre


# ===========================================================================
# Public API
# ===========================================================================
def parse(text, params=None):
    """Parse OpenQASM text -> QasmProgram (with .circuit, .measurements, .cregs ...)."""
    if not isinstance(text, str):
        raise TypeError("OpenQASM source must be a string")
    try:
        version, stmts = _Parser(text).program()
        it = _Interp(params)
        it.prog.version = version
        it.run(stmts)
    except QasmError:
        raise
    except (IndexError, KeyError, TypeError, ValueError, ArithmeticError, RecursionError) as ex:
        # truncated / hostile input must surface as a parse error, never as an internal crash
        raise QasmError(f"malformed OpenQASM ({type(ex).__name__}: {ex})") from ex
    if it.nq < 1:
        raise QasmError("program declares no qubits")
    qc = QuantumCircuit(it.nq)
    qc.n_clbits = it.prog.n_clbits
    qc.cregs = {nm: (off, size) for nm, (off, size, _sc) in it.prog.cregs.items()}
    if it.dynamic:
        _build_ops(qc, it.ops, it.nq)
    else:
        for name, q, par in it.ops:
            if name != "measure":                      # terminal measurements live in qc.measurements
                qc.add(name, q, par)
    it.prog.circuit = qc
    it.prog.dynamic = it.dynamic
    qc.measurements = list(it.prog.measurements)
    return it.prog


def _build_ops(qc, ops, nq):
    from core_engine.dynamic import ops_qubits
    for op in ops:
        name = op[0]
        if name == "measure":
            qc.ops.append(("measure", tuple(op[1]), tuple(int(x) for x in op[2])))
        elif name == "reset":
            qc.ops.append(("reset", tuple(op[1]), ()))
        elif name == "if":
            tree, th, el = op[2]
            t_qc, e_qc = QuantumCircuit(nq), QuantumCircuit(nq)
            _build_ops(t_qc, th, nq)
            _build_ops(e_qc, el, nq)
            qc.ops.append(("if", tuple(sorted(ops_qubits(t_qc.ops) | ops_qubits(e_qc.ops))), (tree, t_qc.ops, e_qc.ops)))
        else:
            qc.add(name, op[1], op[2])


def loads(text, params=None):
    """OpenQASM -> QuantumCircuit."""
    return parse(text, params).circuit


def load(path, params=None):
    with open(path, "r", encoding="utf-8") as f:
        return loads(f.read(), params)


def run_qasm(text, shots=1024, params=None, **run_kwargs):
    """Parse and execute. Counts use Qiskit bit order (highest classical bit first); with no
    `measure` statements every qubit is read out as c[n-1]..c[0] = q[n-1]..q[0]."""
    prog = parse(text, params)
    res = prog.circuit.run(shots=shots, **run_kwargs)
    res = dict(res)
    if prog.dynamic:                                     # classical-register counts come straight from the executor
        res["n_clbits"] = prog.n_clbits or prog.circuit.n_qubits
        return res
    res["qubit_counts"] = res["counts"]
    res["counts"] = prog.counts_from_qubit_counts(res["counts"])
    res["n_clbits"] = prog.n_clbits or prog.circuit.n_qubits
    return res


_EXPORT = {"h": "h", "x": "x", "y": "y", "z": "z", "s": "s", "sdg": "sdg", "t": "t", "tdg": "tdg",
           "sx": "sx", "cnot": "cx", "cz": "cz", "swap": "swap", "p": "p", "rx": "rx", "ry": "ry",
           "rz": "rz", "cphase": "cp", "u3": "u3"}
_ISWAP = ["s {a}", "s {b}", "h {a}", "cx {a}, {b}", "cx {b}, {a}", "h {b}"]   # iswap = these gates (exact up to global phase)


def _fl(x):
    return repr(float(x))


def _cbit_name(layout, idx):
    for name, off, size in layout:
        if off <= idx < off + size:
            return name, idx - off, size
    raise QasmError(f"classical bit {idx} is not covered by any register")


def _cond_to_qasm3(t, layout):
    k = t[0]
    if k == "num":
        v = t[1]
        return str(int(v)) if float(v).is_integer() else repr(float(v))
    if k == "bit":
        name, i, size = _cbit_name(layout, int(t[1]))
        return f"{name}[{i}]"
    if k == "reg":
        bits = [int(b) for b in t[1]]
        if len(bits) == 1:
            name, i, size = _cbit_name(layout, bits[0])
            return name if size == 1 else f"{name}[{i}]"
        for name, off, size in layout:
            if bits == list(range(off, off + size)):
                return name
        raise QasmUnsupported("condition reads a bit subset that is not a whole classical register; "
                              "declare it with add_creg() to export it")
    if k == "un":
        return f"({t[1]}{_cond_to_qasm3(t[2], layout)})"
    if k == "bin":
        return f"({_cond_to_qasm3(t[2], layout)} {t[1]} {_cond_to_qasm3(t[3], layout)})"
    raise QasmError(f"bad condition node {t!r}")


def _gate_lines3(name, qs, ps):
    g = "iswap" if name == "iswap" else _EXPORT[name]
    args = ", ".join(f"q[{q}]" for q in qs)
    par = "(" + ", ".join(_fl(x) for x in ps) + ")" if ps else ""
    return f"{g}{par} {args};"


def _emit3(ops, layout, indent, out):
    pad = "    " * indent
    for name, qs, ps in ops:
        if name == "measure":
            cn, ci, size = _cbit_name(layout, int(ps[0]))
            out.append(f"{pad}{cn}[{ci}] = measure q[{qs[0]}];" if size > 1 else f"{pad}{cn} = measure q[{qs[0]}];")
        elif name == "reset":
            out.append(f"{pad}reset q[{qs[0]}];")
        elif name == "if":
            cond, th, el = ps
            cs = _cond_to_qasm3(cond, layout)
            if cs.startswith("(") and cs.endswith(")") and cond[0] == "bin":
                cs = cs[1:-1]
            out.append(f"{pad}if ({cs}) {{")
            _emit3(th, layout, indent + 1, out)
            out.append(f"{pad}}}" + (" else {" if el else ""))
            if el:
                _emit3(el, layout, indent + 1, out)
                out.append(f"{pad}}}")
        else:
            out.append(pad + _gate_lines3(name, qs, ps))


def _uses_iswap(ops):
    for name, _q, p in ops:
        if name == "iswap":
            return True
        if name == "if" and (_uses_iswap(p[1]) or _uses_iswap(p[2])):
            return True
    return False


def dumps(circuit, measure=True):
    """QuantumCircuit -> OpenQASM 3.0 text (stdgates.inc + an `iswap` definition if needed).
    Dynamic ops (measure / reset / if) are exported in program order; for unitary circuits `measure=True` appends
    terminal measurements (the parser's recorded qubit->bit map if present, otherwise all qubits into `c`)."""
    lines = ["OPENQASM 3.0;", 'include "stdgates.inc";']
    if _uses_iswap(circuit.ops):
        lines.append("gate iswap a, b { s a; s b; h a; cx a, b; cx b, a; h b; }")
    n = circuit.n_qubits
    lines.append(f"qubit[{n}] q;")
    dynamic = circuit.has_dynamic
    terminal = []
    if not dynamic and measure:
        terminal = list(circuit.measurements) if circuit.measurements else None
    layout = circuit._creg_layout() if circuit.n_clbits else []
    if not layout and (terminal is None or (measure and not dynamic) or (dynamic and measure and not circuit.n_clbits)):
        pass
    if circuit.n_clbits:
        for name, off, size in layout:
            lines.append(f"bit[{size}] {name};" if size > 1 else f"bit {name};")
    elif measure and (terminal is None or dynamic):
        lines.append(f"bit[{n}] c;")
        layout = [("c", 0, n)]
    _emit3(circuit.ops, layout, 0, lines)
    if measure and not dynamic:
        if terminal:                                          # explicit measurement map recorded by the parser
            for qb, cb in terminal:
                cn, ci, size = _cbit_name(layout, cb)
                lines.append(f"{cn}[{ci}] = measure q[{qb}];" if size > 1 else f"{cn} = measure q[{qb}];")
        else:
            lines.append("c = measure q;")
    elif measure and dynamic and not circuit.n_clbits:
        lines.append("c = measure q;")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------------------------------------------
# OpenQASM 2.0 export (qelib1.inc).  strict=True restricts the output to the ORIGINAL qelib1.inc gate set
# (u1/u2/u3/cx/cz/cu1/... ; sx, p, cp and swap are expanded) so it parses on very old toolchains too.
# ---------------------------------------------------------------------------------------------------------------
def _gate_lines2(name, qs, ps, strict):
    a = f"q[{qs[0]}]"
    b = f"q[{qs[1]}]" if len(qs) > 1 else None
    pi2 = _fl(math.pi / 2)
    if name == "iswap":
        return [s_.format(a=a, b=b) + ";" for s_ in _ISWAP]
    if name == "swap" and strict:
        return [f"cx {a}, {b};", f"cx {b}, {a};", f"cx {a}, {b};"]
    if name == "sx" and strict:
        return [f"u3({pi2}, {_fl(-math.pi / 2)}, {pi2}) {a};"]
    if name == "p" and strict:
        return [f"u1({_fl(ps[0])}) {a};"]
    if name == "cphase" and strict:
        return [f"cu1({_fl(ps[0])}) {a}, {b};"]
    g = _EXPORT[name]
    par = "(" + ", ".join(_fl(x) for x in ps) + ")" if ps else ""
    return [f"{g}{par} {', '.join(f'q[{q}]' for q in qs)};"]


def _cond_register_equality(t, layout):
    """['bin','==',['reg',bits],['num',v]] over exactly one whole register -> (name, size, v), else None."""
    if t[0] == "bin" and t[1] == "==" and t[2][0] in ("reg", "bit") and t[3][0] == "num":
        bits = [int(t[2][1])] if t[2][0] == "bit" else [int(b) for b in t[2][1]]
        for name, off, size in layout:
            if bits == list(range(off, off + size)):
                return name, size, int(t[3][1])
    return None


def dumps_qasm2(circuit, measure=True, strict=False):
    """QuantumCircuit -> OpenQASM 2.0 text.  Feed-forward is limited to what QASM 2 can say: a whole classical
    register compared with an integer (`if(c==1) x q[1];`); anything else raises QasmUnsupported (use to_qasm3)."""
    n = circuit.n_qubits
    dynamic = circuit.has_dynamic
    layout = circuit._creg_layout() if circuit.n_clbits else []
    lines = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{n}];"]
    final_measure_all = measure and not dynamic and not circuit.measurements
    final_map = [] if dynamic or not measure else list(circuit.measurements)
    if circuit.n_clbits:
        for name, off, size in layout:
            lines.append(f"creg {name}[{size}];")
    elif final_measure_all or (measure and dynamic):
        lines.append(f"creg c[{n}];")
        layout = [("c", 0, n)]

    def cb(i):
        name, k, _sz = _cbit_name(layout, i)
        return f"{name}[{k}]"

    def emit(ops, prefix=""):
        for name, qs, ps in ops:
            if name == "measure":
                lines.append(f"{prefix}measure q[{qs[0]}] -> {cb(int(ps[0]))};")
            elif name == "reset":
                lines.append(f"{prefix}reset q[{qs[0]}];")
            elif name == "if":
                if prefix:
                    raise QasmUnsupported("nested if is not expressible in OpenQASM 2.0")
                cond, th, el = ps
                eq = _cond_register_equality(cond, layout)
                if eq is None:
                    raise QasmUnsupported("OpenQASM 2.0 can only branch on `register == integer`; "
                                          "use to_qasm3() for this condition")
                rname, size, val = eq
                for blk, vals in ((th, [val]), (el, [v for v in range(1 << size) if v != val] if el else [])):
                    if size > 4 and blk is el and el:
                        raise QasmUnsupported("else-branch on a register wider than 4 bits is not expressible in OpenQASM 2.0")
                    for v in vals:
                        for g in blk:
                            if g[0] in ("measure", "reset", "if"):
                                raise QasmUnsupported("measure/reset/if inside a branch is not expressible in OpenQASM 2.0")
                            for ln in _gate_lines2(g[0], g[1], g[2], strict):
                                lines.append(f"if({rname}=={v}) {ln}")
            else:
                for ln in _gate_lines2(name, qs, ps, strict):
                    lines.append(prefix + ln)

    emit(circuit.ops)
    if final_measure_all or (measure and dynamic and not circuit.n_clbits):
        lines.append("measure q -> c;")
    else:
        for qb, cbit in final_map:
            lines.append(f"measure q[{qb}] -> {cb(cbit)};")
    return "\n".join(lines) + "\n"
