"""
openqasm.py
-------------
A from-scratch OpenQASM 3.0 parser and exporter (OpenQASM 2.0 programs are accepted
too), so circuits written for Qiskit / Cirq / Braket exports run on this engine.

    from quantum_core._impl.qasm import loads, dumps, run_qasm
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
  * measure (terminal) -> mapping to classical bits, barrier, gphase (ignored)

Not supported (raises QasmUnsupported with a clear message, never silently wrong)
  * mid-circuit measurement / reset after a gate / classical feedback (`if`, `while`):
    the engine's circuits are unitary until the final measurement
  * subroutines (`def`), arrays, timing (`delay`, `box`), pulse (`defcal`)
  * ctrl@ with >1 control except on x and z (Toffoli/CCZ); ctrl@ on user gates
Global phase is not tracked by the engine (irrelevant for measurement statistics).
NumPy only.
"""
import math
import re

import numpy as np

from quantum_core._impl.core_engine.circuit import QuantumCircuit
from quantum_core._impl.core_engine.custom_gates import (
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
        if val in ("if", "while", "def", "box", "delay", "defcal", "cal", "defcalgrammar", "switch", "extern"):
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
                "^": lambda: float(int(a) ^ int(b)), "<<": lambda: float(int(a) << int(b)),
                ">>": lambda: float(int(a) >> int(b)),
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
            idx = list(range(start, stop + (1 if step > 0 else -1), step))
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
                if qb in self.touched:
                    raise QasmUnsupported(f"line {line}: reset after a gate (mid-circuit reset) is not supported")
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
            values = list(range(start, stop + (1 if step > 0 else -1), step))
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
                    for qb in p[1]:
                        if qb in self.measured:
                            raise QasmUnsupported(
                                f"line {line}: gate after measurement on qubit {qb} "
                                f"(mid-circuit measurement) is not supported")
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
    p = _Parser(text)
    version, stmts = p.program()
    it = _Interp(params)
    it.prog.version = version
    it.run(stmts)
    if it.nq < 1:
        raise QasmError("program declares no qubits")
    qc = QuantumCircuit(it.nq)
    for name, q, par in it.ops:
        qc.add(name, q, par)
    it.prog.circuit = qc
    qc.measurements = list(it.prog.measurements)
    return it.prog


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
    res["qubit_counts"] = res["counts"]
    res["counts"] = prog.counts_from_qubit_counts(res["counts"])
    res["n_clbits"] = prog.n_clbits or prog.circuit.n_qubits
    return res


_EXPORT = {"h": "h", "x": "x", "y": "y", "z": "z", "s": "s", "sdg": "sdg", "t": "t", "tdg": "tdg",
           "sx": "sx", "cnot": "cx", "cz": "cz", "swap": "swap", "p": "p", "rx": "rx", "ry": "ry",
           "rz": "rz", "cphase": "cp", "u3": "u3"}


def dumps(circuit, measure=True):
    """QuantumCircuit -> OpenQASM 3.0 text (stdgates.inc + an `iswap` definition if needed)."""
    lines = ["OPENQASM 3.0;", 'include "stdgates.inc";']
    if any(o[0] == "iswap" for o in circuit.ops):
        lines.append("gate iswap a, b { s a; s b; h a; cx a, b; cx b, a; h b; }")
    n = circuit.n_qubits
    lines.append(f"qubit[{n}] q;")
    if measure:
        lines.append(f"bit[{n}] c;")
    for name, qs, ps in circuit.ops:
        g = "iswap" if name == "iswap" else _EXPORT[name]
        args = ", ".join(f"q[{q}]" for q in qs)
        par = "(" + ", ".join(repr(float(x)) for x in ps) + ")" if ps else ""
        lines.append(f"{g}{par} {args};")
    if measure:
        lines.append("c = measure q;")
    return "\n".join(lines) + "\n"
