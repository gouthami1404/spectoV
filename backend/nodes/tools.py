"""Safe AST calculator and unit conversion tool node."""

from __future__ import annotations

import ast
import asyncio
import math
import operator
import re
import time
from typing import Any, Callable, Dict, Optional, Tuple

from backend.config import compute_node_cost
from backend.nodes.base import BaseNode, NodeContext, NodeResult

_BIN_OPS: Dict[type, Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: Dict[type, Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCS: Dict[str, Callable[..., float]] = {
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "abs": abs,
    "round": round,
    "ceil": math.ceil,
    "floor": math.floor,
    "pow": pow,
}

_SAFE_CONSTS: Dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}


def _eval_ast(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Name) and node.id in _SAFE_CONSTS:
        return _SAFE_CONSTS[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _eval_ast(node.left)
        right = _eval_ast(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("Exponent too large")
        return float(_BIN_OPS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return float(_UNARY_OPS[type(node.op)](_eval_ast(node.operand)))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCS:
        args = [_eval_ast(a) for a in node.args]
        return float(_SAFE_FUNCS[node.func.id](*args))
    raise ValueError(f"Unsupported expression element: {type(node).__name__}")


def safe_calculate(expr: str) -> float:
    """Safely evaluate a math expression using Python AST whitelist."""
    cleaned = expr.strip().replace("^", "**").replace(",", "")
    tree = ast.parse(cleaned, mode="eval")
    return _eval_ast(tree)


_UNIT_FACTORS: Dict[str, Tuple[str, float]] = {
    # length (base: meter)
    "m": ("length", 1.0),
    "meter": ("length", 1.0),
    "meters": ("length", 1.0),
    "km": ("length", 1000.0),
    "kilometer": ("length", 1000.0),
    "kilometers": ("length", 1000.0),
    "cm": ("length", 0.01),
    "mm": ("length", 0.001),
    "mile": ("length", 1609.344),
    "miles": ("length", 1609.344),
    "mi": ("length", 1609.344),
    "ft": ("length", 0.3048),
    "feet": ("length", 0.3048),
    "foot": ("length", 0.3048),
    "inch": ("length", 0.0254),
    "inches": ("length", 0.0254),
    "in": ("length", 0.0254),
    "yard": ("length", 0.9144),
    "yards": ("length", 0.9144),
    # mass (base: gram)
    "g": ("mass", 1.0),
    "gram": ("mass", 1.0),
    "grams": ("mass", 1.0),
    "kg": ("mass", 1000.0),
    "kilogram": ("mass", 1000.0),
    "kilograms": ("mass", 1000.0),
    "mg": ("mass", 0.001),
    "lb": ("mass", 453.59237),
    "lbs": ("mass", 453.59237),
    "pound": ("mass", 453.59237),
    "pounds": ("mass", 453.59237),
    "oz": ("mass", 28.349523125),
    # time (base: second)
    "s": ("time", 1.0),
    "sec": ("time", 1.0),
    "second": ("time", 1.0),
    "seconds": ("time", 1.0),
    "min": ("time", 60.0),
    "mins": ("time", 60.0),
    "minute": ("time", 60.0),
    "minutes": ("time", 60.0),
    "hr": ("time", 3600.0),
    "hrs": ("time", 3600.0),
    "hour": ("time", 3600.0),
    "hours": ("time", 3600.0),
    "day": ("time", 86400.0),
    "days": ("time", 86400.0),
    # data (base: byte, binary 1024)
    "byte": ("data", 1.0),
    "bytes": ("data", 1.0),
    "bit": ("data", 0.125),
    "bits": ("data", 0.125),
    "kb": ("data", 1024.0),
    "mb": ("data", 1024.0 ** 2),
    "gb": ("data", 1024.0 ** 3),
    "tb": ("data", 1024.0 ** 4),
    # speed (base: m/s)
    "m/s": ("speed", 1.0),
    "km/h": ("speed", 1000.0 / 3600.0),
    "kph": ("speed", 1000.0 / 3600.0),
    "mph": ("speed", 1609.344 / 3600.0),
}

_TEMP_ALIASES = {
    "c": "c",
    "celsius": "c",
    "f": "f",
    "fahrenheit": "f",
    "k": "k",
    "kelvin": "k",
}


def try_unit_conversion(query: str) -> Optional[Dict[str, Any]]:
    """Detect and perform unit conversions from natural language queries."""
    pattern = re.compile(
        r"(-?\d+(?:\.\d+)?)\s*([a-zA-Z/]+)\s+(?:to|in|into)\s+([a-zA-Z/]+)",
        re.IGNORECASE,
    )
    match = pattern.search(query)
    if not match:
        return None

    value = float(match.group(1))
    src = match.group(2).lower()
    dst = match.group(3).lower()

    if src in _TEMP_ALIASES and dst in _TEMP_ALIASES:
        s_t = _TEMP_ALIASES[src]
        d_t = _TEMP_ALIASES[dst]
        if s_t == "c":
            c_val = value
        elif s_t == "f":
            c_val = (value - 32.0) * 5.0 / 9.0
        else:
            c_val = value - 273.15

        if d_t == "c":
            out = c_val
        elif d_t == "f":
            out = c_val * 9.0 / 5.0 + 32.0
        else:
            out = c_val + 273.15
        return {
            "tool": "unit_converter",
            "input": f"{value} {src} -> {dst}",
            "value": round(out, 4),
            "formatted": f"{value:g} {src} = {round(out, 4):g} {dst}",
        }

    if src in _UNIT_FACTORS and dst in _UNIT_FACTORS:
        cat_s, fac_s = _UNIT_FACTORS[src]
        cat_d, fac_d = _UNIT_FACTORS[dst]
        if cat_s == cat_d:
            out = value * fac_s / fac_d
            return {
                "tool": "unit_converter",
                "input": f"{value} {src} -> {dst}",
                "value": round(out, 4),
                "formatted": f"{value:g} {src} = {round(out, 4):g} {dst}",
            }
    return None


def try_math_extraction(query: str) -> Optional[Dict[str, Any]]:
    """Extract and safely evaluate percentage, compound growth, square, or arithmetic expressions."""
    q_lower = query.lower()

    # Percentage: "15% of 400"
    pct_match = re.search(r"(-?\d+(?:\.\d+)?)\s*%\s*of\s*\$?(-?\d+(?:,\d{3})*(?:\.\d+)?)", q_lower)
    if pct_match:
        pct = float(pct_match.group(1))
        base = float(pct_match.group(2).replace(",", ""))
        val = round((pct / 100.0) * base, 6)
        return {
            "tool": "calculator",
            "input": f"({pct}/100) * {base}",
            "value": val,
            "formatted": f"{pct:g}% of {base:g} = {val:g}",
        }

    # "square of X"
    sq_match = re.search(r"square\s+of\s+(-?\d+(?:\.\d+)?)", q_lower)
    if sq_match:
        x = float(sq_match.group(1))
        val = round(x * x, 6)
        return {
            "tool": "calculator",
            "input": f"{x}**2",
            "value": val,
            "formatted": f"{x:g}^2 = {val:g}",
        }

    # Compound growth heuristic: "$10,000 at 7% ... for 20 years"
    comp_match = re.search(
        r"\$?(\d+(?:,\d{3})*(?:\.\d+)?)\s+(?:compounds?\s+)?at\s+(\d+(?:\.\d+)?)%.*?(?:for\s+)?(\d+(?:\.\d+)?)\s+years",
        q_lower,
    )
    if comp_match:
        p = float(comp_match.group(1).replace(",", ""))
        r = float(comp_match.group(2)) / 100.0
        t = float(comp_match.group(3))
        n = 12.0 if "monthly" in q_lower else 1.0
        val = round(p * ((1.0 + r / n) ** (n * t)), 2)
        return {
            "tool": "calculator",
            "input": f"{p} * (1 + {r}/{int(n)})**({int(n)}*{t})",
            "value": val,
            "formatted": f"${p:,.2f} at {r*100:g}% ({'monthly' if n == 12 else 'annual'}) for {t:g}y = ${val:,.2f}",
        }

    # General math expression in query: look for functions or operators
    # e.g., "sqrt(144) + 25", "(18 + 22) * 5", "28 * 14", "2 ** 8"
    expr_candidates = re.findall(
        r"(?:(?:sqrt|sin|cos|tan|log|log10|exp|abs|round|ceil|floor|pow)\s*\([^)]+\)|[\d\.\(\)]+(?:\s*(?:\*\*|//|[\+\-\*/%])\s*(?:(?:sqrt|sin|cos|tan|log|log10|exp|abs|round|ceil|floor|pow)\s*\([^)]+\)|[\d\.\(\)]+))+)",
        query,
        flags=re.IGNORECASE,
    )
    if expr_candidates:
        # Pick longest candidate expression
        best_expr = max(expr_candidates, key=len).strip()
        try:
            val = safe_calculate(best_expr)
            val_clean = int(val) if val.is_integer() else round(val, 6)
            return {
                "tool": "calculator",
                "input": best_expr,
                "value": val_clean,
                "formatted": f"{best_expr} = {val_clean}",
            }
        except Exception:
            pass

    return None


class ToolNode(BaseNode):
    """Deterministic safe calculator + unit conversion tool node."""

    name = "Calculator & Unit Tool"
    node_type = "tool"

    async def execute(self, ctx: NodeContext) -> NodeResult:
        t0 = time.perf_counter()
        if ctx.simulate_delay:
            await asyncio.sleep(0.012)

        results = []
        conv = try_unit_conversion(ctx.query)
        if conv:
            results.append(conv)

        calc = try_math_extraction(ctx.query)
        if calc:
            results.append(calc)

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        cost = compute_node_cost("tool", 0, 0)

        if results:
            ctx.tool_outputs.extend(results)
            summary = "; ".join(r["formatted"] for r in results)
            return NodeResult(
                node_name=self.name,
                node_type=self.node_type,
                status="completed",
                latency_ms=elapsed_ms,
                tokens_in=0,
                tokens_out=0,
                cost_usd=cost,
                output_text=summary,
                output_snippet=summary[:180],
                metadata={"results": results},
            )

        msg = "No exact arithmetic or unit conversion expression matched; passing query context forward."
        return NodeResult(
            node_name=self.name,
            node_type=self.node_type,
            status="completed",
            latency_ms=elapsed_ms,
            tokens_in=0,
            tokens_out=0,
            cost_usd=cost,
            output_text=msg,
            output_snippet=msg,
            metadata={"results": []},
        )
