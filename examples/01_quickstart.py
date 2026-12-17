"""The core in a minute: no units, no groups -- just symbols and numbers."""

from paramset import ParameterSet

ps = ParameterSet()

# Base parameters: the model's inputs, with or without numbers.
ps.add("L", 0.1)  # length
ps.add("k", 15)  # conductivity
ps.add("h")  # heat transfer coefficient: not known yet

# Derived parameters: expressions in anything (order doesn't matter).
ps.define("Bi", "h*L/k")
ps.define("Bi_sq", "Bi^2")

print(ps.evaluate("Bi"))  # symbolic in h: 0.00667*h
print(ps.expand("Bi_sq"))  # in base parameters: L**2*h**2/k**2
print(ps.number("Bi", h=30))  # a float, with a temporary value for h
print(ps.unknowns("Bi_sq"))  # what's still missing

# Sweep: what's left as a fast numpy function.
import numpy as np  # noqa: E402

f = ps.function("Bi_sq")
print(f.args, f(np.linspace(10, 100, 4)))

# Fill in h and pull out numbers.
ps.set("h", 30)
print(ps.numbers(["L", "Bi", "Bi_sq"]))

# Expressions can also be built with sympy.
S = ps.symbols
ps.define("R", 1 / (S.h * S.L))
print(ps.latex("R"), "=", ps.number("R"))

print()
print(ps.summary())
