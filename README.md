# paramset

A registry for a model's parameters. Each parameter is either an input, with
or without a value, or a formula in other parameters. paramset uses
[sympy](https://www.sympy.org) to manipulate them symbolically: it expands
definitions, simplifies them and cancels terms exactly. Numbers are only
substituted when you ask for a result, and until then it stays a formula in
whatever is still unknown.

That makes the registry a single source of truth you can use three ways:

- **Parameter studies:** see how a result depends on its inputs, what it
  still needs, which inputs cancel out, its LaTeX, or a fast numpy function
  for sweeps.
- **Model code:** import the registry, or load it from a file, and pull out
  exactly the numbers a model needs, in the units it works in.
- **Organising research:** keep a project's parameters in one readable TOML
  file that acts as a small database, with each value's units, description
  and source (BibTeX keys, checked against your `.bib`). Export straight to
  LaTeX tables for papers and theses, so the numbers in the write-up are the
  numbers in the code.

The core only needs sympy. Units (via Pint), groups, citations, tables and
files are optional extras, and you pay nothing for the ones you don't use.

```bash
pip install -e .            # core (sympy, numpy)
pip install -e ".[units]"   # + Pint for unit handling
pip install -e ".[test]"    # + pytest; then run: pytest
```

## At a glance

```python
from paramset import ParameterSet

# Heat lost by convection from the end face of a rod of diameter D, held dT
# above ambient, when the heat transfer coefficient h isn't known yet.
ps = ParameterSet(units=True)
ps.add("D", 5, units="mm")            # rod diameter        (inputs: any units...)
ps.add("dT", 60, units="K")           # temperature excess over ambient
ps.add("h", units="W/m^2/K")          # heat transfer coefficient (...or no value yet)
ps.define("q", "h*pi*D^2/4*dT")       # heat loss           (units inferred and checked)
ps.define("R", "dT/q")                # thermal resistance

ps.evaluate("q")                      # 0.00118*h           symbolic until h has a value
ps.number("q", "mW", h=10)            # 11.78               a float, in any units
ps.unknowns("R", dT=None)             # only h: dT cancels exactly
ps.latex("R", "simplified")           # \frac{4}{\pi D^{2} h}
ps.function("q")([5, 10, 50])         # fast numpy sweep over h
ps.define("oops", "D + dT")           # DimensionError: unlike dimensions in D + dT
ps.save("params.toml")                # a shareable parameter file...

# ...which model code loads, taking just the numbers it needs, in its own units
p = ParameterSet.load("params.toml").numbers({"D": "mm", "q": "W"}, h=10)
```

Everything stays exact until the final rounding. 1 g/cm³ and 1000 kg/m³
cancel to exactly zero, 180° is exactly π, and a symbol that should cancel
always does, rather than being left behind with a 1e-13 coefficient.

## Core

```python
from paramset import ParameterSet

ps = ParameterSet()
ps.add("L", 0.1)              # base parameter (a model input) with a value
ps.add("k", 15)
ps.add("h")                   # base parameter, value not known yet
ps.define("Bi", "h*L/k")      # derived parameter: an expression in others

ps.evaluate("Bi")             # 0.00667*h    symbolic until h has a value
ps.number("Bi", h=30)         # 0.2          a float (temporary value for h)
ps.unknowns("Bi")             # {'base_without_value': ['h'], 'undefined': []}
ps.set("h", 30)               # give h a value (None removes it)
```

There are three kinds of name:

| kind | made with | meaning |
|---|---|---|
| base | `add(name, value=None)` | an input, with or without a number |
| derived | `define(name, expr)` | an expression: a string (`^` or `**`), a number, or sympy |
| undefined | just used in an expression (or `declare()`d) | stays symbolic |

Definitions are resolved lazily, so you can define things in any order and
changes propagate. Expressions are expanded and simplified symbolically
before any numbers go in, and numbers go in as exact fractions, so
cancellations are exact (a parameter that cancels out doesn't need a value).

| you want | call |
|---|---|
| the symbol (to build expressions in Python) | `ps.sym("L")`, `ps.symbols.L` |
| definitions expanded down to base parameters | `ps.expand(x)` |
| ...and simplified | `ps.simplify(x)` |
| a float if possible, else what's left | `ps.evaluate(x, **overrides)` |
| a float or a clear error | `ps.number(x, units=None, **overrides)` |
| several floats (dict with attribute access) | `ps.numbers(names, units=None, **overrides)` |
| a fast numpy function of what's left (sweeps) | `ps.function(x, args=None)` |
| to check two forms agree | `ps.equal(a, b)` |
| LaTeX | `ps.latex(x, mode="definition" / "expanded" / "simplified" / "numeric")` |
| a table | `ps.summary()` |
| a copy with other values | `ps.with_values(h=50)`, `ps.copy()` |

`x` can be a name or an expression string (`"2*Bi + 1"`). Overrides are
temporary values for base or undefined names: `ps.number("Bi", h=50)`.
Setting one to `None` keeps that parameter symbolic.

By default every symbol is `positive` so that sympy can simplify things like
`sqrt(x**2)` to `x`. If you need zero or negative values, use
`ParameterSet(assume="nonnegative" | "real" | None)`. A value that breaks the
assumption raises an error, so wrong simplifications can't creep in
unnoticed.

## Numerical guarantees

Results are exact until the single final rounding to a float:

- **Inputs are exact.** A float is read as the decimal it prints as (`0.1`
  becomes exactly 1/10). Strings (`"1/3"`) and `Fraction`s are also
  accepted. Float literals inside definitions are made exact too.
- **Unit conversions are exact.** Pint's own float arithmetic isn't: it
  turns 1 g/cm³ into 999.9999999999999 kg/m³. So conversion factors come
  from a twin Pint registry that computes with fractions. A custom unit that
  registry doesn't know falls back to the float factor, with a warning.
- **Cancellation is exact.** Expressions are simplified before numbers go in
  and cancelled again exactly afterwards. A symbol either cancels completely
  or genuinely remains. You never get the `1.0 - 2.7e-13*h` that
  substituting floats and then simplifying produces.
- **Rounding happens once.** A rational result is the correctly rounded
  float, bit for bit. An irrational result is evaluated to 30 digits in
  sympy's strict mode and is within 1 ulp. Overflow gives ±inf, and a
  complex or undefined result raises an error. `ps.exact(x)` returns the
  value before rounding.

- **π is exact.** Pint defines π as a 50-digit decimal. paramset recognises
  it and uses the exact π instead, so 180° is stored as exactly π and
  `sin(180°)` is exactly 0.

## Safeguards against silent wrong answers

| risk | what happens |
|---|---|
| a temperature *difference* given in `degC`/`degF` (read as absolute: 5 degC → 278.15 K) | `OffsetUnitWarning`. Use `K` or `delta_degC` for differences, and pass `absolute=True` for real absolute temperatures. Derived parameters can't be declared in, or converted to, `degC`/`degF`. |
| a change that breaks something defined earlier (units, `in_terms_of`) | `define`, `add` and `declare` re-check everything downstream and roll back if anything breaks |
| `0/0` hidden by symbolic cancellation (`(h*a)/(h*b)` at h = 0) | the limit is returned with a `SingularityWarning`. A real division by zero is an error. |
| `function()` called with values that break the assumption the expression was simplified under (`sqrt(h^2)` → `h`, called with h < 0) | `ValueError` |
| `equal()` meets an identity sympy can't prove | exact checks at random points. Any difference, however tiny, gives `False`. Equal everywhere tested gives `True` plus an `UnprovenWarning`. |
| a saved file that wouldn't read back the same | values that aren't short decimals are written exactly (`"1/3"`, `"pi/7"`). A definition the parser can't reproduce is refused when saving. |
| loading an untrusted file | expressions and values may only contain numbers, names, `+ - * / ^ ** ( ) ,` and known functions, so nothing in a file can run code |
| editing `ps["L"].value` directly (bypasses every check) | records are read-only; `meta` stays editable |
| a parameter named `simplify`, `units` or `args` (would be taken as an option, not an override) | reserved |
| `np.float32(0.1)` | read at its own precision, as 1/10 |

Function names such as `gamma`, `beta` and `exp` can be used as parameter
names. A name is only a function when it is called: `gamma*gamma(x)`.

`tests/test_numerics.py` and `tests/test_safety.py` check all of this,
including against 60-digit mpmath references. Each safeguard has been
confirmed to make the tests fail if it is removed.

### Known limits

- `function()` compiles the exact expression but evaluates it in ordinary
  numpy floats. Sweeps are float-accurate, not exact, and are subject to
  float cancellation (e.g. `(1 - cos x)/x^2` at small x).
- `simplify` can be slow on very large expressions. You can pass a faster
  `simplifier` such as `sp.cancel`, which is exact for rational
  expressions. Simplification is cached, but `number()` redoes the
  substitution on every call, so pull numbers once at model setup or use
  `function()` inside loops.
- Sympy cancels identical factors as soon as an expression is built in
  Python, so the singularity check only sees what was written in definition
  strings.
- Loading is safe from code execution, but a file could still contain
  something absurdly expensive, such as `10^10^10`.

## Using a parameter set from model code

Model code says which numbers it needs and in which units, and gets plain
floats back:

```python
class Model:
    NEEDS = {"tau": "min", "dT_ss": "K", "T_amb": "degC"}

    def __init__(self, params, **overrides):
        p = params.numbers(self.NEEDS, **overrides)   # p.tau, p["tau"], ...
        ...

model = Model(ParameterSet.load("cell.toml"), h=50)
```

`numbers()` takes a list of names, or a mapping from name to units. Its
`units=` argument can be:

- `None`: SI, or plain values when unit handling is off
- `"declared"`: the units each parameter was declared with
- a unit string: `"mm"`
- a unit system: `{"[length]": "mm", "[time]": "h"}` (any dimension you
  don't mention stays SI), which can also include names: `{"L": "cm", "[time]": "h"}`

If a number isn't available, `NotNumericError` says which values are
missing.

## Optional extras

### Groups and layering

```python
ps.add("k", 1, group="material")                 # default group: "base"
ps.define("eps", "H/L", group="grouped", in_terms_of="base")
ps.define("eps2", "eps^2", in_terms_of="grouped")  # default group: "derived"
ps.names(group="grouped"); ps.groups(); ps.summary(group="grouped")
```

`in_terms_of` limits which groups (or kinds) a definition may use. This
keeps a hierarchy such as base → nondimensional groups → derived clean.
Violations raise `LayeringError`. `ps.check()` re-validates everything,
including definitions made before the names they use existed.

### Units (Pint)

```python
ps = ParameterSet(units=True)
ps.add("L", 113, units="mm")          # stored exactly in SI (113/1000 m)
ps.add("w", 5 * ureg.cm)              # or as a Pint Quantity
ps.define("alpha", "k/(rho*cp)")      # units inferred
ps.define("Bi", "h*L/k", units="1")   # declared units are checked
ps.units_of("alpha")                  # 'm^2 s^-1'
ps.number("alpha", "mm^2/s"); ps.quantity("t", "min")
```

- Values are converted to SI on entry. A bare number (in `add`, `set` or an
  override) is read in the parameter's declared units.
- Results come out in SI unless you ask for other units.
- Inconsistent definitions raise `DimensionError` (adding unlike dimensions,
  `exp` of something with dimensions, declared units that don't match).
- Units for undefined names can be given with `declare()`.
- Offset units such as `degC` work for absolute values (not differences).
- To control how SI units are displayed, pass
  `ParameterSet(units=Units(display=[...]))`. Each entry is a set of units,
  and the first set that expresses a dimension with integer powers is used
  (see `paramset.units.DEFAULT_DISPLAY`).

Without `units=True`, unit strings are only labels and Pint is never
imported.

### Citations

`source=` is free text. When it is one or more BibTeX keys
(`"smith2020, jones2021"`), `paramset.citations` can use it:

```python
from paramset import citations
citations.cited_keys(ps)                     # ['smith2020', 'jones2021']
citations.missing_keys(ps, "refs.bib")       # cited but not in the .bib
citations.write_bib(ps, "refs.bib", "used.bib")  # only the cited entries
```

A source with prose in it (`"measured on rig 3"`) is treated as a note, not
a key.

### Tables

```python
from paramset import report
print(ps.summary())                                   # text
report.table(ps, "markdown", group="base")
report.table(ps, "latex", columns=("symbol", "description", "value", "units", "source"))
```

Values are shown in their declared units by default (`units="si"` for SI).
LaTeX tables use each parameter's `latex=` symbol and turn citation keys
into `\cite{...}`.

### Files

```python
ps.save("params.toml")            # or .json
ps = ParameterSet.load("params.toml")
```

Files are easy to write by hand. A bare number is a base parameter and a
bare string is a definition:

```toml
[options]
units = true

[parameters]
L = {value = 113, units = "mm", source = "smith2020"}
k = 15
eps = "L/k"
Bi = {expr = "h*L/k", group = "groups", in_terms_of = ["base"]}
```

### Anything else

Extra keyword arguments to `add`/`define`/`declare` go into
`ps[name].meta` (for example bounds, uncertainties or priors for fitting),
and they are saved to files too:

```python
ps.add("k", 15, bounds=(5, 30), uncertainty=0.5)
ps["k"].meta["bounds"]
```

## Examples

- `examples/01_quickstart.py`: the core only
- `examples/02_units.py`: unit handling
- `examples/03_model_code.py`: a model that loads `cell.toml` and pulls
  out numbers in its own units
- `examples/04_showcase.py`: every feature on a textbook problem (a ring of
  pin fins): groups and layering, units (mm, degC, degrees), exact π and
  exact cancellation, citations against `refs.bib` (placeholder entries),
  identity checks, sweeps, model-code extraction, LaTeX tables, TOML, and
  metadata.

## Migrating from `params.py`

| old | new |
|---|---|
| `add_base(name, value, ...)` | `add(name, value, ...)` |
| `set_value(name, v)` | `set(name, v)` |
| `define(..., category=...)` | `define(..., group=...)` |
| `simplified(x)` | `simplify(x)` |
| `latex(x, "base")` | `latex(x, "simplified")` |
| `summary(category)` | `summary(group)` |
| `units_str(x)` | `units_of(x)` |
| `check_units()` | `check()` |
| `params.rho_b` (attribute → symbol) | `ps.symbols.rho_b` |
| always Pint | `ParameterSet(units=True)` |
| values always SI | `number(x, units=...)`, `numbers(...)` |
