---
description:
  Why diffraxtra puts a solver in an object, what else it adds, and when diffrax
  alone is enough.
---

# What diffraxtra adds to diffrax

Why put a second library on top of diffrax? diffrax already has the numerical
methods, the step size control and the differentiation. diffraxtra does not
replace any of that. Every solve ends in a call to `diffrax.diffeqsolve`, with
diffrax's solvers and controllers. What diffraxtra adds is a way to carry a
configured solve around a program, and a few pieces for jobs that came up often
enough to be worth sharing.

## A solve as an object

`diffeqsolve` is one function with many arguments. Some describe the problem,
such as the equation, the initial state and the times. Others describe how to
solve it, such as the method, the tolerances and the adjoint. In a script you
write them all in one place. In a library, the code that knows the problem is
often far from the person who should choose the method. The arguments for the
method then travel through every function in between.

`DiffEqSolver` holds the second group in one object. A function can take a
solver as an argument, a class can store one as a field, and a user can swap the
method without the code in between knowing. The object is an Equinox module, so
a function compiled with `equinox.filter_jit` can take it as an argument.
`jax.jit` accepts arrays only, and refuses a solver that holds a function, such
as the norm in a `diffrax.PIDController`.

`functools.partial` does part of this. It fixes arguments, but nothing says
which ones, and it has no type for a function to ask for. A class has named
fields, a base class to extend, and a place for behaviour that depends on
several of them. An example is `max_steps`, which reads the number of steps off
a `StepTo` grid unless you say otherwise.

## Following diffrax

The call takes diffrax's arguments, in diffrax's order, with diffrax's defaults.
The defaults are read from the signature of `diffeqsolve` when diffraxtra is
imported, so they cannot drift from the version you have installed. The one
exception is `max_steps`: on a grid of steps from `diffrax.StepTo` it is the
number of steps on the grid. The result is a `diffrax.Solution`, and diffrax's
documentation applies to it. If you declare a batch with `y0_core_ndim`, the
batch comes first in `ys` and the other results, as
[Output shapes](../reference/shapes.md) lists.

This also sets what diffraxtra leaves out. It has no solvers, terms, controllers
or events of its own, because those belong in diffrax.

## The other pieces

A diffrax interpolation takes one time. That is the simplest rule, and
`jax.vmap` covers the rest. With a batch of solutions and an array of times you
need two nested `vmap`s in the right order, and with a grid of times three.
`VectorizedDenseInterpolation` does this for you.

diffrax solves one system, and `jax.vmap` turns that into many. The choice
between the two is easy to make by accident, so diffraxtra makes it a setting.
[One system or many](one-system-or-many.md) is about that choice.

diffrax's adjoints are built for loops whose length is not known in advance.
When it is known, a plain scan is enough.
[How `ScanAdjoint` works](scan-adjoint.md) follows that thought.

For dense output, diffrax must allocate room for the largest number of steps
before it knows how many it needs. [What `subsample` keeps](subsample.md) is
about giving the memory back.

## When diffrax alone is enough

If you solve one equation in one place, `diffeqsolve` is already the right
interface, and wrapping it in an object buys nothing. The same goes for a batch
that you are happy to `vmap` yourself. diffraxtra also adds dependencies, plum
and jaxmore among them. It supports a narrower range of diffrax versions than
you might want, because `ScanAdjoint` relies on parts of diffrax's loop that are
not public.

[Is diffraxtra right for you?](../start/is-it-right.md) has the same advice as a
table.
