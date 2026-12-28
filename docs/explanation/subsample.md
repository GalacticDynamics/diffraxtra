---
description:
  When subsample keeps a curve exactly, how it approximates one otherwise, and
  where the error comes from.
---

# What `subsample` keeps

Why is a dense solution so large, and what is lost when you shrink it? The
answer to the first question is that JAX needs to know the size of an array
before it runs the code that fills it. diffrax does not know how many steps a
solve will take, so it allocates the coefficients of `max_steps` steps, 4096
unless you say otherwise. A solve that takes 50 leaves the rest as padding.

## When the steps fit

If the accepted steps fit in the budget you give, `subsample` keeps their
coefficients and drops the padding. The curve is the solver's own, and nothing
is lost. This is the case to aim for, and it is often enough, because the
padding is usually most of the array.

## When they do not

If there are more steps than the budget allows, some have to go. Dropping every
other step would not work. The coefficients of a step describe the curve inside
that step only, so the pieces that are left would not join up.

Instead, `subsample` samples the dense curve at evenly spaced times, and takes
its value and its time derivative at each. Between two samples it uses the cubic
that matches both values and both derivatives, a cubic Hermite interpolant. The
new curve passes through the samples, the two ends among them, and has no kinks
where the cubics join.

Between the samples it is an approximation. If the solver's dense curve is
smooth, as it nearly is for solvers such as `diffrax.Tsit5` and
`diffrax.Dopri8`, the error of a cubic Hermite interpolant falls as the fourth
power of the spacing, so doubling the budget cuts it by about 16, once the
spacing is short compared with the features of the curve. The dense curve of a
low-order solver such as `diffrax.Euler` is made of straight pieces, and there
the error falls more slowly.

Two things follow. The first is that the solver's tolerance says nothing about
this error. A solve with a tolerance of \(10^{-10}\) can come out of `subsample`
with an error of \(10^{-2}\) if the budget is small. The second is that even
spacing is not adaptive. An eccentric orbit changes fastest at its closest
approach, and that is where the error is largest, however smooth the rest is.
[The orbit example](https://github.com/GalacticDynamics/diffraxtra/blob/main/examples/subsample_orbits.py)
shows this for a Kepler orbit.

A curve with a jump, or a path driven by noise, is not smooth at any spacing.
Its samples say little about what happens between them, so resampling is the
wrong tool there.

## Why both cases look the same from outside

You might expect the exact case and the resampled case to return different
objects. Under `jax.jit` the number of accepted steps is not known when the code
is compiled, and in a batch some solutions may fit while others do not. The
shape of the result cannot depend on which happens. So both cases write their
coefficients into one packed layout, wide enough for either, with a flag that
says how to read it.

This has a side effect for solvers with a very small interpolant, such as
Euler's method. The packed layout can be wider than the original, so a budget
close to the original size would save nothing. `subsample` then returns the
interpolation as it was.

## Related pages

- [How to shrink a dense solution](../how-to/shrink-a-dense-solution.md)
- [`subsample`](../reference/dense-output.md#diffraxtra.subsample) in the
  reference.
