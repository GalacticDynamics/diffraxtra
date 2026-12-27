---
description:
  Why a known number of steps allows both modes of differentiation, how the
  checkpointing works, and what each kind of save costs.
---

# How `ScanAdjoint` works

Why does a fixed-step solve deserve an adjoint of its own? An adaptive solve
does not know how many steps it will take, and much of the machinery in
diffrax's loop is there for that reason. When you do know the number, a simpler
loop will do, and JAX can differentiate it in either direction.

## Loops and the two modes

JAX has two loops that matter here. `jax.lax.while_loop` runs until a condition
fails, and it can be differentiated only in forward mode, because reverse mode
needs to store something for each step and cannot know how much. `jax.lax.scan`
runs a fixed number of times, and it can be differentiated in both modes.

diffrax's default, `RecursiveCheckpointAdjoint`, gets reverse mode out of a loop
of unknown length with a rule of its own that saves a limited number of
checkpoints. The price is that forward mode does not work through that rule.
`jax.hessian` runs forward mode over reverse mode, and it fails with this
adjoint for Runge-Kutta solvers such as `Tsit5`.

`diffrax.DirectAdjoint` supports both, by nesting scans that are long enough for
`max_steps` and skipping the steps that are not needed. diffrax's documentation
advises against it unless you need both modes, because its cost grows with
`max_steps`.

`ScanAdjoint` starts from the other end. It asks for exactly `max_steps` steps
and runs one scan of that length. There is nothing to skip and no step to
reject. It calls diffrax's own solver and controller for each step, so the steps
are the ones diffrax would take. The tests require the values to agree with
`DirectAdjoint`'s to within 4 units in the last place.

## Blocks

Reverse mode walks the steps backward and needs the state each step started
from. Storing all \(n\) of them can take a lot of memory. `ScanAdjoint` cuts the
steps into blocks of size \(b\), stores the state at the start of each block,
and recomputes a block when the backward pass reaches it. It then holds about
\(n / b\) block starts plus the \(b\) steps of one block. That sum is smallest
at \(b = \sqrt{n}\), so the default is close to it. The price is one extra pass
over the steps.

This counts every step as one state. A Runge-Kutta step also keeps its stages
while its block is differentiated, so a solver with many stages needs the least
memory with a smaller block than the default.

A recursive scheme could use less memory still, and would recompute more. With a
fixed-step solve of a small system, memory that grows like \(\sqrt{n}\) is
seldom the problem.

## What a save costs

Whatever a step computes in order to save is part of the scan, so it runs at
every step, and it is differentiated too. The kinds of save differ in how much
they ask of a step.

Saving `t0` and `t1` asks nothing, since those states are at the ends of the
scan.

`SaveAt(steps=k)` saves states that are already there. If `k` is a multiple of
the block size, every save falls at the end of a block, and the steps do not
change. The default block size is chosen with this in mind: when `k` has a
divisor between half of the square root and the square root itself, that divisor
is the block size. Otherwise every step offers its state as a candidate, and the
block writes the ones that are due.

`SaveAt(ts=...)` asks the most. The times can fall anywhere, so every step
evaluates its interpolant at the next two save times, and keeps the results only
if they lie inside the step. That is also where the limit of two save times in
each step comes from.

## What it gives up

A scan of fixed length cannot stop early, which rules out events. It takes the
steps you give it, which rules out adaptive controllers. After a failed step it
carries on to the end and reports the failure then, where diffrax would stop.
With `throw=False` the values after the failure are therefore not diffrax's.

Against `DirectAdjoint`, reverse mode and Hessians are usually faster, while a
solve that only runs forward can be slower. If you need only a gradient,
diffrax's default adjoint works with fixed steps as well.

## Related pages

- [How to take fixed steps and differentiate them](../how-to/take-fixed-steps.md)
- [Fixed steps](../reference/fixed-steps.md) lists what raises an error.
- [Adjoints](https://docs.kidger.site/diffrax/api/adjoints/) in diffrax's
  documentation.
