---
description:
  What a batch shares when it is solved as one system, and what changes when
  each element is solved on its own.
---

# One system or many

Why does a batched solve ask you how to run the batch? diffrax's `diffeqsolve`
solves one system, whatever the shape of its state. A batch of problems can be
handed to it as one large system, or each problem can have a solve of its own.
Both aim at the tolerance you set, but they take different steps and cost
different amounts, and which is better depends on the problems.

## The batch as one system

`NoLoop`, the default, stacks the batch into one state. There is one adaptive
loop and one step size, and every element takes every step.

An adaptive controller such as `diffrax.PIDController` turns the error estimate
of the whole state into one number, by default the root mean square over all the
entries, and picks the next step from that. For a batch this has two effects.

The first is that the hardest element sets the pace. If one element needs small
steps, the error of the whole state is large until the steps are small, and the
easy elements take those small steps too.

The second is that the tolerance applies to the average. An element with a large
error can hide among many with small ones, because the mean divides its squared
error by the size of the batch. Add more easy elements and the same hard element
gets larger steps. So an element's error depends on what else is in the batch.

Neither effect matters when the elements behave alike. Then the shared steps
suit them all, and with an explicit solver the single loop has less bookkeeping
than many.

An implicit solver, such as `diffrax.Kvaerno5` for a stiff problem, is
different. At each stage it solves a linear system as large as the state, and by
default it treats the whole batch as one dense system. The cost of that grows
like the cube of the batch size, so solve each element on its own unless the
batch is small.

## A solve for each element

`VMap`, `Vectorize` and `Scan` give each element its own controller, its own
steps and its own step count. An element's answer no longer depends on the rest
of the batch, which makes a result easy to reproduce by solving that element
alone.

`VMap` and `Vectorize` run the solves side by side under `jax.vmap`. A `vmap` of
a loop runs until every element has finished, so the elements that finish early
wait. The number of loop iterations is the largest step count in the batch, and
each iteration does the work of a step for every element.

`Scan` runs the solves one after another, so each takes only the steps it needs,
and the working memory is that of one solve. The results of every element are
still kept, so a batch of dense solutions takes as much room as under `VMap`.
Reverse-mode differentiation also stores what every element needs for the
backward pass.

Which of these is fastest depends on the hardware, on the cost of the vector
field and on how much the step counts differ.
[jaxmore's page on loop strategies](https://galacticdynamics.github.io/jaxmore/explanation/loop-strategies/)
discusses that trade for any batched function.

## Why the batch has to be declared

A state of shape `(4, 3)` could be four 3-vectors, or one system of 12 numbers.
The vector field does not settle it, because a field that works on the last
dimension accepts both. A wrong guess would give a plausible answer with the
wrong coupling, so diffraxtra does not guess. `y0_core_ndim` says how many
trailing dimensions belong to one element, and the per-element strategies raise
an error without it.

Declaring the batch also fixes the layout of the answer. diffrax puts the saved
times in front of everything. That is right for one system, and it would leave a
`NoLoop` batch as `(time, batch, core)` while a `vmap` gives
`(batch, time, core)`. With `y0_core_ndim`, every strategy returns the batch
first, so you can change the strategy without touching the code that reads the
result.

## Related pages

- [How to choose a loop strategy](../how-to/choose-a-loop-strategy.md)
- [Solve a batch of pendulums](../tutorials/batch.md) shows the two behaviours
  side by side.
- [Output shapes](../reference/shapes.md)
