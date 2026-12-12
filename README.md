# Grokking in a tiny transformer

This repository is the companion code for the article
**[Grokking: the jump from memory to rule](https://jacano.github.io/blog/grokking-from-memory-to-rule/)**.

It trains a small transformer on addition modulo 53 and shows the moment when the
model stops memorizing and starts generalizing. The experiment is two C# files: the
task, the model, the training loop and the figures. TorchSharp carries the automatic
differentiation, so the model is one class and the training loop is a handful of lines.

| Property | Value |
| --- | ---: |
| runtime | .NET 11 |
| dependencies | TorchSharp + libtorch |
| the model | **one block, 28 dimensions, one head: 6,888 parameters** |
| a full run | **about 15 seconds** |
| result | **100% of the 2,247 unseen sums** |

## The library

**[TorchSharp](https://github.com/dotnet/TorchSharp)** 0.107, the .NET binding of
PyTorch, with the native build of libtorch 2.10 as the NuGet package
`libtorch-cpu`. There is no C++ compiler in the loop: the native library arrives as a
package.

It is the only serious candidate in .NET for this. `Microsoft.ML.TorchSharp` is a
wrapper for specific NLP scenarios and does not expose a general layer API;
`TensorFlow.NET` is a Keras-like binding with a heavier and less predictable native
dependency; and ML.NET has no autograd for a network you define yourself.

## The model, in full

This is the whole architecture. There is no other file that describes it. The
starting point was [microgpt](https://gist.github.com/karpathy/8627fe009c40f57531cb18360106ce95),
Andrej Karpathy's minimal GPT; the block here has been cut down since, to two
tokens, one head and no position table.

```csharp
public override Tensor forward(Tensor index)
{
    Tensor x = _embed.forward(index); // [B, 2, C]

    // --- attention, one head: each token reads the other and itself -------
    Tensor h = RmsNorm(x);
    // The score of two tokens is the dot product of their two questions.
    Tensor q = _wq.forward(h);
    Tensor shares = (q.matmul(q.transpose(1, 2)) / Math.Sqrt(_width)).softmax(-1);
    // Each token takes a weighted mix of the two vectors, and one projection
    // turns the mix back into the width this block works in.
    x = x + _wo.forward(shares.matmul(_wv.forward(h)));

    // --- MLP: one hidden layer of the same width, the non-linearity, and back
    x = x + _fc2.forward(relu(_fc1.forward(RmsNorm(x))));

    // --- readout: the two vectors are added, because the answer is symmetric ---
    return _readout.forward(x.sum(new long[] { 1 })); // [B, 53]
}
```

The model reads **two tokens**, one per operand. There is no start mark, no `+` sign,
no `=` sign and no position table:

- No `+` or `=`, because they never change. They would be two rows in the embedding
  table that say the same thing at every step.
- No position table, because addition does not care about the order. The readout adds
  the two vectors together, so the model cannot learn an answer that depends on which
  number arrived first.

Two details of the code are not pieces of their own: each step adds its result back
to the vector it started from, and each step first rescales the vector so that its
entries stay in a workable range. Both are housekeeping, and neither has parameters.

That leaves four pieces: the embedding table, one attention step, one MLP and the
readout. The 6,888 parameters are:

| Piece | Parameters |
| --- | ---: |
| the table of number vectors, 53 × 28 | 1,484 |
| the three attention projections, 3 × 28 × 28 | 2,352 |
| the two MLP layers, 2 × 28 × 28 | 1,568 |
| the readout, 28 × 53 | 1,484 |
| **total** | **6,888** |

The three lines that replace the whole backward pass and the optimizer:

```csharp
Tensor loss = lossFn.forward(logits, trainY.index_select(0, index));
loss.backward();
optimiser.step();
```

## The result

![Accuracy on training and unseen sums against the training step. Training accuracy reaches 96% by step 1,000 while unseen accuracy is at 19%. Unseen accuracy climbs to 47% at step 5,000 and 88% at step 6,000, falls back to 75% at step 8,250, and reaches 100% at step 12,000.](figures/grokking-cliff.svg)

| step | train acc | unseen acc | size of the weights |
| ---: | ---: | ---: | ---: |
| 0 | 1.2% | 2.1% | 6.6 |
| 750 | 91.0% | 18.3% | 18.0 |
| 1,000 | 95.7% | 19.3% | 18.0 |
| 3,000 | 97.9% | 21.1% | 16.9 |
| 4,000 | 99.0% | 24.6% | 15.9 |
| 5,000 | 99.6% | 47.0% | 14.4 |
| 6,000 | 100% | 88.2% | 12.9 |
| 8,250 | 93.9% | 75.3% | 13.5 |
| 12,000 | 100% | **100%** | 11.3 |

The model has its training sums by step 6,000, and the accuracy on the unseen sums then climbs
for another 6,000 steps. At the end it answers **all 2,247 unseen sums**.

![Cross-entropy loss on the answer, on a log scale. The training loss falls to 0.4 by step 750 while the unseen loss climbs to 12, then falls to 0.07 when the rule arrives.](figures/grokking-loss.svg)

![Two curves against the training step, each on its own axis. On the left axis the size of the weights rises from 6.6 to 18.0 in the first 750 steps, then falls to 11.3. On the right axis the unseen accuracy rises from 2.0% to 100%.](figures/grokking-norm.svg)

The figure carries two axes, one per curve. The blue line is the size of the weights
on the left axis. The red line is the accuracy on the unseen sums on the
right axis. The size grows while the model stores a table of answers, and it falls
as the decay pulls the weights down and the rule takes over.

## The control

Set the decay to zero and the run never gets there. The same program, with `--wd 0`:

| run | unseen acc at 12,000 | size of the weights |
| --- | ---: | ---: |
| with decay | **100%** | 11.3 |
| no decay | 20.1% | 37.7 |

Without the decay the model memorizes every training sum by step 1,000 and answers
20.1% of the unseen sums for the next 11,000 steps. The size of the weights climbs
to 38 because nothing in the run charges for it, and the unseen loss reaches 59.

```bash
dotnet run -c Release -- --wd 0
```

## Reproduce it

You need the .NET SDK 11 or newer. The first build downloads libtorch, which is a
few hundred megabytes.

```bash
git clone https://github.com/jacano/grokking-torchsharp
cd grokking-torchsharp
make run
```

`make` on its own compiles and runs the style check; it does not train. `make` does not
ship with Windows, and every target has a `dotnet` form for that case: `dotnet run -c
Release` where the target says `make run`.

The run takes about 15 seconds and writes two things:

| Where | What |
| --- | --- |
| `runs/grokking.csv` | the logged numbers of every step |
| `figures/` | the figures in this article |

Each row of `runs/grokking.csv` has six columns:

| Column | Meaning |
| --- | --- |
| `step` | training step |
| `train_loss` | cross-entropy on the answer over the 562 training sums |
| `train_acc` | exact match on those sums |
| `test_loss` | cross-entropy on the answer over all 2,247 unseen sums |
| `test_acc` | exact match on the unseen sums |
| `param_norm` | L2 norm of all 6,888 weights: the square root of the sum of their squares |

The repository has a `Makefile` with one target per action. `make help` lists them,
and the two worth knowing here are:

| command | what it does |
| --- | --- |
| `make control` | the same run with the decay at zero, which never learns the rule |
| `make run ARGS="--seed 3"` | another seed, for the run that ends at 97.2% |

The run uses `lr = 0.01`, `wd = 0.005`, 12,000 steps, and the last 2,000 steps take
the learning rate to zero, so it settles instead of ending on an oscillation. Five
seeds measured on this code end between 97.2% and 100% of the unseen sums: 42 and 7 at
100%, seed 1 at 99.9%, seed 2 at 99.4%, and seed 3 at 97.2%.

## The end of a run

The run answers four sums it never saw, and draws the chances for one of them:

```
inference 12+35 = 47  [ok]  top: 47 (97%), 6 (1%), 40 (0%)
inference 7+44 = 51  [ok]  top: 51 (93%), 5 (1%), 39 (1%)
inference 50+50 = 47  [ok]  top: 47 (97%), 13 (1%), 6 (1%)
inference 0+13 = 13  [ok]  top: 13 (95%), 20 (2%), 32 (1%)
```

A model does not answer a question, it spreads a chance over the options. The last
figure (`figures/grokking-probabilities.svg`) is that spread for `12 + 35`, and the
right answer, 47, takes **97.3%** of the chance. Before the jump the model gives
unseen sums almost none: the unseen loss is 12 at step 750, which is one chance in a
hundred thousand on average.

## What the framework does not do

The framework removes the arithmetic, not the decisions. You still choose the
architecture, the split, the number of steps, the learning rate and the weight
decay, and the run still has to be tuned. Four of the things this repository had to
get right:

- **The initialisation.** A framework starts an embedding at `N(0, 1)` and a linear
  layer in a uniform range. The article uses one narrow normal for every table, so
  this file sets it in four lines. Measured by the size of the weights, the run
  then starts at 6.6. Without those four lines the same run starts at 38 and ends
  at 80.7% of the unseen sums.
- **The decay is not the same decay.** `AdamW` subtracts the decay from the weight
  outside the update, and `Adam` adds it to the gradient, which is the form this run
  needs. With `AdamW` and `wd = 0.005` this run never jumps: it ends at 20.5% of the
  unseen sums with the parameter norm at 32, because the decay stays outside the gradient.
  With `Adam` and the decay inside the gradient, **`wd = 0.005` works**, and the
  norm settles at 11.3. Two names for the same word, two different runs.
- **The schedule.** The run wobbles while it climbs: at step 8,250 the unseen accuracy
  falls back to 75%. The last 2,000 steps take the learning rate to zero, so it ends
  on the solution instead of on a dip.
- **The readout.** Reading the answer from one of the two positions looks natural and
  leaves 8.8 points: the same seed, the same split and the same twelve thousand steps
  end at 91.2% of the unseen sums. Adding the two vectors before the readout, one
  extra `sum`, ends at 100%. A network with no position table cannot tell `a` from `b`,
  and the answer must not depend on the order, so the readout adds the two vectors and
  the order is gone.

The framework also brings its own random numbers, so the seed decides the initial
weights and the split of the sums. Change the seed and you get a different run of the
same experiment: the jump moves and the curve changes shape, though the five seeds
measured here all end in the high nineties. The run in this repository is seed 42.
