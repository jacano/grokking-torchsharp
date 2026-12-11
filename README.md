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
| the model | **one block, 28 dimensions, one head: 7,672 parameters** |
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
    // The score of a pair of tokens is the dot product of their queries and keys.
    Tensor weights = (_wq.forward(h).matmul(_wk.forward(h).transpose(1, 2)) / Math.Sqrt(_embd)).softmax(-1);
    x = x + _wo.forward(weights.matmul(_wv.forward(h)));

    // --- MLP: one hidden layer of the same width, the non-linearity, and back
    x = x + _fc2.forward(relu(_fc1.forward(RmsNorm(x))));

    // --- readout: the two positions vote, because the answer is symmetric ---
    return _readout.forward(x.sum(new long[] { 1 })); // [B, 53]
}
```

The model reads **two tokens**, one per operand. There is no start mark, no `+` sign,
no `=` sign and no position table:

- No `+` or `=`, because they never change. They would be two rows in the embedding
  table that say the same thing at every step.
- No position table, because addition does not care about the order. The readout adds
  the two positions together, so the model cannot learn an answer that depends on
  which number arrived first.

That leaves four pieces: the embedding table, one attention step, one MLP and the
readout. The 7,672 parameters are:

| Piece | Parameters |
| --- | ---: |
| the table of number vectors, 53 × 28 | 1,484 |
| the four attention projections, 4 × 28 × 28 | 3,136 |
| the two MLP layers, 2 × 28 × 28 | 1,568 |
| the readout, 28 × 53 | 1,484 |
| **total** | **7,672** |

The three lines that replace the whole backward pass and the optimizer:

```csharp
Tensor loss = lossFn.forward(logits, trainY.index_select(0, index));
loss.backward();
optimiser.step();
```

## The result

![Accuracy on training and unseen sums against the training step. Training accuracy reaches 97% by step 1,000 while unseen accuracy is at 20%. Unseen accuracy climbs to 60% at step 4,500, to 95% at step 6,000 and to 100% at step 7,000, and stays there.](figures/grokking-cliff.svg)

| step | train acc | unseen acc | parameter size |
| ---: | ---: | ---: | ---: |
| 0 | 0.4% | 1.4% | 7.0 |
| 500 | 83.6% | 16.4% | 17.4 |
| 1,000 | 96.9% | 19.8% | 18.1 |
| 2,000 | 98.2% | 19.8% | 17.6 |
| 3,000 | 98.4% | 20.7% | 16.8 |
| 4,000 | 100% | 43.5% | 14.4 |
| 5,000 | 97.3% | 75.0% | 13.7 |
| 6,000 | 100% | 95.2% | 12.4 |
| 7,000 | 100% | 100% | 11.9 |
| 12,000 | 100% | **100%** | 11.3 |

The model has its training sums by step 4,000, and the accuracy on the unseen sums then climbs
for another 3,000 steps. At the end it answers **all 2,247 unseen sums**.

![Cross-entropy loss on the answer, on a log scale. The training loss falls to 0.3 by step 750 while the unseen loss climbs to 11, then falls to 0.07 when the rule arrives.](figures/grokking-loss.svg)

![Two curves against the training step, each on its own axis. On the left axis the size of the numbers rises from 7.0 to 18.1 in the first 750 steps, then falls to 11.3. On the right axis the unseen accuracy rises from 2.0% to 100%.](figures/grokking-norm.svg)

The figure carries two axes, one per curve. The blue line is the size of the
parameters on the left axis. The red line is the accuracy on the unseen sums on the
right axis. The size grows while the model stores a table of answers, and it falls
as the decay pulls the numbers down and the rule takes over.

## The control

Set the decay to zero and the run never gets there. The same program, with `--wd 0`:

| run | unseen acc at 12,000 | parameter size |
| --- | ---: | ---: |
| with decay | **100%** | 11.3 |
| no decay | 20.2% | 37.0 |
| AdamW with decay 0.005 | 20.5% | 31.9 |

Without the decay the model memorizes every training sum by step 1,000 and answers
20.2% of the unseen sums for the next 11,000 steps. The size of the parameters climbs
to 37 because nothing in the run charges for it, and the unseen loss reaches 44.

```bash
dotnet run -c Release -- --wd 0
dotnet run -c Release -- --adamw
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

The run takes about 15 seconds and writes three things:

| Where | What |
| --- | --- |
| `data/train.txt`, `data/test.txt` | the two splits, one sum per line: 562 lines and 2,247 lines |
| `runs/grokking.csv` | the logged numbers of every step |
| `figures/` | the figures in this article |

Each row of `runs/grokking.csv` has six columns:

| Column | Meaning |
| --- | --- |
| `step` | training step |
| `train_loss` | cross-entropy on the answer over 512 training sums |
| `train_acc` | exact match on those sums |
| `test_loss` | cross-entropy on the answer over all 2,247 unseen sums |
| `test_acc` | exact match on the unseen sums |
| `param_norm` | L2 norm of all 7,672 parameters: the square root of the sum of their squares |

The repository has a `Makefile` with one target per action. `make help` lists them,
and the two worth knowing here are:

| command | what it does |
| --- | --- |
| `make control` | the same run with the decay at zero, which never learns the rule |
| `make run ARGS="--p 13 --steps 3000"` | another modulus, or another number of steps |

The defaults are `lr = 0.01`, `wd = 0.005`, 12,000 steps, and the last 2,000 steps
take the learning rate to zero (`--anneal 2000`), so the run settles instead of
ending on an oscillation. The small model sits close to the edge: with this decay,
seeds 42 and 1 end at 100%, seeds 2 and 3 land near 99%, and seed 7 stops at 93%. A
seed that sits still needs another decay, not more steps.

## Inference

`model.pt` is **not** part of the repository. `make save` writes it at the end of a run
and `make infer` reads it back. This is one line in each direction, because a framework
keeps the whole state dictionary for you:

```bash
make save                      # train, then write model.pt
make infer PAIR=12+35
```

```
inference 12+35 = 47  [ok]  top: 47 (98%), 21 (1%), 20 (0%)
inference 7+44 = 51  [ok]  top: 51 (91%), 20 (2%), 29 (2%)
inference 50+50 = 47  [ok]  top: 47 (99%), 16 (0%), 43 (0%)
inference 0+13 = 13  [ok]  top: 13 (98%), 9 (0%), 39 (0%)
```

All four are unseen sums.

## What the model is thinking

A model does not answer a question, it spreads a chance over the options. `make explain
PAIR=12+35` writes the 53 probabilities the saved model gives to one sum
(`runs/probabilities.csv`) and draws them (`figures/grokking-probabilities.svg`).

| the saved model | chance it gives to the right answer, 47 |
| --- | ---: |
| after 750 steps, with the train set memorized | under 0.01% |
| after 12,000 steps, when it has the rule | **97.7%** |

`make explain NOTE="after 750 steps"` puts your own words in the title, which is how
the two rows above were drawn.

## What the framework does not do

The framework removes the arithmetic, not the decisions. You still choose the
architecture, the split, the number of steps, the learning rate and the weight
decay, and the run still has to be tuned. Four of the things this repository had to
get right:

- **The initialisation.** A framework starts an embedding at `N(0, 1)` and a linear
  layer in a uniform range. The article uses one narrow normal for every table, so
  this file sets it in four lines. Measured by the size of the parameters, the run
  then starts at 7.0. Without those four lines the same run starts at 38 and ends
  at 95.1% of the unseen sums.
- **The decay is not the same decay.** `AdamW` subtracts the decay from the weight
  outside the update, and `Adam` adds it to the gradient, which is the form this run
  needs. With `AdamW` and `wd = 0.005` this run never jumps: it ends at 20.5% of the
  unseen sums with the parameter norm at 32, because the decay stays outside the gradient.
  With `Adam` and the decay inside the gradient, **`wd = 0.005` works**, and the
  norm settles at 11.3. Two names for the same word, two different runs. `--adamw`
  runs the first one.
- **The schedule.** The run reaches 100% and then oscillates around it: there is a
  dip at step 9,000. The last 2,000 steps take the learning rate to zero, so it ends
  on the solution instead of on a dip.
- **The readout.** Reading the answer from one of the two positions looks natural and
  fails: the same seed, the same split and the same twelve thousand steps end at 0.6%
  of the unseen sums. Adding the two positions before the readout, one extra `sum`,
  ends at 100%. A network with no position table cannot tell `a` from `b`, and the
  answer must not depend on the order, so the readout has to say so.

The framework also brings its own random numbers, so the seed decides the initial
weights and the split of the sums. Change the seed and you get a different run of
the same experiment: the jump moves, and at this size it can move out of reach, so
the decay has a narrow window. The run in this repository is seed 42.
