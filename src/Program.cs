// Grokking in a tiny transformer: addition modulo 53.
//
//   dotnet run -c Release                 # train, log, draw the figures, answer
//   dotnet run -c Release -- --wd 0       # the control: no decay, no rule
//   dotnet run -c Release -- --seed 3     # another seed
//
// The model is one transformer block of 6,888 parameters. TorchSharp carries the
// autograd, the layers and the optimizer, so what is left here is what the model
// is and how it is trained. A run takes about 15 seconds, and the article is at
// https://jacano.github.io/blog/grokking-from-memory-to-rule/

using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;
using static TorchSharp.torch.nn.functional;

namespace Grokking;

internal static class Program
{
    // Settings. The article uses exactly these values.
    private const int P = 53;             // the modulus: answers go from 0 to 52
    private const double TrainFrac = 0.2; // 20% of the sums train the model
    private const int Width = 28;         // how many numbers the vector at each position holds
    private const int Batch = 128;        // sums read per training step
    private const double Lr = 0.01;       // learning rate
    private const double Wd = 0.005;      // weight decay. It is what picks the rule over the table.
    private const int Steps = 12000;      // training steps
    private const int Anneal = 2000;      // the last N steps take the learning rate to zero
    private const int EvalEvery = 250;    // one logged row every N steps
    private const int Seed = 42;

    private const string CsvPath = "runs/grokking.csv";
    private const string FigDir = "figures";

    private static void Main(string[] args)
    {
        torch.manual_seed((int)Flag(args, "seed", Seed)); // the framework brings its own random numbers
        double wd = Flag(args, "wd", Wd);
        var started = DateTime.UtcNow;

        // ---- the task ----------------------------------------------------
        (Tensor allX, Tensor allY) = Pairs();
        int sums = (int)allY.shape[0];
        int cut = (int)(sums * TrainFrac + 0.5); // the first fifth trains, the rest tests
        Tensor trainX = allX.narrow(0, 0, cut), trainY = allY.narrow(0, 0, cut);
        Tensor testX = allX.narrow(0, cut, sums - cut), testY = allY.narrow(0, cut, sums - cut);
        Console.WriteLine($"task: addition modulo {P} | {sums} sums | train {cut} | test {sums - cut}");

        // ---- the model ---------------------------------------------------
        var model = new Transformer(P, Width);
        // The framework brings its own default initialisation: N(0,1) for an embedding,
        // a uniform range for a linear layer. This run starts every table from one
        // narrow normal instead, because a smaller start is what finds the rule.
        using (torch.no_grad())
            foreach ((string _, Parameter parameter) in model.named_parameters())
                parameter.normal_(0, 0.08);
        Console.WriteLine($"model: {model.parameters().Sum(p => p.numel())} params | width {Width} | one block");

        // ---- train, and log one row every EvalEvery steps ----------------
        var lossFn = new CrossEntropyLoss();
        // Adam with the decay added to the gradient, and the two betas this run was
        // tuned with. AdamW would shrink the weights after the step, and this task
        // never jumps that way: see the README.
        using var optimiser = optim.Adam(model.parameters(), lr: Lr, beta1: 0.85, beta2: 0.99, weight_decay: wd);
        Directory.CreateDirectory(Path.GetDirectoryName(CsvPath) ?? ".");

        (double Loss, double Acc) Check(Tensor x, Tensor y)
        {
            using var scope = torch.NewDisposeScope();
            Tensor logits = model.forward(x);
            double loss = lossFn.forward(logits, y).item<float>();
            double acc = logits.argmax(-1).eq(y).sum().item<long>() / (double)x.shape[0];
            return (loss, acc);
        }

        using (var csv = new StreamWriter(CsvPath)) // closed before the figures read it back
        {
            csv.NewLine = "\n";
            csv.WriteLine("step,train_loss,train_acc,test_loss,test_acc,param_norm");

            void LogRow(int step)
            {
                (double trainLoss, double trainAcc) = Check(trainX, trainY);
                (double testLoss, double testAcc) = Check(testX, testY);
                double size = ParamSize(model);
                csv.WriteLine($"{step},{trainLoss:F6},{trainAcc:F6},{testLoss:F6},{testAcc:F6},{size:F4}");
                csv.Flush();
                Console.WriteLine($"step {step,6} | train loss {trainLoss:F4} acc {trainAcc * 100,5:F1}% | test loss {testLoss:F4} acc {testAcc * 100,5:F1}% | size {size:F3} | {(DateTime.UtcNow - started).TotalSeconds,5:F0}s");
            }

            LogRow(0);

            for (int step = 0; step < Steps; step++)
            {
                // The last steps take the learning rate to zero, so the run settles on
                // the solution it found instead of ending on a bad oscillation.
                if (step >= Steps - Anneal)
                    foreach (var group in optimiser.ParamGroups)
                        group.LearningRate = Lr * (Steps - step) / (double)Anneal;

                using var scope = torch.NewDisposeScope();
                Tensor index = torch.randint(0, trainY.shape[0], new long[] { Batch });
                Tensor logits = model.forward(trainX.index_select(0, index));
                Tensor loss = lossFn.forward(logits, trainY.index_select(0, index));

                optimiser.zero_grad();
                loss.backward();   // the whole backward pass: one line
                optimiser.step();  // Adam and the decay, one line

                if ((step + 1) % EvalEvery == 0 || step == Steps - 1) LogRow(step + 1);
            }
        }

        // ---- the figures, and what the model answers ----------------------
        Plot.WriteFigures(CsvPath, FigDir);
        Console.WriteLine($"wrote the figures to {FigDir}/");
        foreach (string sum in new[] { "12+35", "7+44", "50+50", "0+13" }) Show(model, sum);
        Draw(model, "12+35");
        Console.WriteLine($"total {(DateTime.UtcNow - started).TotalSeconds:F0}s");
    }

    // -----------------------------------------------------------------------

    /// <summary>Every sum once, in a shuffled order: two tokens and the number to give.</summary>
    private static (Tensor X, Tensor Y) Pairs()
    {
        long[] order = torch.randperm(P * P).data<long>().ToArray();
        long[] tokens = new long[order.Length * 2];
        long[] answers = new long[order.Length];
        for (int i = 0; i < order.Length; i++)
        {
            long a = order[i] / P, b = order[i] % P;
            tokens[i * 2] = a;
            tokens[i * 2 + 1] = b;
            answers[i] = (a + b) % P;
        }
        return (torch.tensor(tokens).reshape(order.Length, 2), torch.tensor(answers));
    }

    /// <summary>One number for the whole model: how large the parameters are together.</summary>
    private static double ParamSize(torch.nn.Module<Tensor, Tensor> model) =>
        Math.Sqrt((double)model.parameters().Sum(parameter => parameter.detach().pow(2).sum().item<float>()));

    /// <summary>Print the answer for "a+b" and the two runners-up.</summary>
    private static void Show(torch.nn.Module<Tensor, Tensor> model, string expression)
    {
        if (Parse(expression) is not (long a, long b)) return;
        double[] probs = Distribution(model, a, b);
        int[] ranked = [.. Enumerable.Range(0, probs.Length).OrderByDescending(i => probs[i]).Take(3)];
        string best = ranked[0] == (a + b) % P ? "ok" : "wrong";
        string top = string.Join(", ", ranked.Select(i => $"{i} ({probs[i] * 100:F0}%)"));
        Console.WriteLine($"inference {a}+{b} = {ranked[0]}  [{best}]  top: {top}");
    }

    /// <summary>Draw the 53 chances the model gives to one sum, as one bar each.</summary>
    private static void Draw(torch.nn.Module<Tensor, Tensor> model, string expression)
    {
        if (Parse(expression) is not (long a, long b)) return;
        double[] probs = Distribution(model, a, b);
        int answer = (int)((a + b) % P);
        string path = Path.Combine(FigDir, "grokking-probabilities.svg");
        Plot.WriteDistribution(probs, answer, $"The chance the network gives to each answer, for {a} + {b}", path);
        Console.WriteLine($"drew {path}: {probs[answer] * 100:F1}% on {answer}");
    }

    /// <summary>One chance per answer, the way the model spreads them.</summary>
    private static double[] Distribution(torch.nn.Module<Tensor, Tensor> model, long a, long b)
    {
        using var scope = torch.NewDisposeScope();
        Tensor prompt = torch.tensor(new long[] { a, b }).reshape(1, 2);
        Tensor probs = model.forward(prompt).squeeze(0).softmax(0);
        return [.. probs.data<float>().ToArray().Select(value => (double)value)];
    }

    private static (long A, long B)? Parse(string expression)
    {
        string[] parts = expression.Split('+');
        if (parts.Length != 2 || !long.TryParse(parts[0].Trim(), out long a) || !long.TryParse(parts[1].Trim(), out long b))
            return null;
        return (((a % P) + P) % P, ((b % P) + P) % P);
    }

    /// <summary>A number from "--name value", or the fallback when the run was given none.</summary>
    private static double Flag(string[] args, string name, double fallback)
    {
        int at = Array.IndexOf(args, "--" + name);
        return at >= 0 && at + 1 < args.Length
            ? double.Parse(args[at + 1], System.Globalization.CultureInfo.InvariantCulture)
            : fallback;
    }
}

/// <summary>One transformer block, then the readout. TorchSharp supplies every layer;
/// this class supplies only the wiring.</summary>
internal sealed class Transformer : torch.nn.Module<Tensor, Tensor>
{
    private readonly Embedding _embed;
    private readonly Linear _wq;
    private readonly Linear _wv;
    private readonly Linear _wo;
    private readonly Linear _fc1;
    private readonly Linear _fc2;
    private readonly Linear _readout;
    private readonly int _width;

    public Transformer(int vocab, int width) : base(nameof(Transformer))
    {
        _width = width;
        _embed = torch.nn.Embedding(vocab, width);
        _wq = torch.nn.Linear(width, width, hasBias: false);
        _wv = torch.nn.Linear(width, width, hasBias: false);
        _wo = torch.nn.Linear(width, width, hasBias: false);
        _fc1 = torch.nn.Linear(width, width, hasBias: false);
        _fc2 = torch.nn.Linear(width, width, hasBias: false);
        _readout = torch.nn.Linear(width, vocab, hasBias: false);
        RegisterComponents();
    }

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
        return _readout.forward(x.sum(new long[] { 1 })); // [B, answers]
    }

    /// <summary>Keep every vector in a stable range. No parameters.</summary>
    private static Tensor RmsNorm(Tensor x) =>
        x / sqrt(x.pow(2).mean(new long[] { -1 }, keepdim: true) + 1e-5);
}
