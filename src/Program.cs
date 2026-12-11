// Grokking in a tiny transformer.
//
//   dotnet run -c Release                       # train, log the CSV, write the figures
//   dotnet run -c Release -- --save             # the same, and keep the model
//   dotnet run -c Release -- --infer 12+35      # ask the saved model
//   dotnet run -c Release -- --explain 12+35    # draw the 53 answers it considered
//
// The task is addition modulo 53, the model is one transformer block of 7,672
// parameters, and the whole experiment is this file. TorchSharp carries the
// autograd, the layers and the optimizer, so what is left here is WHAT the model
// is and HOW it is trained.
//
// The model reads two tokens, one per operand, and nothing else: no start mark,
// no '+' sign, no position table. One attention step lets each number see the
// other, a small MLP follows, and the two positions then vote on the answer.
// A full run takes about 15 seconds, and the article that goes with it is at
// https://jacano.github.io/blog/grokking-from-memory-to-rule/

using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;
using static TorchSharp.torch.nn.functional;

namespace Grokking;

internal static class Program
{
    // -----------------------------------------------------------------------
    // Settings. The article uses exactly these values.
    // -----------------------------------------------------------------------
    private const int P = 53;             // the modulus: answers go from 0 to 52
    private const double TrainFrac = 0.2; // 20% of the pairs train the model
    private const int NEmbd = 28;         // width of the vector at each position
    private const int Batch = 128;        // pairs read per training step
    private const double Lr = 0.01;       // learning rate
    private const double Wd = 0.005;      // weight decay. It is what picks the rule over the table.
    private const int Steps = 12000;      // training steps
    private const int Anneal = 2000;      // the last N steps take the learning rate to zero
    private const int EvalEvery = 250;    // one logged row every N steps
    private const int EvalTrain = 512;    // training pairs used for the logged train loss
    private const int Seed = 42;

    private const string CsvPath = "runs/grokking.csv";
    private const string FigDir = "figures";
    private const string DataDir = "data";
    private const string SavePath = "model.pt"; // written by --save, not part of the repo
    private const string ProbabilityCsv = "runs/probabilities.csv"; // the 53 answers for one sum

    private static void Main(string[] args)
    {
        long p = (long)Number(args, "p", P);
        int steps = (int)Number(args, "steps", Steps);
        int batch = (int)Number(args, "batch", Batch);
        double wd = Number(args, "wd", Wd);
        double lr = Number(args, "lr", Lr);
        int seed = (int)Number(args, "seed", Seed);
        int evalEvery = (int)Number(args, "eval-every", EvalEvery);
        int anneal = (int)Number(args, "anneal", Anneal);
        string infer = Value(args, "infer", "");
        string explain = Value(args, "explain", "");
        string note = Value(args, "note", "");
        bool save = Has(args, "save");
        bool adamw = Has(args, "adamw");

        torch.manual_seed(seed); // the framework brings its own random numbers
        var started = DateTime.UtcNow;

        // ---- the task ----------------------------------------------------
        var (all, cut) = Split(p);
        List<(long A, long B)> trainPairs = all.Take(cut).ToList();
        List<(long A, long B)> testPairs = all.Skip(cut).ToList();
        WriteRawData(trainPairs, testPairs, p);
        (Tensor trainX, Tensor trainY) = Tensors(trainPairs, p);
        (Tensor testX, Tensor testY) = Tensors(testPairs, p);
        Console.WriteLine(
            $"task: modular addition mod {p} | {p * p} pairs | train {trainPairs.Count} | test {testPairs.Count} | raw copies in {DataDir}/");

        // ---- the model ---------------------------------------------------
        var model = new Transformer(P, NEmbd);
        // The framework brings its own default initialisation: N(0,1) for an
        // embedding, a uniform range for a linear layer. The article uses one
        // narrow normal for every table, so the run starts from a small model.
        using (torch.no_grad())
            foreach ((string _, Parameter parameter) in model.named_parameters())
                parameter.normal_(0, 0.08);
        long nParams = model.parameters().Sum(parameter => parameter.numel());
        Console.WriteLine($"model: {nParams} params | embd {NEmbd} | one block | one head");

        // ---- inference only ----------------------------------------------
        if (infer.Length > 0)
        {
            if (!File.Exists(SavePath))
            {
                Console.WriteLine($"no {SavePath} yet: train with --save first");
                return;
            }
            model.load(SavePath); // one line, and the trained weights are back
            Ask(model, infer, p);
            return;
        }

        // ---- one sum, explained -------------------------------------------
        if (explain.Length > 0)
        {
            if (!File.Exists(SavePath))
            {
                Console.WriteLine($"no {SavePath} yet: train with --save first");
                return;
            }
            model.load(SavePath);
            Explain(model, explain, p, note);
            return;
        }

        // ---- training ----------------------------------------------------
        var lossFn = new CrossEntropyLoss();
        // Adam with the decay added to the gradient, as microgpt does, and microgpt's
        // two betas. --adamw swaps in the other way of applying the same number: there
        // the decay shrinks the weights after the step instead of riding on the
        // gradient, and this task never jumps. See the README.
        using torch.optim.Optimizer optimiser = adamw
            ? optim.AdamW(model.parameters(), lr: lr, beta1: 0.85, beta2: 0.99, weight_decay: wd)
            : optim.Adam(model.parameters(), lr: lr, beta1: 0.85, beta2: 0.99, weight_decay: wd);
        Directory.CreateDirectory(Path.GetDirectoryName(CsvPath) ?? ".");
        using var csv = new StreamWriter(CsvPath);
        csv.NewLine = "\n"; // LF everywhere, so a run never shows the CSV as modified
        csv.WriteLine("step,train_loss,train_acc,test_loss,test_acc,param_norm");
        csv.Flush();

        (double Loss, double Acc) Check(Tensor x, Tensor y, int limit)
        {
            using var scope = torch.NewDisposeScope();
            int count = Math.Min(limit, (int)x.shape[0]);
            Tensor logits = model.forward(x.narrow(0, 0, count));
            Tensor targets = y.narrow(0, 0, count);
            double loss = lossFn.forward(logits, targets).item<float>();
            double acc = logits.argmax(-1).eq(targets).sum().item<long>() / (double)count;
            return (loss, acc);
        }

        void LogRow(int step)
        {
            (double trainLoss, double trainAcc) = Check(trainX, trainY, EvalTrain);
            (double testLoss, double testAcc) = Check(testX, testY, testPairs.Count);
            double size = ParamSize(model);
            csv.WriteLine($"{step},{trainLoss:F6},{trainAcc:F6},{testLoss:F6},{testAcc:F6},{size:F4}");
            csv.Flush();
            Console.WriteLine(
                $"step {step,6} | train loss {trainLoss:F4} acc {trainAcc * 100,5:F1}% | test loss {testLoss:F4} acc {testAcc * 100,5:F1}% | size {size:F3} | {(DateTime.UtcNow - started).TotalSeconds,5:F0}s");
        }

        LogRow(0);

        for (int step = 0; step < steps; step++)
        {
            // The last steps take the learning rate to zero, so the run settles on
            // the solution it found instead of ending on a bad oscillation.
            if (anneal > 0 && step >= steps - anneal)
                foreach (var group in optimiser.ParamGroups)
                    group.LearningRate = lr * (steps - step) / (double)anneal;

            using var scope = torch.NewDisposeScope();
            Tensor index = torch.randint(0, trainPairs.Count, new long[] { batch });
            Tensor logits = model.forward(trainX.index_select(0, index));
            Tensor loss = lossFn.forward(logits, trainY.index_select(0, index));

            optimiser.zero_grad();
            loss.backward();          // the whole backward pass: one line
            optimiser.step();         // Adam and the decay, one line

            if ((step + 1) % evalEvery == 0 || step == steps - 1) LogRow(step + 1);
        }

        if (save)
        {
            model.save(SavePath); // the whole state dict, one line
            Console.WriteLine($"saved the model to {SavePath}");
        }

        csv.Dispose();
        Plot.WriteFigures(CsvPath, FigDir);
        Console.WriteLine($"wrote the figures to {FigDir}/");

        foreach ((long a, long b) in new[] { (12L, 35L), (7L, 44L), (50L, 50L), (0L, 13L) })
            Ask(model, $"{a}+{b}", p);
        Console.WriteLine($"total {(DateTime.UtcNow - started).TotalSeconds:F0}s");
    }

    // -----------------------------------------------------------------------

    /// <summary>Every pair, shuffled once. The first TrainFrac of them trains, the rest tests.</summary>
    private static (List<(long A, long B)> Pairs, int Cut) Split(long p)
    {
        List<(long, long)> pairs = [];
        for (long a = 0; a < p; a++)
            for (long b = 0; b < p; b++)
                pairs.Add((a, b));
        long[] order = torch.randperm(pairs.Count).data<long>().ToArray();
        List<(long A, long B)> shuffled = [.. order.Select(i => pairs[(int)i])];
        return (shuffled, (int)(shuffled.Count * TrainFrac + 0.5));
    }

    /// <summary>Two tokens per pair, and the number the model must give.</summary>
    private static (Tensor X, Tensor Y) Tensors(List<(long A, long B)> pairs, long p)
    {
        long[] inputs = new long[pairs.Count * 2];
        long[] answers = new long[pairs.Count];
        for (int i = 0; i < pairs.Count; i++)
        {
            (long a, long b) = pairs[i];
            inputs[i * 2] = a;
            inputs[i * 2 + 1] = b;
            answers[i] = (a + b) % p;
        }
        return (torch.tensor(inputs).reshape(pairs.Count, 2), torch.tensor(answers));
    }

    /// <summary>Write both splits as plain text, in the shape the model reads.</summary>
    private static void WriteRawData(List<(long A, long B)> train, List<(long A, long B)> test, long p)
    {
        Directory.CreateDirectory(DataDir);
        // A newline per line, always: the same bytes on Windows, Linux and macOS,
        // so a run never shows the files as modified.
        File.WriteAllText(Path.Combine(DataDir, "train.txt"), Lines(train, p));
        File.WriteAllText(Path.Combine(DataDir, "test.txt"), Lines(test, p));
    }

    private static string Lines(List<(long A, long B)> pairs, long p) =>
        string.Join('\n', pairs.Select(x => $"{x.A} + {x.B} = {(x.A + x.B) % p}")) + "\n";

    /// <summary>One number for the whole model: how large the parameters are together.</summary>
    private static double ParamSize(torch.nn.Module<Tensor, Tensor> model) =>
        Math.Sqrt((double)model.parameters().Sum(parameter => parameter.detach().pow(2).sum().item<float>()));

    /// <summary>Print the answer for "a+b" and the two runners-up.</summary>
    private static void Ask(torch.nn.Module<Tensor, Tensor> model, string expression, long p)
    {
        if (!Parse(expression, p, out long a, out long b)) return;
        double[] probs = Distribution(model, a, b, p);
        (double value, long index)[] ranked = probs
            .Select((value, index) => (value, (long)index))
            .OrderByDescending(x => x.value)
            .Take(3)
            .ToArray();
        string best = ranked[0].index == (a + b) % p ? "ok" : "wrong";
        string top = string.Join(", ", ranked.Select(x => $"{x.index} ({x.value * 100:F0}%)"));
        Console.WriteLine($"inference {a}+{b} = {ranked[0].index}  [{best}]  top: {top}");
    }

    /// <summary>
    /// Write every one of the 53 answers the model is considering, and draw them.
    ///
    /// A model does not answer, it spreads a probability over the options. The
    /// figure is that spread, and the number in the article is the height of the
    /// tallest bar.
    /// </summary>
    private static void Explain(torch.nn.Module<Tensor, Tensor> model, string expression, long p, string note)
    {
        if (!Parse(expression, p, out long a, out long b)) return;
        double[] probs = Distribution(model, a, b, p);

        Directory.CreateDirectory(Path.GetDirectoryName(ProbabilityCsv) ?? ".");
        using (StreamWriter writer = new(ProbabilityCsv))
        {
            writer.NewLine = "\n";
            writer.WriteLine("token,probability");
            for (int token = 0; token < probs.Length; token++)
                writer.WriteLine($"{token},{probs[token]:F6}");
        }

        int answer = (int)((a + b) % p);
        Plot.WriteDistribution(
            ProbabilityCsv,
            Path.Combine(FigDir, "grokking-probabilities.svg"),
            $"The chance the network gives to each answer, for {a} + {b}" + (note.Length > 0 ? $" — {note}" : ""),
            answer);
        Console.WriteLine($"wrote {ProbabilityCsv} and {FigDir}/grokking-probabilities.svg");
        Console.WriteLine($"the answer is {answer}, and the model gives it {probs[answer] * 100:F1}%");
    }

    /// <summary>One probability per answer token, the way the model spreads them.</summary>
    private static double[] Distribution(torch.nn.Module<Tensor, Tensor> model, long a, long b, long p)
    {
        using var scope = torch.NewDisposeScope();
        Tensor prompt = torch.tensor(new long[] { a, b }).reshape(1, 2);
        Tensor probs = model.forward(prompt).squeeze(0).softmax(0); // the p number tokens
        return [.. probs.data<float>().ToArray().Select(value => (double)value)];
    }

    private static bool Parse(string expression, long p, out long a, out long b)
    {
        string[] parts = expression.Split('+');
        if (parts.Length != 2 || !long.TryParse(parts[0].Trim(), out long first) || !long.TryParse(parts[1].Trim(), out long second))
        {
            Console.WriteLine($"expected a+b, got {expression}");
            a = 0;
            b = 0;
            return false;
        }
        a = ((first % p) + p) % p;
        b = ((second % p) + p) % p;
        return true;
    }

    private static string Arg(string[] args, string name)
    {
        string key = "--" + name;
        for (int i = 0; i < args.Length; i++)
        {
            if (args[i] == key && i + 1 < args.Length) return args[i + 1];
            if (args[i].StartsWith(key + "=", StringComparison.Ordinal)) return args[i][(key.Length + 1)..];
        }
        return "";
    }

    private static string Value(string[] args, string name, string fallback) =>
        Arg(args, name) is { Length: > 0 } found ? found : fallback;

    private static double Number(string[] args, string name, double fallback) =>
        Arg(args, name) is { Length: > 0 } text ? double.Parse(text, System.Globalization.CultureInfo.InvariantCulture) : fallback;

    private static bool Has(string[] args, string name) => args.Contains("--" + name);
}

/// <summary>
/// The whole architecture: one transformer block, read by a linear head.
///
/// The model reads two tokens. The attention step lets each number see the other,
/// the MLP turns what it read into a usable vector, and both positions then vote
/// on the answer, because addition does not care in which order the two numbers
/// arrive. TorchSharp supplies every layer; this class supplies only the wiring.
/// </summary>
internal sealed class Transformer : torch.nn.Module<Tensor, Tensor>
{
    private readonly Embedding _embed;
    private readonly Linear _wq;
    private readonly Linear _wk;
    private readonly Linear _wv;
    private readonly Linear _wo;
    private readonly Linear _fc1;
    private readonly Linear _fc2;
    private readonly Linear _readout;
    private readonly int _embd;

    public Transformer(int vocab, int embd) : base(nameof(Transformer))
    {
        _embd = embd;
        _embed = torch.nn.Embedding(vocab, embd);
        _wq = torch.nn.Linear(embd, embd, hasBias: false);
        _wk = torch.nn.Linear(embd, embd, hasBias: false);
        _wv = torch.nn.Linear(embd, embd, hasBias: false);
        _wo = torch.nn.Linear(embd, embd, hasBias: false);
        _fc1 = torch.nn.Linear(embd, embd, hasBias: false);
        _fc2 = torch.nn.Linear(embd, embd, hasBias: false);
        _readout = torch.nn.Linear(embd, 53, hasBias: false);
        RegisterComponents();
    }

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

    /// <summary>Keep every vector in a stable range. No parameters.</summary>
    private static Tensor RmsNorm(Tensor x) =>
        x / sqrt(x.pow(2).mean(new long[] { -1 }, keepdim: true) + 1e-5);
}
