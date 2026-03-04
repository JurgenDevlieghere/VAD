using System.Diagnostics;
using VadStreaming;

// ─────────────────────────────────────────────────────────────────────────────
// VadStreaming.Test
//
// Processes every *.alaw file in the ./input directory through AlawStreamingVad
// and prints the detected speech segments to the console.
//
// Usage:
//   dotnet run [<path-to-silero_vad.onnx>]
//
// If no model path is supplied the program looks for silero_vad.onnx next to
// the executable and then in the current working directory.
//
// Download the model from:
//   https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx
// ─────────────────────────────────────────────────────────────────────────────

const int ChunkBytes = 1_600;   // 200 ms of ALAW at 8 kHz (simulates streaming)

// ── Locate model ──────────────────────────────────────────────────────────────
string modelPath = args.Length > 0
    ? args[0]
    : FindModelPath();

if (!File.Exists(modelPath))
{
    Console.Error.WriteLine($"[ERROR] Model not found: {modelPath}");
    Console.Error.WriteLine(
        "Download silero_vad.onnx from:\n" +
        "  https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx");
    return 1;
}

Console.WriteLine($"Model : {modelPath}");

// ── Locate input directory ───────────────────────────────────────────────────
string inputDir = Path.Combine(AppContext.BaseDirectory, "input");
if (!Directory.Exists(inputDir))
    inputDir = Path.GetFullPath(Path.Combine(
        AppContext.BaseDirectory, "..", "..", "..", "..", "input")); // repo root

if (!Directory.Exists(inputDir))
    inputDir = Path.Combine(Directory.GetCurrentDirectory(), "input");

string[] alawFiles = Directory.GetFiles(inputDir, "*.alaw");
if (alawFiles.Length == 0)
{
    Console.Error.WriteLine($"[ERROR] No *.alaw files found in: {inputDir}");
    return 2;
}

Console.WriteLine($"Input : {inputDir}  ({alawFiles.Length} file(s))\n");

// ── Process each file ────────────────────────────────────────────────────────
using var vad = new AlawStreamingVad(
    onnxModelPath: modelPath,
    threshold:     0.5f,
    minSpeechMs:   250,
    minSilenceMs:  100,
    useDirectML:   true);

// start timer to measure total processing time
var stopwatch = Stopwatch.StartNew();

foreach (string alawFile in alawFiles.OrderBy(f => f))
{
    Console.WriteLine($"── {Path.GetFileName(alawFile)} ──────────────────────────────────────");

    var segments = new List<(TimeSpan start, TimeSpan? end)>();
    TimeSpan? speechStart = null;

    EventHandler<VadSpeechEventArgs> onSpeechStarted = (_, e) =>
    {
        speechStart = e.TimeOffset;
        Console.WriteLine($"  ▶ speech started  @ {e.TimeOffset:mm\\:ss\\.fff}  (sample {e.SampleOffset})");
    };

    EventHandler<VadSpeechEventArgs> onSpeechEnded = (_, e) =>
    {
        Console.WriteLine($"  ■ speech ended    @ {e.TimeOffset:mm\\:ss\\.fff}  (sample {e.SampleOffset})");
        segments.Add((speechStart ?? TimeSpan.Zero, e.TimeOffset));
        speechStart = null;
    };

    vad.SpeechStarted += onSpeechStarted;
    vad.SpeechEnded   += onSpeechEnded;

    // Reset between files so model hidden states are fresh.
    vad.Reset();

    byte[] fileBytes = File.ReadAllBytes(alawFile);
    int offset = 0;

    // Stream the file in chunks to simulate real-time ingress.
    while (offset < fileBytes.Length)
    {
        int chunkSize = Math.Min(ChunkBytes, fileBytes.Length - offset);
        vad.Write(fileBytes, offset, chunkSize);
        offset += chunkSize;
    }

    // Flush any remaining buffered samples and close open speech segment.
    vad.Flush();

    if (speechStart.HasValue)
        segments.Add((speechStart.Value, null));

    if (segments.Count == 0)
    {
        Console.WriteLine("  (no speech detected)");
    }
    else
    {
        Console.WriteLine($"\n  Summary: {segments.Count} segment(s)");
        foreach (var (start, end) in segments)
        {
            string endStr = end.HasValue ? end.Value.ToString(@"mm\:ss\.fff") : "…";
            Console.WriteLine($"    {start:mm\\:ss\\.fff} → {endStr}");
        }
    }

    Console.WriteLine();

    // Detach per-file handlers before the next iteration.
    vad.SpeechStarted -= onSpeechStarted;
    vad.SpeechEnded   -= onSpeechEnded;
}

stopwatch.Stop();
Console.WriteLine($"Total processing time: {stopwatch.Elapsed:mm\\:ss\\.fff}");

Console.WriteLine("Done.");
return 0;

// ── Helper ───────────────────────────────────────────────────────────────────
static string FindModelPath()
{
    string[] candidates =
    [
        Path.Combine(AppContext.BaseDirectory, "silero_vad.onnx"),
        Path.Combine(AppContext.BaseDirectory, "resources", "silero_vad.onnx"),
        Path.Combine(Directory.GetCurrentDirectory(), "silero_vad.onnx"),
    ];
    return candidates.FirstOrDefault(File.Exists) ?? candidates[0];
}
