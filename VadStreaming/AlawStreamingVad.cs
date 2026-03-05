using VadSharp;

namespace VadStreaming;

/// <summary>
/// Streams G.711 A-law (ALAW) encoded audio into the Silero VAD model and raises
/// events whenever speech starts or ends.
/// </summary>
/// <remarks>
/// <para>
/// ALAW audio is always captured at <b>8 000 Hz</b>, one byte per sample.
/// The model processes 256-sample windows (32 ms each) and emits:
/// <list type="bullet">
///   <item><see cref="SpeechStarted"/> – raised once a run of speech windows
///         exceeds <c>minSpeechMs</c>.</item>
///   <item><see cref="SpeechEnded"/> – raised once a run of silence windows
///         exceeds <c>minSilenceMs</c>.</item>
/// </list>
/// </para>
/// <para><b>Not thread-safe.</b> Serialise calls to <see cref="Write"/> from a
/// single thread or add your own synchronisation.</para>
/// <para>
/// You must supply the <c>silero_vad.onnx</c> model file.  Download it from<br/>
/// https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx
/// </para>
/// </remarks>
public sealed class AlawStreamingVad : IDisposable
{
    // ── Constants ────────────────────────────────────────────────────────────

    /// <summary>ALAW / Silero VAD 8 kHz sample rate.</summary>
    public const int SampleRate = 8_000;

    /// <summary>Window size required by Silero VAD at 8 kHz (256 samples = 32 ms).</summary>
    public const int WindowSize = 256;

    private const float DefaultThreshold    = 0.5f;
    private const float ThresholdGap        = 0.15f;   // negThreshold = threshold - gap

    // ── Configuration ────────────────────────────────────────────────────────

    private readonly float _threshold;
    private readonly float _negThreshold;
    private readonly int   _speechWindowsNeeded;   // consecutive windows before SpeechStarted fires
    private readonly int   _silenceWindowsNeeded;  // consecutive windows before SpeechEnded fires

    // ── Model ────────────────────────────────────────────────────────────────

    private readonly VadOnnxModel _model;

    // ── Streaming state ──────────────────────────────────────────────────────

    private readonly float[] _windowBuffer    = new float[WindowSize];
    private readonly byte[]  _alawWindowBuffer = new byte[WindowSize];  // mirrors _windowBuffer, raw ALAW bytes
    private int   _bufferFill;       // samples currently stored in _windowBuffer
    private long  _totalSamples;     // total samples consumed since construction / last Reset

    private bool  _speaking;
    private bool  _collecting;          // true while buffering potential / confirmed speech ALAW bytes
    private int   _speechCount;         // consecutive speech windows seen
    private int   _silenceCount;        // consecutive silence windows seen
    private long  _speechStartSample;   // sample offset where the current speech run began
    private long  _silenceStartSample;  // sample offset where the current silence run began

    // Growing buffer for raw ALAW bytes; converted to array when SpeechEnded fires.
    private readonly List<byte> _speechAlawBuffer = new();

    // ── Events ───────────────────────────────────────────────────────────────

    /// <summary>
    /// Raised on the calling thread when the VAD detects the beginning of speech,
    /// after <c>minSpeechMs</c> of continuous speech have been observed.
    /// </summary>
    public event EventHandler<VadSpeechEventArgs>? SpeechStarted;

    /// <summary>
    /// Raised on the calling thread when the VAD detects the end of speech,
    /// after <c>minSilenceMs</c> of continuous silence have been observed.
    /// </summary>
    public event EventHandler<VadSpeechEventArgs>? SpeechEnded;

    // ── Constructor ──────────────────────────────────────────────────────────

    /// <summary>
    /// Creates a new <see cref="AlawStreamingVad"/> instance.
    /// </summary>
    /// <param name="onnxModelPath">
    ///   Path to <c>silero_vad.onnx</c>.  See class remarks for a download link.
    /// </param>
    /// <param name="threshold">
    ///   Speech probability threshold for the Silero model (default 0.5).
    ///   Higher values → fewer false positives; lower values → fewer misses.
    /// </param>
    /// <param name="minSpeechMs">
    ///   Minimum duration of continuous speech (ms) before
    ///   <see cref="SpeechStarted"/> is raised (default 250 ms).
    /// </param>
    /// <param name="minSilenceMs">
    ///   Minimum duration of continuous silence (ms) before
    ///   <see cref="SpeechEnded"/> is raised (default 100 ms).
    /// </param>
    /// <param name="useDirectML">
    ///   When <c>true</c> (default) the ONNX runtime will try to use DirectML
    ///   GPU acceleration and fall back to CPU automatically.
    /// </param>
    public AlawStreamingVad(
        string onnxModelPath,
        float  threshold    = DefaultThreshold,
        int    minSpeechMs  = 250,
        int    minSilenceMs = 100,
        bool   useDirectML  = true)
    {
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException(
                $"Silero VAD ONNX model not found: {onnxModelPath}. " +
                "Download it from https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx",
                onnxModelPath);

        _threshold   = threshold;
        _negThreshold = threshold - ThresholdGap;

        // Convert millisecond durations to window counts (1 window = 32 ms at 8 kHz).
        double windowMs = (double)WindowSize / SampleRate * 1000.0;
        _speechWindowsNeeded  = Math.Max(1, (int)Math.Ceiling(minSpeechMs  / windowMs));
        _silenceWindowsNeeded = Math.Max(1, (int)Math.Ceiling(minSilenceMs / windowMs));

        _model = new VadOnnxModel(onnxModelPath, useDirectML);
    }

    // ── Public API ───────────────────────────────────────────────────────────

    /// <summary>
    /// Returns <c>true</c> while the VAD believes speech is active
    /// (after <see cref="SpeechStarted"/> has fired and before the next
    /// <see cref="SpeechEnded"/>).
    /// </summary>
    public bool IsSpeaking => _speaking;

    /// <summary>Total ALAW bytes consumed since construction or last <see cref="Reset"/>.</summary>
    public long TotalSamplesFed => _totalSamples;

    /// <summary>
    /// Feeds a full byte array of ALAW-encoded audio into the VAD.
    /// </summary>
    public void Write(byte[] alawData)
        => Write(alawData, 0, alawData.Length);

    /// <summary>
    /// Feeds <paramref name="count"/> ALAW bytes starting at
    /// <paramref name="offset"/> into the VAD.
    /// </summary>
    public void Write(byte[] alawData, int offset, int count)
    {
        int end = offset + count;
        for (int i = offset; i < end; i++)
        {
            _alawWindowBuffer[_bufferFill] = alawData[i];
            _windowBuffer[_bufferFill++]   = AlawDecoder.DecodeSample(alawData[i]);
            _totalSamples++;

            if (_bufferFill == WindowSize)
            {
                ProcessWindow();
                _bufferFill = 0;
            }
        }
    }

    /// <summary>
    /// Processes any remaining buffered samples (zero-padded to a full window).
    /// Call this when the audio stream ends to ensure the last partial window
    /// is evaluated.  If speech was still active a <see cref="SpeechEnded"/>
    /// event is raised immediately.
    /// </summary>
    public void Flush()
    {
        if (_bufferFill > 0)
        {
            // Zero-pad to a full window.
            Array.Clear(_windowBuffer,    _bufferFill, WindowSize - _bufferFill);
            Array.Clear(_alawWindowBuffer, _bufferFill, WindowSize - _bufferFill);
            _totalSamples += WindowSize - _bufferFill;
            ProcessWindow();
            _bufferFill = 0;
        }

        // If we were still speaking, close the segment.
        if (_speaking)
        {
            _speaking   = false;
            _collecting = false;
            byte[] data = _speechAlawBuffer.ToArray();
            _speechAlawBuffer.Clear();
            SpeechEnded?.Invoke(this, new VadSpeechEventArgs(
                VadSpeechEventType.SpeechEnded, _totalSamples, data));
        }
    }

    /// <summary>
    /// Resets the VAD state and model hidden states so the next call to
    /// <see cref="Write"/> starts fresh (e.g. between audio files).
    /// </summary>
    public void Reset()
    {
        _model.ResetStates();
        _bufferFill          = 0;
        _totalSamples        = 0;
        _speaking            = false;
        _collecting          = false;
        _speechCount         = 0;
        _silenceCount        = 0;
        _speechStartSample   = 0;
        _silenceStartSample  = 0;
        _speechAlawBuffer.Clear();
    }

    /// <inheritdoc/>
    public void Dispose() => _model.Dispose();

    // ── Private helpers ──────────────────────────────────────────────────────

    private void ProcessWindow()
    {
        // Copy window so the model call does not mutate our buffer.
        float[] window = (float[])_windowBuffer.Clone();
        float prob = _model.Call(new[] { window }, SampleRate)[0];

        long windowStartSample = _totalSamples - WindowSize;

        // If we are already collecting, absorb this window's raw ALAW bytes now
        // (before any state change that might stop collection).
        if (_collecting)
            _speechAlawBuffer.AddRange(_alawWindowBuffer);

        if (prob >= _threshold)
        {
            // ── Speech frame ────────────────────────────────────────────────
            _silenceCount = 0;

            if (!_speaking)
            {
                if (_speechCount == 0)
                {
                    _speechStartSample = windowStartSample;

                    // Start collecting from the very first speech-candidate window.
                    if (!_collecting)
                    {
                        _collecting = true;
                        _speechAlawBuffer.AddRange(_alawWindowBuffer);
                    }
                }

                _speechCount++;

                if (_speechCount >= _speechWindowsNeeded)
                {
                    _speaking     = true;
                    _speechCount  = 0;
                    SpeechStarted?.Invoke(this, new VadSpeechEventArgs(
                        VadSpeechEventType.SpeechStarted, _speechStartSample));
                }
            }
        }
        else if (prob < _negThreshold)
        {
            // ── Silence frame ────────────────────────────────────────────────
            _speechCount = 0;

            if (!_speaking && _collecting)
            {
                // False-start: discard buffered bytes and stop collecting.
                _speechAlawBuffer.Clear();
                _collecting = false;
            }

            if (_speaking)
            {
                if (_silenceCount == 0)
                    _silenceStartSample = windowStartSample;

                _silenceCount++;

                if (_silenceCount >= _silenceWindowsNeeded)
                {
                    _speaking      = false;
                    _silenceCount  = 0;
                    _collecting    = false;
                    byte[] data    = _speechAlawBuffer.ToArray();
                    _speechAlawBuffer.Clear();
                    SpeechEnded?.Invoke(this, new VadSpeechEventArgs(
                        VadSpeechEventType.SpeechEnded, _silenceStartSample, data));
                }
            }
        }
        // Probability in dead zone [negThreshold, threshold) → do not change counts.
    }
}
