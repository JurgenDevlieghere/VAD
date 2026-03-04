namespace VadStreaming;

/// <summary>Type of voice-activity event fired by <see cref="AlawStreamingVad"/>.</summary>
public enum VadSpeechEventType
{
    /// <summary>Speech was detected after the configured minimum speech duration.</summary>
    SpeechStarted,

    /// <summary>Speech ended after the configured minimum silence duration.</summary>
    SpeechEnded
}

/// <summary>Event data for a VAD speech event.</summary>
public sealed class VadSpeechEventArgs : EventArgs
{
    /// <summary>Whether speech started or ended.</summary>
    public VadSpeechEventType EventType { get; }

    /// <summary>
    /// Approximate stream offset (in samples at 8 000 Hz) where the event occurred.
    /// </summary>
    public long SampleOffset { get; }

    /// <summary>
    /// Approximate stream offset as a <see cref="TimeSpan"/> (assuming 8 000 Hz).
    /// </summary>
    public TimeSpan TimeOffset => TimeSpan.FromSeconds((double)SampleOffset / AlawStreamingVad.SampleRate);

    internal VadSpeechEventArgs(VadSpeechEventType eventType, long sampleOffset)
    {
        EventType    = eventType;
        SampleOffset = sampleOffset;
    }
}
