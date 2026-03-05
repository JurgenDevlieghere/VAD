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

    /// <summary>
    /// The raw G.711 A-law bytes of the detected speech segment, from the first
    /// speech window through the confirming silence window.
    /// Only populated for <see cref="VadSpeechEventType.SpeechEnded"/> events;
    /// <c>null</c> for <see cref="VadSpeechEventType.SpeechStarted"/>.
    /// </summary>
    public byte[]? AlawData { get; }

    internal VadSpeechEventArgs(VadSpeechEventType eventType, long sampleOffset, byte[]? alawData = null)
    {
        EventType    = eventType;
        SampleOffset = sampleOffset;
        AlawData     = alawData;
    }
}
