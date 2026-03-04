namespace VadStreaming;

/// <summary>
/// Decodes G.711 A-law (ALAW) encoded bytes to normalised PCM float samples.
/// ALAW is always encoded at 8 000 Hz, one byte per sample.
/// </summary>
public static class AlawDecoder
{
    // Pre-built 256-entry look-up table for fast decoding.
    private static readonly float[] Table = BuildTable();

    private static float[] BuildTable()
    {
        var table = new float[256];
        for (int i = 0; i < 256; i++)
        {
            // XOR with 0x55 reverses the bit-toggling applied during encoding.
            int x = i ^ 0x55;

            int sign     = x & 0x80;
            int exponent = (x >> 4) & 0x07;
            int mantissa = x & 0x0F;

            int linear;
            if (exponent == 0)
            {
                linear = (mantissa << 1) | 1;
            }
            else
            {
                linear = ((mantissa | 0x10) << 1) | 1;
                linear <<= exponent - 1;
            }

            if (sign == 0)
                linear = -linear;

            // Normalise to [-1.0, +1.0].  A-law full scale is ±4096 (12-bit).
            table[i] = linear / 4096.0f;
        }
        return table;
    }

    /// <summary>Decodes a full ALAW byte array to a float sample array.</summary>
    public static float[] Decode(byte[] alawData)
        => Decode(alawData, 0, alawData.Length);

    /// <summary>Decodes <paramref name="count"/> ALAW bytes starting at <paramref name="offset"/>.</summary>
    public static float[] Decode(byte[] alawData, int offset, int count)
    {
        var samples = new float[count];
        for (int i = 0; i < count; i++)
            samples[i] = Table[alawData[offset + i]];
        return samples;
    }

    /// <summary>Decodes a single ALAW byte to a normalised float sample.</summary>
    public static float DecodeSample(byte alaw) => Table[alaw];
}
