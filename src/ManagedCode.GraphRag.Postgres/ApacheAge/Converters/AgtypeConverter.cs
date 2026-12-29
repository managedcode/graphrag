using System.Text;
using GraphRag.Storage.Postgres.ApacheAge.Types;
using Npgsql.Internal;

namespace GraphRag.Storage.Postgres.ApacheAge.Converters;

internal sealed class AgtypeConverter : PgBufferedConverter<Agtype>
{
    // AGE agtype_send/agtype_recv use a version byte followed by the UTF-8 text.
    private const byte WireVersion = 1;

    protected override Size BindValue(in BindContext context, Agtype value, ref object? writeState)
    {
        var byteCount = Encoding.UTF8.GetByteCount(value.GetString());
        return checked(1 + byteCount);
    }

    public override ConverterDescriptor GetDescriptor(in DescriptorContext context) =>
        new() { BufferRequirements = BufferRequirements.Value };

    public override Agtype Read(PgReader reader)
    {
        if (reader.ReadByte() != WireVersion)
        {
            throw new InvalidDataException("Unsupported AGE agtype wire version.");
        }

        var textBytes = reader.ReadBytes(reader.CurrentRemaining);
        var text = Encoding.UTF8.GetString(textBytes);

        return new(text);
    }

    public override void Write(PgWriter writer, Agtype value)
    {
        var bytes = Encoding.UTF8.GetBytes(value.GetString());
        writer.WriteByte(WireVersion);
        writer.WriteBytes(bytes);
    }
}
