using System.Numerics;

namespace Accord.Math;

/// <summary>
///  Extension methods from Accord.Math for vector and matrix data types.
/// </summary>
public static class NumericsExtensions
{
    /// <summary>
    /// Returns maximum value of the vector.
    /// </summary>
    ///
    /// <remarks><para>Returns maximum value of all 3 vector's coordinates.</para></remarks>
    ///
    public static float Max(this Vector3 v)
    {
        return (v.X > v.Y) ? ((v.X > v.Z) ? v.X : v.Z) : ((v.Y > v.Z) ? v.Y : v.Z);
    }

    /// <summary>
    /// Returns minimum value of the vector.
    /// </summary>
    ///
    /// <remarks><para>Returns minimum value of all 3 vector's coordinates.</para></remarks>
    ///
    public static float Min(this Vector3 v)
    {
        return (v.X < v.Y) ? ((v.X < v.Z) ? v.X : v.Z) : ((v.Y < v.Z) ? v.Y : v.Z);
    }

    /// <summary>
    /// Returns index of the coordinate with maximum value.
    /// </summary>
    ///
    /// <remarks><para>Returns index of the coordinate, which has the maximum value - 0 for X,
    /// 1 for Y or 2 for Z.</para>
    /// 
    /// <para><note>If there are multiple coordinates which have the same maximum value, the
    /// property returns smallest index.</note></para>
    /// </remarks>
    ///
    public static int MaxIndex(this Vector3 v)
    {
        return (v.X >= v.Y) ? ((v.X >= v.Z) ? 0 : 2) : ((v.Y >= v.Z) ? 1 : 2);
    }

    /// <summary>
    /// Returns index of the coordinate with minimum value.
    /// </summary>
    ///
    /// <remarks><para>Returns index of the coordinate, which has the minimum value - 0 for X,
    /// 1 for Y or 2 for Z.</para>
    /// 
    /// <para><note>If there are multiple coordinates which have the same minimum value, the
    /// property returns smallest index.</note></para>
    /// </remarks>
    ///
    public static int MinIndex(this Vector3 v)
    {
        return (v.X <= v.Y) ? ((v.X <= v.Z) ? 0 : 2) : ((v.Y <= v.Z) ? 1 : 2);
    }

    /// <summary>
    /// Normalizes the vector by dividing it’s all coordinates with the vector's norm.
    /// </summary>
    /// 
    /// <returns>Returns the value of vectors’ norm before normalization.</returns>
    ///
    public static float Normalize(this Vector3 v)
    {
        float norm = v.Length(); //  (float)System.Math.Sqrt(X * X + Y * Y + Z * Z);
        float invNorm = 1.0f / norm;

        v.X *= invNorm;
        v.Y *= invNorm;
        v.Z *= invNorm;

        return norm;
    }

    /// <summary>
    /// Inverse the vector.
    /// </summary>
    /// 
    /// <returns>Returns a vector with all coordinates equal to 1.0 divided by the value of corresponding coordinate
    /// in this vector (or equal to 0.0 if this vector has corresponding coordinate also set to 0.0).</returns>
    ///
    public static Vector3 Inverse(this Vector3 v)
    {
        return new Vector3(
            (v.X == 0) ? 0 : 1.0f / v.X,
            (v.Y == 0) ? 0 : 1.0f / v.Y,
            (v.Z == 0) ? 0 : 1.0f / v.Z);
    }

    /// <summary>
    /// Converts the vector to a 3D vector.
    /// </summary>
    /// 
    /// <returns>Returns 3D vector which has X/Y/Z coordinates equal to X/Y/Z coordinates
    /// of this vector divided by W.</returns>
    /// 
    public static Vector3 ToVector3(this Vector4 v)
    {
        return new Vector3(v.X / v.W, v.Y / v.W, v.Z / v.W);
    }

    /// <summary>
    /// Multiplies specified matrix by the specified vector.
    /// </summary>
    /// 
    /// <param name="matrix">Matrix to multiply by vector.</param>
    /// <param name="vector">Vector to multiply matrix by.</param>
    /// 
    /// <returns>Returns new vector which is the result of multiplication of the specified matrix
    /// by the specified vector.</returns>
    ///
    public static Vector4 Multiply(this Matrix4x4 matrix, Vector4 vector)
    {
        return new Vector4(
            matrix.M11 * vector.X + matrix.M12 * vector.Y + matrix.M13 * vector.Z + matrix.M14 * vector.W,
            matrix.M21 * vector.X + matrix.M22 * vector.Y + matrix.M23 * vector.Z + matrix.M24 * vector.W,
            matrix.M31 * vector.X + matrix.M32 * vector.Y + matrix.M33 * vector.Z + matrix.M34 * vector.W,
            matrix.M41 * vector.X + matrix.M42 * vector.Y + matrix.M43 * vector.Z + matrix.M44 * vector.W
            );
    }

}
