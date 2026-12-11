using System;
using System.Collections.Generic;
using System.Globalization;
using UnityEngine;
using UnityEngine.Rendering;

namespace IndustrialAR.CAD
{
    /// <summary>
    /// Zero-dependency runtime Wavefront OBJ mesh importer for CAD components.
    /// Converts right-handed CAD local coordinates (Z-up, mm) to Unity left-handed
    /// local coordinates (Y-up, meters) to match Transform3D.to_unity_meters().
    /// </summary>
    public static class RuntimeObjMeshImporter
    {
        public static Mesh ParseObj(string objText, float scaleToMeters = 0.001f, string meshName = "CADComponent")
        {
            var rawPositions = new List<Vector3>(1024);
            var outVertices = new List<Vector3>(2048);
            var outTriangles = new List<int>(3072);

            if (string.IsNullOrEmpty(objText))
            {
                return new Mesh { name = meshName };
            }

            string[] lines = objText.Split(new[] { '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries);
            var ci = CultureInfo.InvariantCulture;

            foreach (string rawLine in lines)
            {
                string line = rawLine.Trim();
                if (line.Length == 0 || line[0] == '#')
                    continue;

                if (line.StartsWith("v "))
                {
                    string[] parts = line.Split(new[] { ' ', '\t' }, StringSplitOptions.RemoveEmptyEntries);
                    if (parts.Length >= 4)
                    {
                        float cadX = float.Parse(parts[1], ci) * scaleToMeters;
                        float cadY = float.Parse(parts[2], ci) * scaleToMeters;
                        float cadZ = float.Parse(parts[3], ci) * scaleToMeters;

                        // Right-handed Z-up -> Unity Left-handed Y-up: swap Y and Z
                        rawPositions.Add(new Vector3(cadX, cadZ, cadY));
                    }
                }
                else if (line.StartsWith("f "))
                {
                    string[] parts = line.Split(new[] { ' ', '\t' }, StringSplitOptions.RemoveEmptyEntries);
                    if (parts.Length < 4)
                        continue;

                    int polyVertCount = parts.Length - 1;
                    int baseVertIndex = outVertices.Count;

                    for (int i = 1; i < parts.Length; i++)
                    {
                        string token = parts[i];
                        int slashIdx = token.IndexOf('/');
                        string vIdxStr = slashIdx >= 0 ? token.Substring(0, slashIdx) : token;
                        int vIdx = int.Parse(vIdxStr, ci);
                        int resolved = vIdx > 0 ? vIdx - 1 : rawPositions.Count + vIdx;
                        outVertices.Add(rawPositions[Mathf.Clamp(resolved, 0, rawPositions.Count - 1)]);
                    }

                    // Because swapping Y and Z flips handedness, reverse triangle winding (0, i+1, i)
                    for (int i = 1; i < polyVertCount - 1; i++)
                    {
                        outTriangles.Add(baseVertIndex);
                        outTriangles.Add(baseVertIndex + i + 1);
                        outTriangles.Add(baseVertIndex + i);
                    }
                }
            }

            var mesh = new Mesh
            {
                name = meshName,
                indexFormat = outVertices.Count > 65000 ? IndexFormat.UInt32 : IndexFormat.UInt16
            };
            mesh.SetVertices(outVertices);
            mesh.SetTriangles(outTriangles, 0);
            mesh.RecalculateNormals();
            mesh.RecalculateBounds();
            return mesh;
        }
    }
}
