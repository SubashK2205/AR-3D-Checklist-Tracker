using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Rendering;

namespace IndustrialAR.CAD
{
    /// <summary>
    /// Creates cross-pipeline (URP and Built-in) status materials for AR overlays,
    /// including the translucent 3D Red Ghost material for confirmed MISSING components.
    /// </summary>
    public class InspectionMaterialLibrary
    {
        private readonly Dictionary<InspectionStatus, Material> _statusMaterials = new();
        private readonly Shader _baseShader;
        private readonly bool _isUrp;

        public InspectionMaterialLibrary()
        {
            Shader urpLit = Shader.Find("Universal Render Pipeline/Lit");
            if (urpLit != null)
            {
                _baseShader = urpLit;
                _isUrp = true;
            }
            else
            {
                _baseShader = Shader.Find("Standard");
                _isUrp = false;
            }

            _statusMaterials[InspectionStatus.PRESENT] = CreateTransparentMaterial("AR_Present_Green", new Color(0.13f, 0.78f, 0.37f, 0.45f), true);
            _statusMaterials[InspectionStatus.MISSING] = CreateTransparentMaterial("AR_Missing_RedGhost", new Color(0.94f, 0.18f, 0.18f, 0.48f), true);
            _statusMaterials[InspectionStatus.MISPLACED] = CreateTransparentMaterial("AR_Misplaced_RedAmber", new Color(0.96f, 0.32f, 0.10f, 0.55f), true);
            _statusMaterials[InspectionStatus.MISALIGNED] = CreateTransparentMaterial("AR_Misaligned_Yellow", new Color(0.96f, 0.78f, 0.10f, 0.52f), true);
            _statusMaterials[InspectionStatus.EXTRA] = CreateTransparentMaterial("AR_Extra_Orange", new Color(0.98f, 0.52f, 0.08f, 0.55f), true);

            Material greyMat = CreateTransparentMaterial("AR_Neutral_Grey", new Color(0.55f, 0.58f, 0.64f, 0.28f), false);
            _statusMaterials[InspectionStatus.OCCLUDED] = greyMat;
            _statusMaterials[InspectionStatus.UNCERTAIN] = greyMat;
            _statusMaterials[InspectionStatus.NOT_VERIFIABLE] = greyMat;
        }

        public Material GetStatusMaterial(InspectionStatus status)
        {
            return _statusMaterials.TryGetValue(status, out Material mat) ? mat : _statusMaterials[InspectionStatus.UNCERTAIN];
        }

        public Material CreateCadPreviewMaterial(string name, Color rgba)
        {
            var mat = new Material(_baseShader) { name = $"CAD_{name}" };
            Color opaque = new Color(rgba.r, rgba.g, rgba.b, 1.0f);
            if (_isUrp)
            {
                mat.SetColor("_BaseColor", opaque);
                mat.SetFloat("_Smoothness", 0.55f);
                mat.SetFloat("_Metallic", 0.35f);
            }
            else
            {
                mat.color = opaque;
                mat.SetFloat("_Glossiness", 0.55f);
                mat.SetFloat("_Metallic", 0.35f);
            }
            return mat;
        }

        private Material CreateTransparentMaterial(string matName, Color color, bool emissive)
        {
            var mat = new Material(_baseShader) { name = matName };
            if (_isUrp)
            {
                mat.SetFloat("_Surface", 1f); // Transparent
                mat.SetFloat("_Blend", 0f);   // Alpha
                mat.SetInt("_SrcBlend", (int)BlendMode.SrcAlpha);
                mat.SetInt("_DstBlend", (int)BlendMode.OneMinusSrcAlpha);
                mat.SetInt("_ZWrite", 0);
                mat.EnableKeyword("_SURFACE_TYPE_TRANSPARENT");
                mat.renderQueue = (int)RenderQueue.Transparent;
                mat.SetColor("_BaseColor", color);
                if (emissive)
                {
                    mat.EnableKeyword("_EMISSION");
                    mat.SetColor("_EmissionColor", new Color(color.r, color.g, color.b, 1f) * 0.35f);
                }
            }
            else
            {
                mat.SetFloat("_Mode", 3f); // Transparent
                mat.SetInt("_SrcBlend", (int)BlendMode.SrcAlpha);
                mat.SetInt("_DstBlend", (int)BlendMode.OneMinusSrcAlpha);
                mat.SetInt("_ZWrite", 0);
                mat.DisableKeyword("_ALPHATEST_ON");
                mat.EnableKeyword("_ALPHABLEND_ON");
                mat.DisableKeyword("_ALPHAPREMULTIPLY_ON");
                mat.renderQueue = (int)RenderQueue.Transparent;
                mat.color = color;
                if (emissive)
                {
                    mat.EnableKeyword("_EMISSION");
                    mat.SetColor("_EmissionColor", new Color(color.r, color.g, color.b, 1f) * 0.35f);
                }
            }
            return mat;
        }
    }
}
