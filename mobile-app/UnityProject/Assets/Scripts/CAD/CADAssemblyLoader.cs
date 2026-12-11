using System;
using System.Collections;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Networking;

namespace IndustrialAR.CAD
{
    /// <summary>
    /// Attached to each instantiated CAD component GameObject in Unity.
    /// Preserves stable Component ID, expected transform, and renders either the native
    /// CAD preview or live AR status overlays (e.g., pulsing 3D Red Ghost when MISSING).
    /// </summary>
    public class CADComponentNode : MonoBehaviour
    {
        public string ComponentId { get; private set; }
        public string ComponentName { get; private set; }
        public InspectionStatus CurrentStatus { get; private set; } = InspectionStatus.CAD_PREVIEW;

        private MeshRenderer _renderer;
        private Material _cadPreviewMaterial;
        private InspectionMaterialLibrary _materials;

        public void Initialize(
            CADComponentDto dto,
            MeshRenderer meshRenderer,
            Material cadPreviewMat,
            InspectionMaterialLibrary materialLib)
        {
            ComponentId = dto.component_id;
            ComponentName = dto.name;
            _renderer = meshRenderer;
            _cadPreviewMaterial = cadPreviewMat;
            _materials = materialLib;
            SetStatus(InspectionStatus.CAD_PREVIEW);
        }

        public void SetStatus(InspectionStatus status)
        {
            CurrentStatus = status;
            if (_renderer == null)
                return;

            if (status == InspectionStatus.CAD_PREVIEW)
            {
                _renderer.sharedMaterial = _cadPreviewMaterial;
            }
            else
            {
                _renderer.sharedMaterial = _materials.GetStatusMaterial(status);
            }
        }

        private void Update()
        {
            // Subtle breathing pulse for confirmed MISSING red ghosts so inspectors spot them immediately
            if (CurrentStatus == InspectionStatus.MISSING && _renderer != null)
            {
                float pulse = 0.35f + 0.22f * Mathf.Sin(Time.time * 3.8f);
                Material mat = _renderer.material;
                if (mat.HasProperty("_BaseColor"))
                {
                    Color c = mat.GetColor("_BaseColor");
                    c.a = pulse;
                    mat.SetColor("_BaseColor", c);
                }
                else if (mat.HasProperty("_Color"))
                {
                    Color c = mat.color;
                    c.a = pulse;
                    mat.color = c;
                }
            }
        }
    }

    /// <summary>
    /// Downloads processed CAD assembly metadata and component meshes from the FastAPI backend
    /// and reconstructs the exact 3D assembly hierarchy in Unity (Android & iOS).
    /// </summary>
    public class CADAssemblyLoader : MonoBehaviour
    {
        [Header("Backend Configuration")]
        [SerializeField] private string backendBaseUrl = "http://127.0.0.1:8000";
        [SerializeField] private string targetModelId = "";
        [SerializeField] private bool autoLoadOnStart = false;

        [Header("Assembly Root")]
        [SerializeField] private Transform assemblyParent;

        private readonly Dictionary<string, CADComponentNode> _componentNodes = new();
        private InspectionMaterialLibrary _materialLibrary;
        private GameObject _currentAssemblyRoot;

        public IReadOnlyDictionary<string, CADComponentNode> ComponentNodes => _componentNodes;

        private void Awake()
        {
            _materialLibrary = new InspectionMaterialLibrary();
        }

        private void Start()
        {
            if (autoLoadOnStart && !string.IsNullOrWhiteSpace(targetModelId))
            {
                LoadAssembly(targetModelId);
            }
        }

        public void LoadAssembly(string modelId, Action<bool, string> onCompleted = null)
        {
            targetModelId = modelId;
            StartCoroutine(LoadAssemblyCoroutine(modelId, onCompleted));
        }

        public bool ApplyComponentStatus(string componentId, InspectionStatus status)
        {
            if (_componentNodes.TryGetValue(componentId, out CADComponentNode node))
            {
                node.SetStatus(status);
                return true;
            }
            return false;
        }

        private IEnumerator LoadAssemblyCoroutine(string modelId, Action<bool, string> onCompleted)
        {
            string trimmedBase = backendBaseUrl.TrimEnd('/');
            string url = $"{trimmedBase}/models/{modelId}/components";

            using UnityWebRequest req = UnityWebRequest.Get(url);
            yield return req.SendWebRequest();

            if (req.result != UnityWebRequest.Result.Success)
            {
                string err = $"Failed to fetch CAD manifest from {url}: {req.error}";
                Debug.LogError(err);
                onCompleted?.Invoke(false, err);
                yield break;
            }

            CADComponentsResponseDto manifest = JsonUtility.FromJson<CADComponentsResponseDto>(req.downloadHandler.text);
            if (manifest == null || manifest.components == null)
            {
                const string err = "Invalid CAD components JSON payload.";
                Debug.LogError(err);
                onCompleted?.Invoke(false, err);
                yield break;
            }

            if (_currentAssemblyRoot != null)
            {
                Destroy(_currentAssemblyRoot);
            }
            _componentNodes.Clear();

            _currentAssemblyRoot = new GameObject($"CAD_Assembly_{manifest.assembly_name}");
            if (assemblyParent != null)
            {
                _currentAssemblyRoot.transform.SetParent(assemblyParent, false);
            }

            float scaleToMeters = manifest.scale_to_meters > 0f ? manifest.scale_to_meters : 0.001f;

            foreach (CADComponentDto comp in manifest.components)
            {
                string meshUrl = $"{trimmedBase}{comp.mesh_obj_url}";
                using UnityWebRequest meshReq = UnityWebRequest.Get(meshUrl);
                yield return meshReq.SendWebRequest();

                if (meshReq.result != UnityWebRequest.Result.Success)
                {
                    Debug.LogWarning($"Failed to download mesh for {comp.component_id} ({meshUrl}): {meshReq.error}");
                    continue;
                }

                Mesh mesh = RuntimeObjMeshImporter.ParseObj(
                    meshReq.downloadHandler.text,
                    scaleToMeters,
                    comp.component_id
                );

                var partGo = new GameObject($"{comp.component_id}_{comp.name}");
                partGo.transform.SetParent(_currentAssemblyRoot.transform, false);

                if (comp.unity_transform != null)
                {
                    if (comp.unity_transform.position != null)
                        partGo.transform.localPosition = comp.unity_transform.position.ToUnityVector3();
                    if (comp.unity_transform.rotation_quaternion != null)
                        partGo.transform.localRotation = comp.unity_transform.rotation_quaternion.ToUnityQuaternion();
                }

                MeshFilter mf = partGo.AddComponent<MeshFilter>();
                mf.sharedMesh = mesh;

                MeshRenderer mr = partGo.AddComponent<MeshRenderer>();
                MeshCollider mc = partGo.AddComponent<MeshCollider>();
                mc.sharedMesh = mesh;

                Color baseColor = (comp.color_rgba != null && comp.color_rgba.Length >= 3)
                    ? new Color(comp.color_rgba[0], comp.color_rgba[1], comp.color_rgba[2], 1f)
                    : new Color(0.68f, 0.73f, 0.80f, 1f);

                Material previewMat = _materialLibrary.CreateCadPreviewMaterial(comp.component_id, baseColor);
                CADComponentNode node = partGo.AddComponent<CADComponentNode>();
                node.Initialize(comp, mr, previewMat, _materialLibrary);

                _componentNodes[comp.component_id] = node;
            }

            Debug.Log($"Loaded CAD assembly '{manifest.assembly_name}' with {_componentNodes.Count} components.");
            onCompleted?.Invoke(true, $"Loaded {_componentNodes.Count} CAD components.");
        }
    }
}
