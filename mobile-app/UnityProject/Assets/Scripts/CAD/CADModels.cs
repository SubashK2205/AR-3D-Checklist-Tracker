using System;
using System.Collections.Generic;
using UnityEngine;

namespace IndustrialAR.CAD
{
    /// <summary>
    /// Core inspection statuses defined in Section 1.1 of the Technical Specification.
    /// Shared across Android (ARCore) and iOS (ARKit).
    /// </summary>
    public enum InspectionStatus
    {
        CAD_PREVIEW,
        PRESENT,
        MISSING,
        MISPLACED,
        MISALIGNED,
        EXTRA,
        OCCLUDED,
        UNCERTAIN,
        NOT_VERIFIABLE
    }

    [Serializable]
    public class Vector3Dto
    {
        public float x;
        public float y;
        public float z;

        public Vector3 ToUnityVector3() => new Vector3(x, y, z);
    }

    [Serializable]
    public class QuaternionDto
    {
        public float x;
        public float y;
        public float z;
        public float w = 1f;

        public Quaternion ToUnityQuaternion() => new Quaternion(x, y, z, w);
    }

    [Serializable]
    public class UnityTransformDto
    {
        public string coordinate_frame;
        public string units;
        public Vector3Dto position;
        public QuaternionDto rotation_quaternion;
    }

    [Serializable]
    public class BoundingBoxDto
    {
        public Vector3Dto min_pt;
        public Vector3Dto max_pt;
        public Vector3Dto center;
        public Vector3Dto extents;
        public float diagonal;
    }

    [Serializable]
    public class CADComponentDto
    {
        public string component_id;
        public int component_index;
        public string name;
        public string category;
        public string parent_assembly_id;
        public UnityTransformDto unity_transform;
        public BoundingBoxDto bounding_box_local;
        public BoundingBoxDto bounding_box_world;
        public float[] color_rgba;
        public string mesh_glb_url;
        public string mesh_stl_url;
        public string mesh_obj_url;
        public float position_tolerance_mm;
        public float orientation_tolerance_deg;
    }

    [Serializable]
    public class CADComponentsResponseDto
    {
        public string model_id;
        public string assembly_name;
        public string status;
        public string units;
        public float scale_to_meters;
        public int component_count;
        public string combined_glb_url;
        public List<CADComponentDto> components;
    }
}
