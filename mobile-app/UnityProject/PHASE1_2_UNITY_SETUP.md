# Unity Phase 1 & Phase 2 Setup Guide (Android ARCore & iOS ARKit)

The C# runtime CAD assembly loader and AR status overlay scripts are pre-built in:
- `Assets/Scripts/CAD/CADModels.cs`
- `Assets/Scripts/CAD/RuntimeObjMeshImporter.cs`
- `Assets/Scripts/CAD/InspectionMaterialLibrary.cs`
- `Assets/Scripts/CAD/CADAssemblyLoader.cs`

## 1. Install Unity & Mobile Modules (Phase 1)

1. Download and install **Unity Hub** (`https://unity.com/download`).
2. Install **Unity 6 LTS** (or **Unity 2022.3 LTS**) with the following modules checked:
   - **Android Build Support** (OpenJDK + Android SDK & NDK Tools)
   - **iOS Build Support** (Xcode on macOS is required later for final iOS signing/deployment)
3. Open `mobile-app/UnityProject` in Unity Hub (or create a **3D (URP)** project at `mobile-app/UnityProject`, preserving `Assets/Scripts/CAD`).

## 2. Install Unity Packages (`Window -> Package Manager`)

Install from the **Unity Registry**:
1. `AR Foundation` (`com.unity.xr.arfoundation`)
2. `Google ARCore XR Plugin` (`com.unity.xr.arcore`)
3. `Apple ARKit XR Plugin` (`com.unity.xr.arkit`)
4. `XR Plugin Management` (`com.unity.xr.management`)
5. `Input System` (`com.unity.inputsystem`)
6. `TextMeshPro`

In **Edit -> Project Settings -> XR Plug-in Management**:
- Under the **Android** tab, check **Google ARCore**.
- Under the **iOS** tab, check **Apple ARKit**.

## 3. View Uploaded CAD Assemblies in Unity (Phase 2)

1. Start the Python FastAPI backend on your development PC:
   ```powershell
   uv run uvicorn backend.main:app --host 0.0.0.0 --port 8000
   ```
2. Process `Gearbox_001.step` (either click **Load Sample Gearbox_001.step** at `http://127.0.0.1:8000` or POST `/models/sample`) and copy the generated `model_id` (e.g., `CAD_...`).
3. In your Unity Scene:
   - Create an empty `GameObject` named `CADInspectionManager`.
   - Attach `CADAssemblyLoader`.
   - Set `Backend Base Url` to `http://127.0.0.1:8000` (in Editor) or `http://<YOUR_PC_LAN_IP>:8000` (on Android/iOS device over Wi-Fi).
   - Paste your `Target Model Id` and check `Auto Load On Start`.
4. Press **Play**: Unity downloads `/models/{id}/components` and every `.obj` component mesh, converts right-handed CAD coordinates (`mm`) into left-handed Unity coordinates (`meters`), and instantiates each component with its stable `ComponentId`.
5. Call `loader.ApplyComponentStatus("COMP_04_BEARING_A", InspectionStatus.MISSING)` to switch any component into its pulsing 3D **Red Ghost** AR overlay.
