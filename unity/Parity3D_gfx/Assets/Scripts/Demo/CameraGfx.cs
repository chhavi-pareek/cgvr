// One panel's planar mirror and its share of the sun-shaft pass. The mirror is an ordinary camera
// at the panel's position reflected in the floor, with its pitch negated: its picture is the
// reflection upside down, which the floor shader flips back, so no culling has to be inverted.
using UnityEngine;

namespace Parity
{
    [RequireComponent(typeof(Camera))]
    public sealed class CameraGfx : MonoBehaviour
    {
        /// <summary>Paving, kerbs and markings: flush with the floor, so the mirror need not draw them.</summary>
        public const int FlatLayer = 10;

        Camera cam, mirror;
        RenderTexture rt;

        void Awake() { cam = GetComponent<Camera>(); }

        /// <summary>The plaza's blurred reflection is refreshed one panel a frame, turn about: a frame's
        /// lag does not show there, and each mirror redraws the set and the crowd.</summary>
        bool Due => rt == null || Gfx.MirrorDivide < 4 || (Time.frameCount & 1) == (cam.rect.x > 0f ? 1 : 0);

        /// <summary>The mirror to draw the crowd into this frame, or null when it is not to be drawn.</summary>
        public Camera Mirror
        {
            get
            {
                if (!Gfx.Mirrors || !Gfx.On(Fx.Reflections) || cam.targetTexture != null || !Due) return null;
                if (mirror == null)
                {
                    var go = new GameObject(name + " floor mirror");
                    mirror = go.AddComponent<Camera>();
                    go.AddComponent<Unshadowed>();
                    mirror.depth = cam.depth - 5;
                    mirror.clearFlags = CameraClearFlags.Skybox;
                    mirror.allowHDR = true;
                    mirror.allowMSAA = false;
                    mirror.cullingMask = ~(1 << FlatLayer);
                }
                int w = Mathf.Max(cam.pixelWidth / Gfx.MirrorDivide, 16), h = Mathf.Max(cam.pixelHeight / Gfx.MirrorDivide, 16);
                if (rt == null || rt.width != w || rt.height != h)
                {
                    if (rt != null) rt.Release();
                    // mips blur the picture for a rough floor
                    rt = new RenderTexture(w, h, 24, RenderTextureFormat.DefaultHDR)
                        { useMipMap = true, autoGenerateMips = true, filterMode = FilterMode.Trilinear, name = "Floor mirror" };
                    mirror.targetTexture = rt;
                }
                return mirror;
            }
        }

        // after Director.Update has placed the panel camera
        void LateUpdate()
        {
            var m = Mirror;
            if (mirror != null) mirror.enabled = m != null && cam.enabled;
            if (m == null) return;
            Vector3 p = cam.transform.position, f = cam.transform.forward;
            m.transform.SetPositionAndRotation(new Vector3(p.x, -p.y, p.z), Quaternion.LookRotation(new Vector3(f.x, -f.y, f.z), Vector3.up));
            m.fieldOfView = cam.fieldOfView;
            m.aspect = cam.aspect;
            m.nearClipPlane = cam.nearClipPlane;
            m.farClipPlane = 300f;
            // cut away everything below the floor, which stands between the mirror and the scene
            m.ResetProjectionMatrix();
            var v = m.worldToCameraMatrix;
            Vector3 n = v.MultiplyVector(Vector3.up).normalized, o = v.MultiplyPoint(new Vector3(0f, 0.01f, 0f));
            m.projectionMatrix = m.CalculateObliqueMatrix(new Vector4(n.x, n.y, n.z, -Vector3.Dot(o, n)));
        }

        void OnPreCull()
        {
            if (cam.targetTexture == null && GetComponent<PostFx>() != null && cam.depth < 1f) Gfx.ShaftView(cam);
            else Gfx.ShaftIdle();
        }

        void OnPreRender()
        {
            bool live = rt != null && Gfx.Mirrors && Gfx.On(Fx.Reflections) && cam.targetTexture == null;
            Shader.SetGlobalFloat("_MirrorOn", live ? 1f : 0f);
            if (live) Shader.SetGlobalTexture("_MirrorTex", rt);
        }

        void OnPostRender() { Shader.SetGlobalFloat("_MirrorOn", 0f); }

        void OnDestroy()
        {
            if (mirror != null) Destroy(mirror.gameObject);
            if (rt != null) rt.Release();
        }
    }

    /// <summary>A camera that renders without shadow maps: a blurred floor reflection does not
    /// show them, and they would cost as much again as the panel's own.</summary>
    public sealed class Unshadowed : MonoBehaviour
    {
        float keep;
        void OnPreCull() { keep = QualitySettings.shadowDistance; QualitySettings.shadowDistance = 0f; }
        void OnPostRender() { QualitySettings.shadowDistance = keep; }
    }
}
