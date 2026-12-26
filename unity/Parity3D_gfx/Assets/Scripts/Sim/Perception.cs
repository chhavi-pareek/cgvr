// What a viewer can resolve: alloc/perception.py. Reddy's highest visible spatial frequency
// (IEEE CG&A 2001) at an agent's retinal velocity and eccentricity, over what the display can
// show (half its pixels per degree), squared: the share of the agent's drawn pixels the viewer
// resolves. The gaze is held still on the screen -- its centre by default, as in the fixed
// foveated rendering of VR headsets -- so an agent's retinal velocity is the angular speed of its
// image. Angles are the eye's: a screen point at NDC (x, y) is seen along (x / ex, y / ey, 1).
using UnityEngine;

namespace Parity
{
    public static class Perception
    {
        public static float G(float v) => v <= 0.825f ? 60f : v <= 118.3f ? 57.69f - 27.78f * Mathf.Log10(v) : 0.1f;

        public static float M(float e)
        {
            if (e <= 5.79f) return 1f;
            float s = 0.3f * e + 1f;
            return 7.49f / (s * s);
        }

        public static float PxPerDegree(float heightPx, float ey) => 0.5f * heightPx * ey * Mathf.Deg2Rad;

        public static float Weight(float eccDeg, float velDegS, float pxPerDeg)
        {
            float r = Mathf.Min(1f, G(velDegS) * M(eccDeg) / (0.5f * pxPerDeg));
            return r * r;
        }

        public static Vector3 Ray(float x, float y, float ex, float ey) => new Vector3(x / ex, y / ey, 1f).normalized;

        public static float AngleDeg(Vector3 a, Vector3 b) => Mathf.Atan2(Vector3.Cross(a, b).magnitude, Vector3.Dot(a, b)) * Mathf.Rad2Deg;

        /// <summary>The eye's (ex, ey) for a camera with projection scales (projX, projY): the
        /// camera's own when vfovDeg is 0 (a headset), else a view of the screen spanning vfovDeg.</summary>
        public static Vector2 EyeProjection(float projX, float projY, float vfovDeg)
        {
            if (vfovDeg <= 0f) return new Vector2(projX, projY);
            float ey = 1f / Mathf.Tan(0.5f * vfovDeg * Mathf.Deg2Rad);
            return new Vector2(ey * projX / projY, ey);
        }

        /// <summary>The weight of a still image at every pixel (row 0 at the bottom, as GetPixels32
        /// returns them): the foveated image judge's.</summary>
        public static float[] PixelWeights(int width, int height, Vector2 eye, Vector2 gaze)
        {
            var w = new float[width * height];
            var g = Ray(gaze.x, gaze.y, eye.x, eye.y);
            float ppd = PxPerDegree(height, eye.y);
            for (int y = 0; y < height; y++)
                for (int x = 0; x < width; x++)
                {
                    var r = Ray((x + 0.5f) / width * 2f - 1f, (y + 0.5f) / height * 2f - 1f, eye.x, eye.y);
                    w[y * width + x] = Weight(AngleDeg(r, g), 0f, ppd);
                }
            return w;
        }
    }

    /// <summary>One viewer's eye: where it looks, how it sees the screen, and where each agent's
    /// image was last frame (for its retinal velocity).</summary>
    public sealed class Eye
    {
        public Vector2 Gaze;
        /// <summary>Vertical angle the screen spans at the eye; 0 is the camera's own field of view.
        /// A 24-inch 16:9 monitor at 60 cm spans 28 degrees.</summary>
        public float VfovDeg;
        public float HeightPx = 1080f;
        /// <summary>Height above the ground of the point taken as an agent's image (mid-figure).</summary>
        public float Centre = 0.9f;
        /// <summary>Hysteresis (alloc/perception.py hold): an agent's weight moves only when the
        /// eye model's leaves [held / Band, held * Band]; 1 follows it every frame. Followed every
        /// frame under an orbiting camera, the steep peripheral falloff re-ranked agents faster than
        /// projected area does, and view-tier switches rose (STATE, round 1 of this bench).</summary>
        public float Band = 2f;
        Vector3[] prev;
        bool[] had;
        float[] held;

        /// <summary>Scale each agent's view salience by the share of its detail this eye resolves,
        /// the agent seen through view-projection vp; dt is the time since the last call.</summary>
        public void Scale(float[] sal, Vector2[] pos, int n, Matrix4x4 vp, float projX, float projY, float dt)
        {
            if (prev == null || prev.Length < n) { prev = new Vector3[n]; had = new bool[n]; held = new float[n]; }
            var eye = Perception.EyeProjection(projX, projY, VfovDeg);
            var g = Perception.Ray(Gaze.x, Gaze.y, eye.x, eye.y);
            float ppd = Perception.PxPerDegree(HeightPx, eye.y);
            float cx = vp.m01 * Centre, cy = vp.m11 * Centre, cw = vp.m31 * Centre;
            for (int i = 0; i < n; i++)
            {
                float px = pos[i].x, pz = pos[i].y;
                float w = vp.m30 * px + vp.m32 * pz + vp.m33 + cw;
                if (w <= 0.1f) { had[i] = false; continue; }
                float x = (vp.m00 * px + vp.m02 * pz + vp.m03 + cx) / w, y = (vp.m10 * px + vp.m12 * pz + vp.m13 + cy) / w;
                var r = Perception.Ray(x, y, eye.x, eye.y);
                bool fresh = !had[i];
                float vel = fresh ? 0f : Perception.AngleDeg(r, prev[i]) / dt;
                prev[i] = r; had[i] = true;
                float rho = Perception.Weight(Perception.AngleDeg(r, g), vel, ppd);
                if (fresh || rho > held[i] * Band || rho < held[i] / Band) held[i] = rho;
                if (sal[i] > 0f) sal[i] *= held[i];
            }
        }
    }
}
