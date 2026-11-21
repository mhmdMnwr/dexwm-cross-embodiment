import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  cacheComponents: true,
  partialPrefetching: true,
  // Strict Mode mounts every component twice in development; for the 3D canvas that means two WebGL
  // contexts (and two full sets of GPU buffers) on every reload, which can exhaust a laptop GPU.
  reactStrictMode: false,
};

export default nextConfig;
