import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  async headers() {
    return ["uniguide-widget.js", "uniguide-markdown.js"].map((file) => ({
      source: "/" + file,
      headers: [{ key: "Access-Control-Allow-Origin", value: "*" }],
    }));
  },
  /* config options here */
  devIndicators: false,
  experimental: {
    agentFeedback: true,
  },
  cacheComponents: true,
  partialPrefetching: true,
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
};

export default nextConfig;
