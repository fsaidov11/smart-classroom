// Public entrance to Smart Classroom: every request goes through a Cloudflare Tunnel (Workers VPC) to the app
// on the DII computer. The tunnel is permanent, unlike a free quick tunnel that Cloudflare can drop at any time.
export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    const target = new URL(url.pathname + url.search, "http://127.0.0.1:8000");
    const headers = new Headers(request.headers);
    headers.set("X-Forwarded-Host", url.host);
    headers.set("X-Forwarded-Proto", "https");
    const init = { method: request.method, headers, redirect: "manual" };
    if (!["GET", "HEAD"].includes(request.method)) init.body = request.body;
    try {
      return await env.APP.fetch(new Request(target, init));
    } catch (e) {
      return new Response("Smart Classroom is offline: the DII computer is off or not connected. Try again in a minute.",
        { status: 503, headers: { "content-type": "text/plain; charset=utf-8", "retry-after": "60" } });
    }
  },
};
