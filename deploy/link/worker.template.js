// smartsinf.pages.dev: a fixed, short address that forwards every request to the Mac's current tunnel.
// update_link.sh writes the tunnel address into _worker.js and redeploys; nothing else is stored here.
const TARGET = "__TARGET__";

export default {
  async fetch(request) {
    const url = new URL(request.url);
    const init = {
      method: request.method,
      headers: request.headers,
      body: ["GET", "HEAD"].includes(request.method) ? undefined : request.body,
      redirect: "manual",
    };
    try {
      const resp = await fetch(TARGET + url.pathname + url.search, init);
      return new Response(resp.body, resp);
    } catch (e) {
      return new Response("Smart Classroom is offline right now (the computer that runs it is off or not connected). Try again in a minute.",
        { status: 503, headers: { "content-type": "text/plain; charset=utf-8" } });
    }
  },
};
