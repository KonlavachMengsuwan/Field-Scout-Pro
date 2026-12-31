/* Build a private offline page in recent desktop Chrome or Edge. No uploads. */
async function buildFromKit(file, bundle, report, detector) {
  "use strict";
  const expectedSize = 178767626;
  const expectedHash = "159af61a0bee634f921e240e433ddbc4377453ba1aa45285fbfb06b8079728b0";
  const wrongKit = "Choose the original Field-Scout-Detail-Models-and-Tests.zip from the v1.0 Training folder. Repacked or edited archives cannot be used.";
  if (!file || file.size !== expectedSize) throw new Error(wrongKit);
  if (!globalThis.crypto?.subtle || !globalThis.DecompressionStream) {
    throw new Error("Open this page locally or over HTTPS in a current desktop version of Chrome or Edge.");
  }

  const progress = message => { if (typeof report === "function") report(message); };
  const decode = new TextDecoder("utf-8", {fatal:true});
  async function sha256(data) {
    const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", data));
    return Array.from(hash, byte => byte.toString(16).padStart(2, "0")).join("");
  }

  function source(name) {
    if (detector && ["detail.js", "settings.json", "styles.css", "ui.html", "ui.js"].includes(name)) {
      name = "v11/" + name;
    }
    if (typeof bundle?.[name] !== "string") {
      throw new Error("The page is missing " + name + ". Reopen the complete build page.");
    }
    return bundle[name].replace(/\r\n?/g, "\n");
  }
  let replacement;
  if (detector) {
    const required = JSON.parse(source("v11/detector.json"));
    if (detector.size !== required.size) {
      throw new Error("Choose B.onnx from the v1.1 Training/trained folder.");
    }
    progress("Checking the v1.1 tiny weed detector…");
    replacement = new Uint8Array(await detector.arrayBuffer());
    if (replacement.length !== required.size || await sha256(replacement) !== required.sha256) {
      throw new Error("The v1.1 detector failed its SHA-256 check. Use the original B.onnx.");
    }
  }
  progress("Checking the original v1.0 archive…");
  let bytes;
  try {
    bytes = new Uint8Array(await file.arrayBuffer());
  } catch {
    throw new Error("The browser could not read this file. Select a local copy of the complete kit.");
  }
  if (bytes.length !== expectedSize || await sha256(bytes) !== expectedHash) {
    throw new Error("The ZIP failed its SHA-256 check. " + wrongKit);
  }

  const assets = Object.entries(JSON.parse(source("assets.json")));
  const allowed = new Map(assets.map(([name, meta]) => [meta.path, name]));
  const invalid = "The kit contents did not match the v1.0 asset manifest. No page was built.";

  // The exact release uses a single ZIP32 disk, no comment and raw DEFLATE.
  // Read only directory metadata and the allowlisted local payloads.
  function locateEntries() {
    const view = new DataView(bytes.buffer);
    const u16 = at => view.getUint16(at, true);
    const u32 = at => view.getUint32(at, true);
    const end = bytes.length - 22;
    if (u32(end) !== 0x06054b50 || u16(end+20) !== 0) throw new Error(invalid);
    const directory = u32(end+16);
    const count = u16(end+10);
    const entries = new Map();
    let pos = directory;
    for (let i=0; i<count; i++) {
      if (u32(pos) !== 0x02014b50) throw new Error(invalid);
      const n = u16(pos+28);
      const path = decode.decode(bytes.subarray(pos+46, pos+46+n));
      if (allowed.has(path)) {
        const name = allowed.get(path);
        const local = u32(pos+42);
        if (entries.has(name) || u32(local) !== 0x04034b50 ||
            u16(pos+10) !== 8 || u16(local+8) !== 8 || u16(local+26) !== n ||
            decode.decode(bytes.subarray(local+30, local+30+n)) !== path) {
          throw new Error(invalid);
        }
        const start = local + 30 + n + u16(local+28);
        const stop = start + u32(pos+20);
        if (stop > directory) throw new Error(invalid);
        entries.set(name, {start, stop, size:u32(pos+24)});
      }
      pos += 46 + n + u16(pos+30) + u16(pos+32);
    }
    if (pos !== end || entries.size !== assets.length) throw new Error(invalid);
    return entries;
  }
  const entries = locateEntries();
  async function unpack(name, meta) {
    const {start, stop, size} = entries.get(name);
    if (size !== meta.size) throw new Error(invalid);
    const compressed = new Blob([bytes.subarray(start,stop)]);
    let data;
    try {
      const stream = compressed.stream().pipeThrough(new DecompressionStream("deflate-raw"));
      data = new Uint8Array(await new Response(stream).arrayBuffer());
    } catch {
      throw new Error("Could not unpack " + name + ". Try the latest Chrome or Edge with more free memory.");
    }
    if (data.length !== size || await sha256(data) !== meta.sha256) {
      throw new Error(name + " failed its integrity check. No page was built.");
    }
    return data;
  }

  function base64(data) {
    if (data.toBase64) return data.toBase64();
    const chunks = [];
    // Only the last chunk may include base64 padding.
    for (let i=0; i<data.length; i+=24576) {
      chunks.push(btoa(String.fromCharCode(...data.subarray(i,i+24576))));
    }
    return chunks.join("");
  }
  function escapeText(text) {
    return text.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;").replaceAll("'", "&#x27;");
  }
  const endScript = "<" + "/script>\n";
  function script(text) {
    if (/<\/script/i.test(text)) throw new Error("An application source contains an invalid script tag.");
    return "<script>\n" + text + "\n" + endScript;
  }
  function compact(name) {
    const text = source(name);
    JSON.parse(text);
    // Keep the release's numeric literals (including trailing .0) for parity with build.py.
    return text.replace(/"(?:\\.|[^"\\])*"|\s+/g, token => token[0] === '"' ? token : "")
      .replaceAll("<","\\u003c");
  }

  const parts = [];
  const notices = [];
  let ort;
  for (const [name, meta] of assets) {
    progress("Verifying " + name + "…");
    let data = await unpack(name, meta);
    if (replacement && name === "tiny.onnx") {
      data = replacement;
      replacement = null;
    }
    if (name.endsWith(".onnx") || name === "ort-wasm-simd.wasm") {
      const stem = name === "field.onnx" ? "plant" : name === "identity.onnx" ? "species" : name.slice(0,-5);
      const id = name.endsWith(".onnx") ? stem + "-model" : "ort-wasm";
      parts.push(new Blob([
        '<script type="application/octet-stream" id="' + id + '">',
        base64(data), endScript
      ]));
    } else if (name === "ort.wasm.min.js") {
      ort = decode.decode(data).split("//# sourceMappingURL=")[0];
    } else if (name.endsWith(".txt")) {
      notices.push("<h3>" + escapeText(name) + "</h3><pre>" + escapeText(decode.decode(data)) + "</pre>");
    } else {
      throw new Error(invalid);
    }
  }
  bytes = null;
  if (!ort || parts.length !== 12 || notices.length !== 3) throw new Error(invalid);
  progress("Assembling the offline HTML file…");
  parts.push(script(ort), script("const FieldScout = {settings:" + compact("settings.json") +
    ",labels:" + compact("labels.json") + "};"));
  for (const name of ["mix.js", "overlap.js", "rows.js", "detail.js", "core.js", "browser.js"]) {
    parts.push(script(source(name)));
  }

  const template = source("ui.html")
    .replace("<!--STYLES-->", () => source("styles.css"))
    .replace("<!--LICENSES-->", () => notices.join("\n"))
    .replace("<!--INTERFACE-->", () => script(source("ui.js")));
  const sections = template.split("<!--RUNTIME-->");
  if (sections.length !== 2) throw new Error("The browser page template is incomplete.");
  return new Blob([sections[0], ...parts, sections[1]], {type:"text/html"});
}
