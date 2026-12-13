// Shader modules of the WebGL2 device.
//
// A module's code is GLSL ES 3.00 for ONE stage. What WGSL says with
// `@group(g) @binding(b)` GLSL ES 3.00 cannot say, so the code carries it
// in comment lines the device reads:
//
//   //#wgl stage vertex|fragment
//   //#wgl ubo <group> <binding> <BlockName>
//   //#wgl tex <group> <binding> <samplerUniform> [<samplerGroup> <samplerBinding>]
//   //#wgl storage <group> <binding> <usampler2DUniform>
//
// `tex`: the GLSL sampler uniform reads the texture bound at (group,
// binding), filtered by the sampler bound at (samplerGroup,
// samplerBinding); without one the texture is read unfiltered
// (texelFetch). `storage`: the uniform reads a storage buffer, which on
// this device is an unsigned-integer texture (see device.ts).

export type GLStage = "vertex" | "fragment";

export interface UboPragma { readonly group: number; readonly binding: number; readonly name: string }
export interface TexPragma {
  readonly group: number; readonly binding: number; readonly name: string;
  readonly samplerGroup: number | undefined; readonly samplerBinding: number | undefined;
}
export interface StoragePragma { readonly group: number; readonly binding: number; readonly name: string }

export interface ShaderPragmas {
  readonly stage: GLStage | undefined;
  readonly ubos: readonly UboPragma[];
  readonly textures: readonly TexPragma[];
  readonly storages: readonly StoragePragma[];
}

export function parsePragmas(code: string): ShaderPragmas {
  let stage: GLStage | undefined;
  const ubos: UboPragma[] = [];
  const textures: TexPragma[] = [];
  const storages: StoragePragma[] = [];
  const re = /^[ \t]*\/\/#wgl[ \t]+(.*)$/gm;
  for (let m = re.exec(code); m !== null; m = re.exec(code)) {
    const p = m[1]!.trim().split(/\s+/);
    switch (p[0]) {
      case "stage":
        if (p[1] !== "vertex" && p[1] !== "fragment") throw new Error(`webgl2: bad pragma "${m[0]}"`);
        stage = p[1];
        break;
      case "ubo":
        ubos.push({ group: Number(p[1]), binding: Number(p[2]), name: p[3]! });
        break;
      case "tex":
        textures.push({
          group: Number(p[1]), binding: Number(p[2]), name: p[3]!,
          samplerGroup: p[4] !== undefined ? Number(p[4]) : undefined,
          samplerBinding: p[5] !== undefined ? Number(p[5]) : undefined,
        });
        break;
      case "storage":
        storages.push({ group: Number(p[1]), binding: Number(p[2]), name: p[3]! });
        break;
      default:
        throw new Error(`webgl2: unknown pragma "${m[0]}"`);
    }
  }
  return { stage, ubos, textures, storages };
}

/** The pragma lines for a stage, to append to its GLSL. */
export function pragmaLines(p: {
  stage: GLStage;
  ubos?: readonly UboPragma[];
  textures?: readonly TexPragma[];
  storages?: readonly StoragePragma[];
}): string {
  const lines = [`//#wgl stage ${p.stage}`];
  for (const u of p.ubos ?? []) lines.push(`//#wgl ubo ${u.group} ${u.binding} ${u.name}`);
  for (const t of p.textures ?? []) {
    lines.push(t.samplerGroup !== undefined && t.samplerBinding !== undefined
      ? `//#wgl tex ${t.group} ${t.binding} ${t.name} ${t.samplerGroup} ${t.samplerBinding}`
      : `//#wgl tex ${t.group} ${t.binding} ${t.name}`);
  }
  for (const s of p.storages ?? []) lines.push(`//#wgl storage ${s.group} ${s.binding} ${s.name}`);
  return "\n" + lines.join("\n") + "\n";
}

// The device draws in WebGPU's conventions: clip-space depth 0..1, and
// row 0 of a render target is the TOP row of the image (so a texture
// rendered to and a texture uploaded read the same, and gl_FragCoord
// counts from the top as WebGPU's does). GL has depth -1..1 and row 0 at
// the bottom, so every vertex shader ends by turning one into the other.
// The winding that flips with y is undone in the pipeline (frontFace).
const MAIN_RE = /\bvoid\s+main\s*\(\s*(?:void)?\s*\)/;

export function patchVertexShader(code: string): string {
  if (!MAIN_RE.test(code)) throw new Error("webgl2: vertex shader has no `void main()`");
  // A shader may define `void _wgl_epilogue()`: it runs after its main, on the position main wrote.
  const epilogue = /\bvoid\s+_wgl_epilogue\s*\(/.test(code) ? "\n    _wgl_epilogue();" : "";
  return code.replace(MAIN_RE, "void _wgl_main()") + `
void main() {
    gl_PointSize = 1.0;
    _wgl_main();${epilogue}
    gl_Position.y = -gl_Position.y;
    gl_Position.z = 2.0 * gl_Position.z - gl_Position.w;
}
`;
}
