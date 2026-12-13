// The atlas sampling prelude in GLSL ES 3.00: heapEffect.ts's
// `generateAtlasPrelude` and heapEffectIR.ts's cube projection, function
// for function. A heap fragment shader for WebGL2 gets this in place of
// the WGSL one; the rewritten shader calls the same names.

export const ATLAS_PRELUDE_GLSL = `
uniform sampler2DArray atlasLinear;
uniform sampler2DArray atlasSrgb;

float mirrorAtlasUv(float u) {
    float t = u - floor(u * 0.5) * 2.0;
    return 1.0 - abs(t - 1.0);
}

// One axis: atlas-pixel coord from logical uv per wrap mode.
float atlasAxisAt(float uv, float mip_origin, float mip_size, uint mode) {
    if (mode == 0u) { return mip_origin + clamp(uv, 0.0, 1.0) * mip_size; }
    if (mode == 2u) { return mip_origin + mirrorAtlasUv(uv) * mip_size; }
    float f = uv - floor(uv);
    float p = mip_origin + f * mip_size;
    float dL = p - mip_origin;
    float dR = (mip_origin + mip_size) - p;
    if (dL < 0.5) { p = p - 1.0; } else if (dR < 0.5) { p = p + 1.0; }
    return p;
}

const float ATLAS_MIP_GAP = 4.0;

vec2 atlasMipOriginPx(vec2 origin, vec2 size, uint k) {
    if (k == 0u) { return origin; }
    float x = origin.x + size.x + ATLAS_MIP_GAP;
    float y = origin.y;
    for (uint j = 1u; j < k; j++) {
        y = y + max(1.0, floor(size.y * exp2(-float(j)))) + ATLAS_MIP_GAP;
    }
    return vec2(x, y);
}

vec2 atlasMipSizePx(vec2 size, uint k) {
    return vec2(max(1.0, floor(size.x * exp2(-float(k)))), max(1.0, floor(size.y * exp2(-float(k)))));
}

vec4 atlasSampleAtMip(uint pageRef, uint format, vec2 origin_px, vec2 size_px, uint k, vec2 uv, uint addrU, uint addrV, uint filterNearest) {
    vec2 mip_o = atlasMipOriginPx(origin_px, size_px, k);
    vec2 mip_s = atlasMipSizePx(size_px, k);
    float px = atlasAxisAt(uv.x, mip_o.x, mip_s.x, addrU);
    float py = atlasAxisAt(uv.y, mip_o.y, mip_s.y, addrV);
    if (filterNearest == 1u) {
        px = floor(px) + 0.5;
        py = floor(py) + 0.5;
    }
    ivec3 dims = format == 1u ? textureSize(atlasSrgb, 0) : textureSize(atlasLinear, 0);
    if (pageRef >= uint(dims.z)) { return vec4(0.0); }
    vec3 at = vec3(vec2(px, py) / vec2(dims.xy), float(pageRef));
    if (format == 1u) { return textureLod(atlasSrgb, at, 0.0); }
    return textureLod(atlasLinear, at, 0.0);
}

vec4 atlasSampleLod(uint pageRef, uint formatBits, vec2 origin_px, vec2 size_px, vec2 uv, float lodIn) {
    uint format = formatBits & 0x1u;
    uint numMips = (formatBits >> 16u) & 0xFu;
    uint addrU = (formatBits >> 4u) & 0x3u;
    uint addrV = (formatBits >> 6u) & 0x3u;
    uint filterNearest = ((formatBits >> 8u) & 0x3u) == 0u ? 1u : 0u;
    float maxLod = float(max(numMips, 1u) - 1u);
    float lod = clamp(lodIn, 0.0, maxLod);
    uint lo = uint(floor(lod));
    uint hi = min(lo + 1u, max(numMips, 1u) - 1u);
    float t = lod - float(lo);
    vec4 a = atlasSampleAtMip(pageRef, format, origin_px, size_px, lo, uv, addrU, addrV, filterNearest);
    if (numMips <= 1u) { return a; }
    vec4 b = atlasSampleAtMip(pageRef, format, origin_px, size_px, hi, uv, addrU, addrV, filterNearest);
    return mix(a, b, t);
}

vec4 atlasSample(uint pageRef, uint formatBits, vec2 origin_px, vec2 size_px, vec2 uv) {
    // the level from the derivatives of the uv BEFORE it is wrapped
    float rho = max(length(dFdx(uv) * size_px), length(dFdy(uv) * size_px));
    return atlasSampleLod(pageRef, formatBits, origin_px, size_px, uv, log2(max(rho, 1e-6)));
}

vec4 atlasSampleBias(uint pageRef, uint formatBits, vec2 origin_px, vec2 size_px, vec2 uv, float bias) {
    float rho = max(length(dFdx(uv) * size_px), length(dFdy(uv) * size_px));
    return atlasSampleLod(pageRef, formatBits, origin_px, size_px, uv, log2(max(rho, 1e-6)) + bias);
}

vec4 atlasSampleLevel(uint pageRef, uint formatBits, vec2 origin_px, vec2 size_px, vec2 uv, float level) {
    return atlasSampleLod(pageRef, formatBits, origin_px, size_px, uv, level);
}

vec4 atlasSampleGrad(uint pageRef, uint formatBits, vec2 origin_px, vec2 size_px, vec2 uv, vec2 ddx, vec2 ddy) {
    float rho = max(length(ddx * size_px), length(ddy * size_px));
    return atlasSampleLod(pageRef, formatBits, origin_px, size_px, uv, log2(max(rho, 1e-6)));
}

vec4 atlasLoad(uint pageRef, uint formatBits, vec2 origin_px, vec2 size_px, ivec2 coords, int level) {
    uint numMips = (formatBits >> 16u) & 0xFu;
    uint k = uint(clamp(level, 0, int(max(numMips, 1u)) - 1));
    vec2 uv = (vec2(coords) + vec2(0.5)) / atlasMipSizePx(size_px, k);
    return atlasSampleAtMip(pageRef, formatBits & 0x1u, origin_px, size_px, k, uv, 0u, 0u, 1u);
}
`;

export const CUBE_PROJECT_PRELUDE_GLSL = `
vec2 cubeProjectZup(vec3 d) {
    float ax = abs(d.x); float ay = abs(d.y); float az = abs(d.z);
    float f; float s; float t; float m;
    if (az >= ax && az >= ay) { m = az; if (d.z > 0.0) { f = 4.0; s =  d.x; t =  d.y; } else { f = 5.0; s =  d.x; t = -d.y; } }
    else if (ax >= ay)        { m = ax; if (d.x > 0.0) { f = 0.0; s =  d.y; t =  d.z; } else { f = 1.0; s = -d.y; t =  d.z; } }
    else                      { m = ay; if (d.y > 0.0) { f = 2.0; s = -d.x; t =  d.z; } else { f = 3.0; s =  d.x; t =  d.z; } }
    float u = 0.5 * (s / m + 1.0);
    float v = 0.5 * (t / m + 1.0);
    float row = f >= 3.0 ? 1.0 : 0.0;
    float col = f - 3.0 * row;
    float px = col * 336.0 + 8.0 + u * 320.0;
    float py = row * 336.0 + 8.0 + v * 320.0;
    return vec2(px / 1008.0, py / 672.0);
}
`;
