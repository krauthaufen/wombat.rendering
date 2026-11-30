import { describe, it, expect } from "vitest";
import type { Expr, Type } from "@aardworx/wombat.shader/ir";
import { ruleFromIR, uniformRef } from "../packages/rendering/src/runtime/derivedUniforms/rule.js";
import { DerivedUniformRegistry } from "../packages/rendering/src/runtime/derivedUniforms/registry.js";
import { buildUberKernel } from "../packages/rendering/src/runtime/derivedUniforms/codegen.js";

const Tf32: Type = { kind: "Float", width: 32 };
const Tmat4: Type = { kind: "Matrix", element: Tf32, rows: 4, cols: 4 };
const Tmat3: Type = { kind: "Matrix", element: Tf32, rows: 3, cols: 3 };
const mul4 = (l: Expr, r: Expr): Expr => ({ kind: "MulMatMat", lhs: l, rhs: r, type: Tmat4 });
const inv4 = (v: Expr): Expr => ({ kind: "Inverse", value: v, type: Tmat4 });
const u = (n: string) => uniformRef(n, Tmat4);

describe("derived-uniforms: codegen", () => {
  it("emits a collapse arm for a single-constituent rule", () => {
    const reg = new DerivedUniformRegistry();
    const id = reg.register(ruleFromIR(u("Model"))); // identity transform → collapse
    const { wgsl, strideU32 } = buildUberKernel(reg, 5);
    expect(strideU32).toBe(5);
    expect(wgsl).toContain(`fn arm_${id}(in0: u32, out_byte: u32)`);
    expect(wgsl).toContain(`case ${id}u: { arm_${id}(RecordData[base + 2u], out_byte); }`);
    expect(wgsl).toContain("const RECORD_STRIDE: u32 = 5u;");
    // The built-in transform-propagation CHAIN arm is always present and needs
    // df32, so the df32 lib + chain arm + chain case ship in every kernel now.
    expect(wgsl).toContain("fn df_mul(");
    expect(wgsl).toContain("fn arm_chain(base: u32, out_slot: u32)");
    expect(wgsl).toContain("case 2147483647u: { arm_chain(base, out_byte); }");
  });

  it("emits a 2-matmul chain arm with the df32 lib", () => {
    const reg = new DerivedUniformRegistry();
    const id = reg.register(ruleFromIR(mul4(u("View"), u("Model"))));
    const { wgsl } = buildUberKernel(reg, 5);
    expect(wgsl).toContain(`fn arm_${id}(in0: u32, in1: u32, out_byte: u32)`);
    expect(wgsl).toContain(`case ${id}u: { arm_${id}(RecordData[base + 2u], RecordData[base + 3u], out_byte); }`);
    expect(wgsl).toContain("fn df_mul(");
    expect(wgsl).toContain("fn df_add(");
  });

  it("emits a 3-matmul chain arm", () => {
    const reg = new DerivedUniformRegistry();
    const id = reg.register(ruleFromIR(mul4(mul4(u("Proj"), u("View")), u("Model"))));
    const { wgsl } = buildUberKernel(reg, 5);
    expect(wgsl).toContain(`fn arm_${id}(in0: u32, in1: u32, in2: u32, out_byte: u32)`);
  });

  it("treats Inverse(constituent) as just another mat4 leaf", () => {
    const reg = new DerivedUniformRegistry();
    const id = reg.register(ruleFromIR(mul4(inv4(u("Model")), inv4(u("View")))));
    const { wgsl } = buildUberKernel(reg, 5);
    expect(wgsl).toContain(`fn arm_${id}(in0: u32, in1: u32, out_byte: u32)`);
  });

  it("emits the normal-matrix arm for a mat4→mat3 rule", () => {
    const reg = new DerivedUniformRegistry();
    const ir: Expr = { kind: "Transpose", value: inv4(u("Model")), type: Tmat4 };
    // declared output mat3 (codegen takes upper-3×3 of the transposed input)
    const id = reg.register({ outputType: Tmat3, ir: { ...ir, type: Tmat3 } as Expr, hash: "nm-test" });
    const { wgsl } = buildUberKernel(reg, 5);
    expect(wgsl).toContain(`fn arm_${id}(in0: u32, out_byte: u32)`);
    expect(wgsl).toContain("write_mat3_entry");
  });

  it("emits a generic arm (loaders/storers + an expr-printed rule fn) for a non-recipe shape", () => {
    const reg = new DerivedUniformRegistry();
    const Tvec4: Type = { kind: "Vector", element: Tf32, dim: 4 };
    // vec4 * f32 — not a recognised df32 shape ⇒ generic path
    const ir: Expr = { kind: "Mul", lhs: uniformRef("Color", Tvec4), rhs: uniformRef("Alpha", Tf32), type: Tvec4 };
    const id = reg.register(ruleFromIR(ir));
    const { wgsl } = buildUberKernel(reg, 5);
    expect(wgsl).toContain("fn load_vec4_f32(");
    expect(wgsl).toContain("fn load_f32(");
    expect(wgsl).toContain("fn store_vec4_f32(");
    expect(wgsl).toContain(`fn rule_${id}(in0: vec4<f32>, in1: f32) -> vec4<f32>`);
    expect(wgsl).toContain(`return (in0 * in1);`);
    expect(wgsl).toContain(`fn arm_${id}(in0: u32, in1: u32, out_byte: u32)`);
    expect(wgsl).toContain(`store_vec4_f32(out_byte, rule_${id}(a0, a1))`);
  });

  it("a generic mat4 rule loads/stores mat4x4<f32>, Inverse(constituent) is a bare param, a leaf product goes through df32", () => {
    const reg = new DerivedUniformRegistry();
    // (View · Model) + Model⁻¹ — a chain plus an extra term ⇒ not a pure matmul chain ⇒ generic.
    const ir: Expr = { kind: "Add", lhs: mul4(u("View"), u("Model")), rhs: inv4(u("Model")), type: Tmat4 };
    const id = reg.register(ruleFromIR(ir));
    const { wgsl } = buildUberKernel(reg, 5);
    expect(wgsl).toContain("fn load_mat4x4_f32(");
    expect(wgsl).toContain("fn store_mat4x4_f32(");
    // inputs: in0 = View (forward), in1 = Model (forward), in2 = Model (inverse) — first-appearance order.
    // The product View · Model cancels planet-scale translations: it is taken in df32 by the arm
    // (`dfchain_2`) and reaches the f32 body collapsed, as `ch0`; only Model⁻¹ is loaded as f32.
    expect(wgsl).toContain(`fn rule_${id}(in2: mat4x4<f32>, ch0: mat4x4<f32>) -> mat4x4<f32>`);
    expect(wgsl).toContain(`return (ch0 + in2);`);
    expect(wgsl).toContain("fn dfchain_2(in0: u32, in1: u32) -> mat4x4<f32>");
    expect(wgsl).toContain(`fn arm_${id}(in0: u32, in1: u32, in2: u32, out_byte: u32)`);
    expect(wgsl).toContain("let c0 = dfchain_2(in0, in1);");
    expect(wgsl).toContain(`store_mat4x4_f32(out_byte, rule_${id}(a2, c0))`);
    // no rule calls the library: it is not in the kernel
    expect(wgsl).not.toContain("fn wr_face(");
  });

  it("a product of three leaves is one df32 product, and a product with a non-leaf stays f32", () => {
    const reg = new DerivedUniformRegistry();
    const three = mul4(mul4(u("Proj"), u("View")), u("Model"));
    const sum: Expr = { kind: "Add", lhs: three, rhs: u("Proj"), type: Tmat4 };
    const ir: Expr = mul4(sum, u("View"));   // (P·V·M + P) · V
    const id = reg.register(ruleFromIR(ir));
    const { wgsl } = buildUberKernel(reg, 6);
    expect(wgsl).toContain("fn dfchain_3(in0: u32, in1: u32, in2: u32) -> mat4x4<f32>");
    expect(wgsl).not.toContain("fn dfchain_2(");
    expect(wgsl).toContain(`fn rule_${id}(in0: mat4x4<f32>, in1: mat4x4<f32>, ch1: mat4x4<f32>) -> mat4x4<f32>`);
    expect(wgsl).toContain("return ((ch1 + in0) * in1);");
    expect(wgsl).toContain("let c1 = dfchain_3(in0, in1, in2);");
  });

  it("throws on a matrix inverse in the rule body (no WGSL inverse)", () => {
    const reg = new DerivedUniformRegistry();
    // Inverse of a *product* — not a constituent leaf, so it can't be served by reading a stored half.
    const ir: Expr = inv4(mul4(u("View"), u("Model")));
    reg.register(ruleFromIR(ir));
    expect(() => buildUberKernel(reg, 5)).toThrow(/inverse/i);
  });
});
