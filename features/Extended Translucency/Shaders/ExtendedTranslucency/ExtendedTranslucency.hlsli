#ifndef __EXTENDED_TRANSLUCENCY_DEPENDENCY_HLSL__
#define __EXTENDED_TRANSLUCENCY_DEPENDENCY_HLSL__

namespace ExtendedTranslucency
{
	namespace MaterialModel
	{
		static const uint Default = 0;  // Unused: the CPU always resolves an explicit model per draw
		// Legacy modes (kept unchanged for compatibility and A/B comparison)
		static const uint RimLight = 1;
		static const uint IsotropicFabric = 2;
		static const uint AnisotropicFabric = 3;
		// Refined physical modes
		static const uint AnisotropicFabricRefined = 4;
		static const uint AnisotropicFabricUVStretch = 5;
		static const uint AnisotropicFabricDynamicStretch = 6;
		static const uint IsotropicFiberWeb = 7;
		static const uint IsotropicFiberWebUVStretch = 8;
		static const uint BeerLambertSlab = 9;
		static const uint DielectricGlass = 10;
		static const uint IsotropicFiberWebDynamicStretch = 11;
		static const uint AnisotropicFabricUVOnly = 12;
		static const uint IsotropicFiberWebUVOnly = 13;
		static const uint Disabled = 14;  // Any value >= 14
	}

	static const uint FlagActive = 1u << 0;
	static const uint FlagUseNormalMap = 1u << 1;
	static const uint FlagHasVertexStretch = 1u << 2;
	static const uint FlagUseStaticStretch = 1u << 3;
	static const uint FlagUseDynamicStretch = 1u << 4;
	static const uint FlagHighlight = 1u << 5;
	static const uint ModelShift = 8u;
	static const uint ModelMask = 0x1Fu;

#if defined(DCLF_BINDLESS)
	// Mirrors DCLF::Integrations::ExtendedTranslucency::TranslucencyRow (64 bytes, t29).
	struct DCLFTranslucencyRow
	{
		uint Flags;
		float Reduction;
		float AlphaIncrease;
		float Softness;

		float Strength;
		float ThreadThickness;
		float StretchStrength;
		float GlassIOR;

		float WetnessStrength;
		float FiberIOR;
		float WetnessSwelling;
		uint VertexStretchRefSlot;

		float InvUVScaleU;
		float InvUVScaleV;
		float InvWorldScale;
		uint Pad;
	};

	StructuredBuffer<DCLFTranslucencyRow> DCLFTranslucencyMaterials : register(t29);

	uint GetMaterialModelFromFlags(uint Flags)
	{
		return (Flags >> ModelShift) & ModelMask;
	}
#endif

#if defined(VSHADER) && defined(DCLF_BINDLESS)
	// Per-vertex smooth stretch data (64 bytes, mirrors ETVertexStretch::VertexStretchData on CPU)
	struct VertexStretchData
	{
		float3 RestPos;
		uint PackedBones;
		float4 BoneWeights;
		float2 StaticLambda;
		float2 InvRestArc;
		uint4 Neighbors;  // (uPlus, uMinus, vPlus, vMinus) within the same skin partition
	};

	VertexStretchData LoadVertexStretch(ByteAddressBuffer buf, uint vertexIndex)
	{
		const uint baseOffset = vertexIndex * 64u;
		const uint4 w0 = buf.Load4(baseOffset);
		const uint4 w1 = buf.Load4(baseOffset + 16u);
		const uint4 w2 = buf.Load4(baseOffset + 32u);
		const uint4 w3 = buf.Load4(baseOffset + 48u);
		VertexStretchData d;
		d.RestPos = asfloat(w0.xyz);
		d.PackedBones = w0.w;
		d.BoneWeights = asfloat(w1);
		d.StaticLambda = asfloat(w2.xy);
		d.InvRestArc = asfloat(w2.zw);
		d.Neighbors = w3;
		return d;
	}

#	if defined(SKINNED)
	float GetBoneLinearScaleBindless(uint paletteBase, uint paletteRows, int boneRow)
	{
		const int safeRow = clamp(boneRow, 0, max(int(paletteRows) - 3, 0));
		const float3 r0 = DCLFPalettes[paletteBase + uint(safeRow)].xyz;
		const float3 r1 = DCLFPalettes[paletteBase + uint(safeRow) + 1u].xyz;
		const float3 r2 = DCLFPalettes[paletteBase + uint(safeRow) + 2u].xyz;
		return sqrt((dot(r0, r0) + dot(r1, r1) + dot(r2, r2)) * (1.0 / 3.0));
	}

	float GetVertexBoneScaleBindless(uint paletteBase, uint paletteRows, int4 indices, float4 weights)
	{
		float scale = 0.0;
		if (weights.x > 0.0)
			scale += weights.x * GetBoneLinearScaleBindless(paletteBase, paletteRows, indices.x);
		if (weights.y > 0.0)
			scale += weights.y * GetBoneLinearScaleBindless(paletteBase, paletteRows, indices.y);
		if (weights.z > 0.0)
			scale += weights.z * GetBoneLinearScaleBindless(paletteBase, paletteRows, indices.z);
		if (weights.w > 0.0)
			scale += weights.w * GetBoneLinearScaleBindless(paletteBase, paletteRows, indices.w);
		return max(scale, 1e-4);
	}

	float3 SkinNeighborPositionBindless(VertexStretchData n, uint paletteBase, uint paletteRows, float3 pivot)
	{
		const int4 indices = int4(
			(n.PackedBones & 0xFFu) * 3u,
			((n.PackedBones >> 8u) & 0xFFu) * 3u,
			((n.PackedBones >> 16u) & 0xFFu) * 3u,
			((n.PackedBones >> 24u) & 0xFFu) * 3u);
		const float3x4 mat = Skinned::GetBoneTransformMatrixBindless(paletteBase, paletteRows, indices, pivot, n.BoneWeights);
		return mul(float4(n.RestPos, 1.0), transpose(mat));
	}

	// Piecewise 2-ring arc stretch at vertex, normalized by local bone linear scale.
	float2 ComputeDynamicVertexStretchBindless(
		ByteAddressBuffer buf,
		VertexStretchData self,
		float3 selfWorldPos,
		uint paletteBase,
		uint paletteRows,
		float3 pivot,
		int4 selfBoneIndices,
		float4 selfBoneWeights)
	{
		const float invBoneScale = rcp(GetVertexBoneScaleBindless(paletteBase, paletteRows, selfBoneIndices, selfBoneWeights));
		float2 dyn = 1.0.xx;
		if (self.InvRestArc.x > 0.0) {
			const float3 pPlus = SkinNeighborPositionBindless(LoadVertexStretch(buf, self.Neighbors.x), paletteBase, paletteRows, pivot);
			const float3 pMinus = SkinNeighborPositionBindless(LoadVertexStretch(buf, self.Neighbors.y), paletteBase, paletteRows, pivot);
			const float arcU = length(pPlus - selfWorldPos) + length(selfWorldPos - pMinus);
			dyn.x = arcU * self.InvRestArc.x * invBoneScale;
		}
		if (self.InvRestArc.y > 0.0) {
			const float3 pPlus = SkinNeighborPositionBindless(LoadVertexStretch(buf, self.Neighbors.z), paletteBase, paletteRows, pivot);
			const float3 pMinus = SkinNeighborPositionBindless(LoadVertexStretch(buf, self.Neighbors.w), paletteBase, paletteRows, pivot);
			const float arcV = length(pPlus - selfWorldPos) + length(selfWorldPos - pMinus);
			dyn.y = arcV * self.InvRestArc.y * invBoneScale;
		}
		return dyn;
	}
#	endif
#endif

	bool IsValidMaterial(uint Material)
	{
		return Material > 0 && Material < MaterialModel::Disabled;
	}

	bool IsLegacyMaterial(uint Material)
	{
		return Material >= MaterialModel::RimLight && Material <= MaterialModel::AnisotropicFabric;
	}

	bool IsStaticStretchMaterial(uint Material)
	{
		static const uint mask = (1u << MaterialModel::AnisotropicFabricUVStretch) |
		                         (1u << MaterialModel::IsotropicFiberWebUVStretch) |
		                         (1u << MaterialModel::AnisotropicFabricUVOnly) |
		                         (1u << MaterialModel::IsotropicFiberWebUVOnly);
		return ((1u << Material) & mask) != 0u;
	}

	bool IsDynamicStretchMaterial(uint Material)
	{
		static const uint mask = (1u << MaterialModel::AnisotropicFabricDynamicStretch) |
		                         (1u << MaterialModel::IsotropicFiberWebDynamicStretch) |
		                         (1u << MaterialModel::AnisotropicFabricUVStretch) |
		                         (1u << MaterialModel::IsotropicFiberWebUVStretch);
		return ((1u << Material) & mask) != 0u;
	}

	bool IsRefinedFabric2DMaterial(uint Material)
	{
		static const uint mask = (1u << MaterialModel::AnisotropicFabricRefined) |
		                         (1u << MaterialModel::AnisotropicFabricUVStretch) |
		                         (1u << MaterialModel::AnisotropicFabricDynamicStretch) |
		                         (1u << MaterialModel::AnisotropicFabricUVOnly);
		return ((1u << Material) & mask) != 0u;
	}

	bool IsRefinedFabricMaterial(uint Material)
	{
		static const uint mask = (1u << MaterialModel::AnisotropicFabricRefined) |
		                         (1u << MaterialModel::AnisotropicFabricUVStretch) |
		                         (1u << MaterialModel::AnisotropicFabricDynamicStretch) |
		                         (1u << MaterialModel::AnisotropicFabricUVOnly) |
		                         (1u << MaterialModel::IsotropicFiberWeb) |
		                         (1u << MaterialModel::IsotropicFiberWebUVStretch) |
		                         (1u << MaterialModel::IsotropicFiberWebDynamicStretch) |
		                         (1u << MaterialModel::IsotropicFiberWebUVOnly);
		return ((1u << Material) & mask) != 0u;
	}

	uint GetMaterialModelFromDescriptor(uint Descriptor)
	{
		// Bits 16..20 (5 bits) in ExtraFeatureDescriptor
		return (Descriptor >> 16) & 31;
	}

	// --- Legacy models (bit-for-bit preserved for compatibility and comparison) ---

	float GetViewDependentAlphaNaive(float alpha, float3 view, float3 normal)
	{
		return 1.0 - (1.0 - alpha) * dot(view, normal);
	}

	float GetViewDependentAlphaFabric1D(float alpha, float3 view, float3 normal)
	{
		return alpha / min(1.0, (abs(dot(view, normal)) + 0.001));
	}

	float GetViewDependentAlphaFabric2D(float alpha, float3 view, float3x3 tbnTr)
	{
		float3 t = tbnTr[0];
		float3 b = tbnTr[1];
		float3 n = tbnTr[2];
		float3 v = view;
		float a0 = 1 - sqrt(1.0 - alpha);
		return a0 * (length(cross(v, t)) + length(cross(v, b))) / (abs(dot(v, n)) + 0.001) - a0 * a0;
	}

	float SoftClamp(float alpha, float limit)
	{
		// soft clamp [alpha,1] and remap the transparency
		alpha = min(alpha, limit / (1 + exp(-4 * (alpha - limit * 0.5) / limit)));
		return saturate(alpha);
	}

	// --- Refined physical models ---

	// Endpoint-preserving optical-depth reduction: maps 0 -> 0 and 1 -> 1 seamlessly (no alpha=1 seam).
	float ReduceAlphaOptical(float alpha, float reduction)
	{
		if (reduction <= 0.0) {
			return alpha;
		}
		return 1.0 - pow(max(1.0 - alpha, 1e-6), 1.0 - reduction);
	}

	// Normalized Fresnel scattering efficiency ratio s(w) = R(n_f, n_m(w)) / R(n_f, 1.0)
	// as liquid water (n_w = 1.333) displaces air (n_a = 1.0) inside porous fabric.
	float GetWetScatteringRatio(float fiberIOR, float wetness)
	{
		float nm = lerp(1.0, 1.333, wetness);
		float rDry = (fiberIOR - 1.0) / (fiberIOR + 1.0);
		float rWet = (fiberIOR - nm) / (fiberIOR + nm);
		float ratio = rWet / max(rDry, 1e-4);
		return clamp(ratio * ratio, 0.02, 1.0);
	}

	// Real-time wet fabric translucency and hydrophilic yarn swelling (Kubelka-Munk pure-scattering limit).
	void ApplyWetFabricOptics(inout float alpha, inout float kappa, float wetness, float fiberIOR, float swelling, float3 dryAlbedo)
	{
		float w = saturate(wetness);
		float y = saturate(dot(dryAlbedo, float3(0.2126, 0.7152, 0.0722)));
		float sRaw = GetWetScatteringRatio(fiberIOR, w);
		float sEff = lerp(1.0, sRaw, lerp(0.25, 1.0, y));

		alpha = (alpha * sEff) * rcp((1.0 - alpha) + alpha * sEff);

		float swellW = swelling * w;
		alpha = saturate(alpha + (1.0 - alpha) * (0.14 * swellW * (1.0 - alpha)));
		kappa *= 1.0 + 0.35 * swellW;
	}

	// Compute world/model UV Jacobian vectors J_u = dP/du, J_v = dP/dv from precomputed screen derivatives.
	bool ComputeUVJacobianFromGradients(float3 dPdx, float3 dPdy, float2 dUVdx, float2 dUVdy, out float3 Ju, out float3 Jv)
	{
		float det = dUVdx.x * dUVdy.y - dUVdx.y * dUVdy.x;
		if (abs(det) < 1e-10) {
			Ju = 0.0;
			Jv = 0.0;
			return false;
		}
		float invDet = rcp(det);
		Ju = (dUVdy.y * dPdx - dUVdx.y * dPdy) * invDet;
		Jv = (-dUVdy.x * dPdx + dUVdx.x * dPdy) * invDet;
		return true;
	}

	// Clamp and exponent-shape stretch ratios (lambda_u, lambda_v) by StretchStrength.
	float2 ShapeStretch(float2 rawLambda, float strength)
	{
		float2 clamped = clamp(rawLambda, 0.85, 3.0);
		return pow(clamped, strength);
	}

	// Orthonormalize (t, b) against the chosen surface normal so elliptical dot-product projections are exact.
	void BuildOrthonormalFabricBasis(float3 t, float3 b, float3 n, out float3 outT, out float3 outB)
	{
		float3 tProj = t - dot(t, n) * n;
		float tLenSq = dot(tProj, tProj);
		if (tLenSq > 1e-6) {
			outT = tProj * rsqrt(tLenSq);
			outB = cross(n, outT);
		} else {
			float3 bProj = b - dot(b, n) * n;
			float bLenSq = dot(bProj, bProj);
			outB = bLenSq > 1e-6 ? bProj * rsqrt(bLenSq) : float3(0.0, 1.0, 0.0);
			outT = cross(outB, n);
		}
	}

	// Exact 2D elliptical multi-ply woven fabric model with optional anisotropic stretch (lambda_u, lambda_v).
	float GetViewDependentAlphaFabric2DRefined(float alpha, float3 view, float3 t, float3 b, float3 n, float kappa, float softness, float2 stretch)
	{
		float vn = max(abs(dot(view, n)), 1e-4);
		float vt = dot(view, t);
		float vb = dot(view, b);
		float k2 = kappa * kappa;

		float pt = sqrt(vn * vn + k2 * vb * vb) / (vn * stretch.y);
		float pb = sqrt(vn * vn + k2 * vt * vt) / (vn * stretch.x);

		float oneMinusAlpha = max(1.0 - alpha, 1e-6);
		float invM = 1.0 - softness;
		if (invM < 0.01) {
			return saturate(1.0 - pow(oneMinusAlpha, 0.5 * (pt + pb)));
		}

		float aLayer = 1.0 - pow(oneMinusAlpha, 0.5 * invM);
		float Tt = saturate(1.0 - aLayer * pt);
		float Tb = saturate(1.0 - aLayer * pb);
		float Tprod = Tt * Tb;
		return Tprod <= 0.0 ? 1.0 : saturate(1.0 - pow(Tprod, rcp(invM)));
	}

	// True isotropic planar web of elliptical cylindrical fibers (Ramanujan ellipse perimeter approximation).
	float GetViewDependentAlphaIsotropicWeb(float alpha, float3 view, float3 normal, float kappa, float softness, float areaStretch)
	{
		float vn = max(abs(dot(view, normal)), 1e-4);
		float sin2 = saturate(1.0 - vn * vn);
		float a = sqrt(vn * vn + kappa * kappa * sin2);
		float b = vn;
		float pIso = (3.0 * (a + b) - sqrt((3.0 * a + b) * (a + 3.0 * b))) / (2.0 * vn * areaStretch);

		float oneMinusAlpha = max(1.0 - alpha, 1e-6);
		float invM = 1.0 - softness;
		if (invM < 0.01) {
			return saturate(1.0 - pow(oneMinusAlpha, pIso));
		}

		float aLayer = 1.0 - pow(oneMinusAlpha, invM);
		float T = saturate(1.0 - aLayer * pIso);
		return T <= 0.0 ? 1.0 : saturate(1.0 - pow(T, rcp(invM)));
	}

	// Homogeneous absorbing/scattering Beer-Lambert thin slab: 1 - (1 - alpha)^(1 / |v.n|).
	float GetViewDependentAlphaBeerLambert(float alpha, float3 view, float3 normal)
	{
		float vn = max(abs(dot(view, normal)), 1e-4);
		return saturate(1.0 - pow(max(1.0 - alpha, 1e-6), rcp(vn)));
	}

	// Thin dielectric glass/acrylic pane: Snell-refracted Beer-Lambert absorption x double-interface Schlick Fresnel.
	float GetViewDependentAlphaDielectricGlass(float alpha, float3 view, float3 normal, float ior)
	{
		float vn = max(abs(dot(view, normal)), 1e-4);
		float iorSafe = max(ior, 1.01);
		float f0 = (iorSafe - 1.0) / (iorSafe + 1.0);
		f0 *= f0;

		float om = 1.0 - vn;
		float om2 = om * om;
		float F = f0 + (1.0 - f0) * (om2 * om2 * om);

		float sin2 = saturate(1.0 - vn * vn);
		float cosT = sqrt(max(1e-4, 1.0 - sin2 / (iorSafe * iorSafe)));
		float T_abs = pow(max(1.0 - alpha, 1e-6), rcp(cosT));
		float T_rel = ((1.0 - F) * (1.0 + f0)) / ((1.0 + F) * (1.0 - f0));
		return saturate(1.0 - T_abs * T_rel);
	}
}

#endif  // __EXTENDED_TRANSLUCENCY_DEPENDENCY_HLSL__
