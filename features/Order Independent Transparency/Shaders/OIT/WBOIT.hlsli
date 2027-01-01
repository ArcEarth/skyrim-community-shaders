#ifndef __WBOIT__
#define __WBOIT__

#include "Common/SharedData.hlsli"
#include "OIT/OITCommon.hlsli"
#include "OIT/WBOITWeight.hlsli"

Texture2D<float> OITWaterDepthTexture : register(t58);

struct WBOITResult
{
	float4 accumAll;
	float4 revealage;
	float4 accumFront;
};

WBOITResult WBOITCapture(float4 color, int2 screenAddress, float depth, uint flags)
{
	WBOITResult result;
	result.accumAll = 0.0.xxxx;
	result.revealage = 1.0.xxxx;
	result.accumFront = 0.0.xxxx;

	uint blend = flags & OIT_FLAGS_BLEND_MODS;

#if !OIT_CAPTURE_IGNORE_ALPHA_THRESHOULD
	color.w = max(0.f, color.w - SharedData::orderIndependentTransparencySettings.AlphaThreshold) / (1.f - SharedData::orderIndependentTransparencySettings.AlphaThreshold);
#endif

	if (blend == OIT_FLAGS_MULTIPLICATIVE_A) {
		color = float4(0.0, 0.0, 0.0, (1.0 - color.w) * color.a);
	} else if (blend == OIT_FLAGS_ADDITIVE) {
		color = float4(color.xyz * color.w, 0.0);
	} else if (blend == OIT_FLAGS_MULTIPLICATIVE) {
		color = float4(0.0, 0.0, 0.0, 1.0 - color.a);
	} else {
		color = float4(color.xyz * color.w, color.w);
	}

	color.rgb = clamp(color.rgb, 0.0, 65504.0);
	color.a = saturate(color.a);

	// For additive blend, synthesize an effective alpha from luminance so soft sprites blend smoothly.
	float a = saturate(color.w == 0.f ? SharedData::orderIndependentTransparencySettings.WBOITAdditiveAlphaScale * sqrt(sqrt(length(color.xyz / sqrt(3.0)))) : color.w);
	color.w = a;
	float weight = WBOITComputeWeight(a, depth);

	float waterDepth = OITWaterDepthTexture.Load(int3(screenAddress, 0));
	waterDepth = waterDepth > 0.0 ? waterDepth : 1.0;
	bool frontOfWater = depth <= waterDepth;
	float writeDepth = (flags & OIT_FLAGS_DEPTH_WRITE) != 0u ? depth : 1.0;

	result.accumAll = color * weight;
	result.accumFront = frontOfWater ? result.accumAll : 0.0.xxxx;
	result.revealage = float4(1.0 - a, frontOfWater ? 1.0 - a : 1.0, 0.0, writeDepth);
	return result;
}

#endif  // __WBOIT__
